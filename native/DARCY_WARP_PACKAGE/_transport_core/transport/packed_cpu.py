# SPDX-License-Identifier: AGPL-3.0-only
"""Packed CPU V-cycle for integrated transport and heat equations.

Only the preconditioner is approximated. The Krylov operator, true residual
and inventory checks use the complete discretisation. All device views in
this module are shared CPU memory. Graph replay uses one fixed linear kernel.
"""

from typing import Any

import numpy as np
import warp as wp
from scipy import sparse

from DARCY_WARP_PACKAGE._rust.dispatch import launch as _launch_kernel


def enabled(choice, device):
    if choice not in ("auto", "packed", "diagonal"):
        raise ValueError("linear_preconditioner must be auto, packed or diagonal")
    cpu = str(device) == "cpu"
    if choice == "packed" and not cpu:
        raise ValueError("packed requires a CPU device")
    return cpu and choice != "diagonal"


@wp.kernel(enable_backward=False)
def _vcycle(
    source: wp.array(dtype=Any),
    dest: wp.array(dtype=Any),
    offsets: wp.array(dtype=wp.int32),
    parent: wp.array(dtype=wp.int32),
    pointers: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    diagonal: wp.array(dtype=wp.float64),
    rhs: wp.array(dtype=wp.float64),
    x: wp.array(dtype=wp.float64),
):
    # One serial CPU launch, including restriction and prolongation. Each
    # application starts at zero, including applications after an aborted step.
    last = offsets.shape[0] - 2
    # Overwrite the entire fine RHS. Only coarse sums need clearing.
    for k in range(source.shape[0], diagonal.shape[0]):
        rhs[k] = wp.float64(0.0)
    for i in range(source.shape[0]):
        rhs[i] = wp.float64(source[i])
    for level in range(last + 1):
        begin = offsets[level]
        end = offsets[level + 1]
        for i in range(begin, end):
            value = rhs[i]
            for j in range(pointers[i], pointers[i + 1]):
                # A forward sweep from zero only reads earlier rows.
                # Sorted CSR makes this independent of stale scratch.
                if columns[j] >= i:
                    break
                value += weights[j] * x[columns[j]]
            x[i] = value / diagonal[i]
        if level < last:
            for i in range(begin, end):
                residual = rhs[i] - diagonal[i] * x[i]
                for j in range(pointers[i], pointers[i + 1]):
                    residual += weights[j] * x[columns[j]]
                rhs[parent[i]] += residual
    for depth in range(last + 1):
        level_up = last - depth
        first = offsets[level_up]
        stop = offsets[level_up + 1]
        if depth > 0:
            for i in range(first, stop):
                x[i] += x[parent[i]]
        for shift in range(stop - first):
            row = stop - 1 - shift
            total = rhs[row]
            for j in range(pointers[row], pointers[row + 1]):
                total += weights[j] * x[columns[j]]
            x[row] = total / diagonal[row]
    for i in range(source.shape[0]):
        dest[i] = dest.dtype(x[i])


for _dtype in (wp.float32, wp.float64):
    _vector = wp.array(dtype=_dtype)
    wp.overload(_vcycle, {"source": _vector, "dest": _vector})


def _aggregate(shape, edges):
    """Geometric boxes on rasters, bandwidth-ordered groups on general graphs."""
    n = edges.shape[0]
    if shape is None:
        order = sparse.csgraph.reverse_cuthill_mckee(edges, symmetric_mode=False)
        group = np.empty(n, dtype=np.int32)
        group[order] = np.arange(n, dtype=np.int32) // 4
        return group, None
    nz, ny, nx = shape
    coarse = ((nz + 1) // 2, (ny + 1) // 2, (nx + 1) // 2)
    layer, row, col = np.ogrid[:nz, :ny, :nx]
    group = (layer // 2 * coarse[1] + row // 2) * coarse[2] + col // 2
    return group.ravel().astype(np.int32), coarse


def _levels(diag, links, shape):
    """A = diag - links. Sum external transfers and inventories separately.

    Limit only the approximation for non-monotone stencils. Retain a
    column-dominant donor operator even with cross terms or an XT3D stencil.
    """
    outgoing = np.bincount(links.indices, links.data, minlength=diag.size)
    excessive = outgoing > diag
    if excessive.any():
        factor = np.ones_like(diag)
        factor[excessive] = diag[excessive] / outgoing[excessive]
        links.data *= factor[links.indices]
    loss = np.maximum(diag - outgoing, 0.0)
    while True:
        if diag.size == 1 or not links.nnz:
            yield diag, links, None
            return
        group, shape = _aggregate(shape, links)
        n = int(group.max()) + 1
        rows = np.repeat(group, np.diff(links.indptr))
        cols = group[links.indices]
        keep = rows != cols
        coarse = sparse.csr_matrix((links.data[keep], (rows[keep], cols[keep])), shape=(n, n))
        loss = np.bincount(group, loss, minlength=n)
        shifted = loss + np.bincount(coarse.indices, coarse.data, minlength=n)
        if np.any(shifted <= 1.0e-300) or not np.isfinite(shifted).all():
            # An unanchored aggregate has no invertible coarse equation.
            yield diag, links, None
            return
        yield diag, links, group
        diag, links = shifted, coarse


class Cycle:
    """One solver-owned set of concatenated CSR levels and FP64 scratch."""

    def __init__(self, diag, links, shape, previous):
        offsets, ptr = [0], [np.array([0], dtype=np.int32)]
        columns, data, diagonals, parents = [], [], [], []
        nz = 0
        for d, a, group in _levels(diag, links, shape):
            start = offsets[-1]
            offsets.append(start + d.size)
            if max(offsets[-1], nz + a.nnz) >= np.iinfo(np.int32).max:
                raise ValueError("Packed hierarchy exceeds int32 indexing")
            diagonals.append(d)
            a.sort_indices()
            columns.append(a.indices + start if start else a.indices)
            data.append(a.data)
            ptr.append(a.indptr[1:] + nz)
            nz += a.nnz
            if group is not None:
                parents.append(group + offsets[-1])

        # Pack straight into solver memory. Reuse existing edge capacity for
        # donor changes. If a larger stencil needs new addresses, bind()
        # invalidates the old capture before the next application.
        fields = (
            [np.asarray(offsets, dtype=np.int32)],
            parents or [np.zeros(1, np.int32)],
            ptr,
            columns,
            data,
            diagonals,
        )
        sizes = [sum(a.size for a in parts) for parts in fields]
        if previous is not None and all(
            buf.size == size or (i in (3, 4) and buf.size >= size)
            for i, (buf, size) in enumerate(zip(previous.buffers, sizes))
        ):
            self.buffers = previous.buffers
        else:
            self.buffers = [
                wp.empty(size, dtype=wp.int32 if i < 4 else wp.float64, device="cpu")
                for i, size in enumerate(sizes)
            ] + [wp.empty(offsets[-1], dtype=wp.float64, device="cpu") for _ in range(2)]
        for buf, parts, size in zip(self.buffers, fields, sizes):
            np.concatenate(parts, out=np.asarray(buf)[:size])

    def snapshot(self, *, transpose=False):
        """Freeze all levels for a differential that may outlive this trial.

        Transposing each level reverses the donor direction. The forward
        and backward sweeps are paired and the transfers are adjoints.
        """
        result = object.__new__(Cycle)
        offsets, parent, ptr, col, data, diag = self.buffers[:6]
        if transpose:
            n = diag.size
            nnz = int(np.asarray(ptr)[-1])
            links = sparse.csr_matrix(
                (np.asarray(data)[:nnz], np.asarray(col)[:nnz], np.asarray(ptr)), shape=(n, n)
            ).T.tocsr()
            links.sort_indices()
            csr = [wp.array(a, device="cpu") for a in (links.indptr, links.indices, links.data)]
        else:
            csr = [wp.clone(a) for a in (ptr, col, data)]
        result.buffers = [
            wp.clone(offsets),
            wp.clone(parent),
            *csr,
            wp.clone(diag),
            wp.empty_like(diag),
            wp.empty_like(diag),
        ]
        return result

    def apply(self, source, dest):
        _launch_kernel(_vcycle, dim=1, device="cpu", inputs=[source, dest, *self.buffers])

    def numpy(self, values):
        dtype = wp.float32 if values.dtype == np.float32 else wp.float64
        source = np.ascontiguousarray(values).reshape(-1)
        result = np.empty_like(source)
        self.apply(
            wp.array(source, dtype=dtype, device="cpu", copy=False),
            wp.array(result, dtype=dtype, device="cpu", copy=False),
        )
        return result.reshape(values.shape)


def from_links(diagonal, rows, cols, weights, *, shape=None, fixed=None, previous=None):
    diag = np.asarray(diagonal, dtype=np.float64).reshape(-1).copy()
    valid = (diag > 1.0e-300) & np.isfinite(diag)
    if fixed is not None:
        valid &= ~np.asarray(fixed, dtype=bool).reshape(-1)
    diag[~valid] = 1.0
    keep = (rows != cols) & (weights > 0) & valid[rows] & valid[cols]
    if not keep.any():
        return None
    links = sparse.csr_matrix(
        (weights[keep], (rows[keep], cols[keep])), shape=(diag.size, diag.size)
    )
    return Cycle(diag, links, shape, previous)


def from_csr(diag, pointers, indices, coefficients, *, fixed=None, previous=None):
    ptr = np.asarray(pointers)
    rows = np.repeat(np.arange(ptr.size - 1, dtype=np.int32), np.diff(ptr))
    return from_links(
        diag,
        rows,
        np.asarray(indices)[: rows.size],
        -np.asarray(coefficients)[: rows.size],
        fixed=fixed,
        previous=previous,
    )


def from_faces(
    diag,
    shape,
    left,
    right,
    pointers,
    indices,
    data,
    flow,
    *,
    dt=1.0,
    capacity=1.0,
    fixed=None,
    previous=None,
):
    """Extract the two primary coefficients of each shared face plus donor flux.

    Extra tensor and terrain terms stay in the exact matrix-vector product.
    Boundary, extraction and storage contributions are already in diag.
    """
    a, b = np.asarray(left), np.asarray(right)
    active = (a >= 0) & (b >= 0)
    q = np.asarray(flow) * capacity
    forward, backward = np.maximum(q, 0.0), np.maximum(-q, 0.0)
    ptr = np.asarray(pointers)
    if ptr[-1]:
        face = np.repeat(np.arange(a.size, dtype=np.int32), np.diff(ptr))
        cell = np.asarray(indices)[: face.size]
        weight = np.asarray(data)[: face.size]
        forward += np.bincount(face, np.where(cell == a[face], weight, 0.0), minlength=a.size)
        backward -= np.bincount(face, np.where(cell == b[face], weight, 0.0), minlength=a.size)
    a, b = a[active], b[active]
    return from_links(
        diag,
        np.concatenate((b, a)),
        np.concatenate((a, b)),
        dt * np.concatenate((forward[active], backward[active])),
        shape=shape,
        fixed=fixed,
        previous=previous,
    )


def solute(backend, dt, *, transient=False):
    """Bind the actual end-of-trial coefficients, including device receipts."""
    if not getattr(backend, "packed_enabled", False):
        return None
    water = backend.candidate_water if transient else backend.water
    diag = np.asarray(water) + dt * np.asarray(backend.diagonal)
    return from_faces(
        diag,
        backend.shape,
        backend.left,
        backend.right,
        backend.indptr,
        backend.indices,
        backend.coefficients,
        backend.water_flow,
        dt=dt,
        fixed=backend.retained_rows if transient else None,
        previous=backend._packed,
    )


def numpy_solute(operator):
    backend = operator.backend
    if not getattr(backend, "packed_enabled", False):
        return None
    p = operator.problem
    return from_faces(
        operator.diagonal,
        p.shape,
        p.left,
        p.right,
        p.dispersion_indptr,
        p.dispersion_indices,
        p.dispersion_data,
        p.face_flow,
        dt=operator.step,
        fixed=getattr(operator, "reservoir", None),
    )


def coupled(backend, step):
    if not getattr(backend, "packed_enabled", False):
        return None
    return from_csr(
        step.diagonal,
        step.matrix_indptr,
        step.matrix_indices,
        step.matrix_data,
        fixed=step.reservoir,
        previous=getattr(backend, "_packed", None),
    )


def bind(owner, solver, cycle):
    """Invalidate a captured preconditioner only if its kernel or addresses changed."""
    previous = owner._packed
    if getattr(solver, "graph", None) is not None and (
        (cycle is None) != (previous is None)
        or (cycle is not None and cycle.buffers is not previous.buffers)
    ):
        solver.graph = None
        solver.graph_status = "pending"
    owner._packed = cycle
