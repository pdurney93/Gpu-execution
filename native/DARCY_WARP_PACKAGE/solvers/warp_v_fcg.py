# SPDX-License-Identifier: AGPL-3.0-only
"""FP64 Warp CPU V-cycle preconditioner for confined and Picard flow in 2D.

All multigrid and flexible CG steps run in Warp. The driver owns the
nonlinear iteration and independently checks the final water balance.
See rust/dw-core/src/kcycle.rs and kcycle/fcg.rs for the native counterpart.
"""

import math

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE._rust import dispatch, kcycle
from DARCY_WARP_PACKAGE.config import NP_FLOAT

wp.set_module_options({"enable_backward": False, "fast_math": False, "fuse_fp": False})

Real = wp.float64
Vector = wp.array(dtype=Real)
Mask = wp.array(dtype=wp.int32)


@wp.kernel
def _coarsen(
    t: Vector,
    fixed: Mask,
    storage: Vector,
    w: int,
    h: int,
    coarse: Vector,
    bc: Mask,
    diagonal: Vector,
):
    i = wp.tid()
    cw = (w + 1) // 2
    x = 2 * (i % cw)
    y = 2 * (i // cw)
    valid = wp.int32(0)
    count = wp.int32(0)
    prescribed = wp.int32(0)
    denom = Real(0)
    total = Real(0)
    for dy in range(2):
        row = Real(0)
        for dx in range(2):
            if y + dy < h and x + dx < w:
                j = (y + dy) * w + x + dx
                valid += 1
                if t[j] > Real(0):
                    count += 1
                    total += storage[j]
                    prescribed = wp.max(prescribed, fixed[j])
                    row += Real(1) / t[j]
        denom += row
    # The equation is in volume per time, so a parent receives the sum.
    # Only the fine system contains the previous-head RHS.
    diagonal[i] = total
    if 2 * count >= valid:
        coarse[i] = Real(count) / denom
        bc[i] = prescribed
    else:
        coarse[i] = Real(0)
        bc[i] = 0


@wp.func
def _face(a: Real, b: Real):
    if a <= Real(0) or b <= Real(0):
        return Real(0)
    lo = wp.min(a, b)
    return lo * (Real(2) / (Real(1) + lo / wp.max(a, b)))


@wp.kernel
def _faces(t: Vector, east: Vector, south: Vector, w: int):
    i = wp.tid()
    if i % w + 1 < w:
        east[i] = _face(t[i], t[i + 1])
    if i + w < t.shape[0]:
        south[i] = _face(t[i], t[i + w])


@wp.kernel
def _diagonal(
    t: Vector,
    fixed: Mask,
    storage: Vector,
    east: Vector,
    south: Vector,
    diag: Vector,
    inv: Vector,
    w: int,
):
    i = wp.tid()
    d = east[i]
    if i > 0:
        d += east[i - 1]
    if i >= w:
        d += south[i - w]
    d += south[i]
    d += storage[i]
    # Zero inverse flags a homogeneous correction on fixed and inactive rows.
    # An isolated coarse unknown gets an identity row.
    diag[i] = d if d > Real(0) else Real(1)
    inv[i] = Real(0)
    if t[i] > Real(0) and fixed[i] == 0:
        inv[i] = Real(1) / diag[i]


@wp.func
def _apply(i: int, x: Vector, east: Vector, south: Vector, diag: Vector, w: int):
    a = diag[i] * x[i]
    if east[i] > Real(0):
        a -= east[i] * x[i + 1]
    if i > 0 and east[i - 1] > Real(0):
        a -= east[i - 1] * x[i - 1]
    if i >= w:
        a -= south[i - w] * x[i - w]
    if south[i] > Real(0):
        a -= south[i] * x[i + w]
    return a


@wp.kernel
def _stencil(
    east: Vector,
    south: Vector,
    diag: Vector,
    inv: Vector,
    w: int,
    x: Vector,
    rhs: Vector,
    out: Vector,
    mode: int,
    omega: Real,
):
    i = wp.tid()
    value = Real(0)
    if inv[i] > Real(0):
        value = _apply(i, x, east, south, diag, w)
        if mode != 0:
            value = rhs[i] - value
        if mode == 2:
            value = x[i] + omega * inv[i] * value
    out[i] = value


@wp.func
def _row(r: Vector, i: int, x: int, w: int):
    left = Real(0)
    right = Real(0)
    if x > 0:
        left = Real(0.5) * r[i - 1]
    if x + 1 < w:
        right = r[i + 1]
        if x + 2 < w:
            right *= Real(0.5)
    return left + r[i] + right


@wp.kernel
def _restrict(r: Vector, b: Vector, w: int, h: int):
    # P^T on integrated residuals. A repeated edge in P has full weight.
    k = wp.tid()
    cw = (w + 1) // 2
    x = 2 * (k % cw)
    y = 2 * (k // cw)
    i = y * w + x
    above = Real(0)
    below = Real(0)
    if y > 0:
        above = Real(0.5) * _row(r, i - w, x, w)
    if y + 1 < h:
        below = _row(r, i + w, x, w)
        if y + 2 < h:
            below *= Real(0.5)
    b[k] = above + _row(r, i, x, w) + below


@wp.kernel
def _correct(x: Vector, inv: Vector, c: Vector, w: int):
    i = wp.tid()
    if inv[i] > Real(0):
        cw = (w + 1) // 2
        u = i % w
        v = i // w
        left = u // 2
        right = wp.min(left + 1, cw - 1)
        top = (v // 2) * cw
        bottom = wp.min(top + cw, c.shape[0] - cw)
        fx = Real(0.5) * Real(u % 2)
        fy = Real(0.5) * Real(v % 2)
        x[i] += (
            (Real(1) - fx) * (Real(1) - fy) * c[top + left]
            + fx * (Real(1) - fy) * c[top + right]
            + (Real(1) - fx) * fy * c[bottom + left]
            + fx * fy * c[bottom + right]
        )


@wp.kernel
def _coarse_pcg(
    east: Vector,
    south: Vector,
    diag: Vector,
    inv: Vector,
    w: int,
    x: Vector,
    r: Vector,
    p: Vector,
    ap: Vector,
    iterations: int,
):
    # A single CPU thread keeps the small coarse solve in one launch.
    n = x.shape[0]
    rho = Real(0)
    for i in range(n):
        p[i] = inv[i] * r[i]
        rho += p[i] * r[i]
    for step in range(iterations):
        pap = Real(0)
        for i in range(n):
            ap[i] = Real(0)
            if inv[i] > Real(0):
                ap[i] = _apply(i, p, east, south, diag, w)
                pap += p[i] * ap[i]
        alpha = Real(0)
        if rho > Real(0) and pap > Real(1.0e-30):
            alpha = rho / pap
        new_rho = Real(0)
        for i in range(n):
            x[i] += alpha * p[i]
            r[i] -= alpha * ap[i]
            ap[i] = inv[i] * r[i]
            new_rho += r[i] * ap[i]
        beta = Real(0)
        if rho > Real(0) and new_rho > Real(0):
            beta = new_rho / rho
        rho = new_rho
        for i in range(n):
            p[i] = ap[i] + beta * p[i]


@wp.kernel
def _dot(a: Vector, b: Vector, size: int, result: Vector):
    # Match the fixed Rust reduction blocks, independently of thread count.
    total = Real(0)
    for start in range(0, a.shape[0], size):
        part = Real(0)
        for i in range(start, wp.min(start + size, a.shape[0])):
            part += a[i] * b[i]
        total += part
    result[0] = total


@wp.kernel
def _axpy(a: Vector, b: Vector, scale: Real, out: Vector):
    i = wp.tid()
    out[i] = a[i] + scale * b[i]


def v_fcg_options(*, confined=False, transient=False):
    """Tuned 2D controls. A time step already has a physical starting head."""
    common = {
        "max_levels": 6,
        "min_coarse_cells": 64,
        "nu_pre": 2,
        "nu_post": 2,
        "nu_coarse": 30,
        "check_every_no": 2,
        "max_cycles": 80,
        "smoother": "chebyshev",
        "cheby_lambda_min": 0.1,
        "cheby_lambda_max": 2.0,
    }
    if confined:
        return dict(
            common,
            implementation="v-fcg",
            rel_tol=1e-11,
            abs_tol_min=1e-9,
            dh_rms_tol=1e-7,
        )
    return {
        **common,
        "inner_implementation": "v-fcg",
        "omega": 1.0,
        "omega_max": 1.0,
        "omega_min": 0.1,
        "max_head_change_per_outer_iteration": 10.0,
        "unconfined_startup_mode": "initial_head"
        if transient
        else "confined_pre_solve",
        "initial_saturated_thickness": 100.0,
        "max_outer_iterations": 60,
        "hclose": 1e-4,
        "inner_head_residual_tol_min": 1e-4,
        "chebyshev_reset_factor": 1.2,
        "fallback_to_pcg": False,
    }


def _run(kernel, n, *args):
    dispatch.launch(kernel, dim=n, inputs=list(args), device="cpu")


def _zeros(n):
    return wp.zeros(n, dtype=Real, device="cpu")


def _view(a, dtype=Real):
    return wp.array(
        np.ascontiguousarray(a).reshape(-1), dtype=dtype, device="cpu", copy=False
    )


class _Level:
    def __init__(self, h, w):
        self.h, self.w, self.n = h, w, h * w
        self.x, self.tmp, self.rhs, self.t = (_zeros(self.n) for _ in range(4))
        self.storage = _zeros(self.n)
        self.fixed = wp.zeros(self.n, dtype=wp.int32, device="cpu")
        self.east, self.south, self.diag, self.inv = (_zeros(self.n) for _ in range(4))
        self.operator = self.east, self.south, self.diag, self.inv, w

    def assemble(self):
        _run(_faces, self.n, self.t, self.east, self.south, self.w)
        _run(_diagonal, self.n, self.t, self.fixed, self.storage, *self.operator)

    def smooth(self, weights):
        for weight in weights:
            _run(
                _stencil, self.n, *self.operator, self.x, self.rhs, self.tmp, 2, weight
            )
            self.x, self.tmp = self.tmp, self.x


class WarpVFCG:
    """One workspace per Picard solve. Only topology survives a linearisation."""

    def __init__(self, model, *, before, after, settings):
        if NP_FLOAT != np.float64 or not wp.get_device(model.device_str).is_cpu:
            raise ValueError("v-fcg requires Warp CPU and DARCY_FLOAT=float64")
        if np.any(model.ghb_factor_host != 0):
            raise ValueError("Warp v-fcg does not support general-head boundaries")
        if min(model.ny, model.nx) <= 6:
            raise ValueError("Warp v-fcg requires at least seven cells along both axes")
        self.free = int(
            np.count_nonzero((model.active_host != 0) & (model.bc_mask_host == 0))
        )
        if not self.free:
            raise ValueError("Warp v-fcg requires free cells")
        self.before = [float(np.float32(v)) for v in before]
        self.after = [float(np.float32(v)) for v in reversed(after)]
        self.coarse_steps = settings["nu_coarse"]
        self.check_every = settings["check_every_no"]
        levels = settings["max_levels"]
        minimum = settings["min_coarse_cells"] or 1
        if min(self.coarse_steps, self.check_every, levels, minimum) <= 0:
            raise ValueError("Expected positive V-cycle counts")
        self.total_cycles = 0
        self.recharge = model.R_field_host * model.dx * model.dx
        self.native = kcycle.prepare_v_fcg(model, settings)
        if self.native is not None:
            return
        h, w = model.ny, model.nx
        self.levels = [_Level(h, w)]
        while len(self.levels) < levels:
            h, w = (h + 1) // 2, (w + 1) // 2
            if min(h, w) < 4 or h * w < minimum:
                break
            self.levels.append(_Level(h, w))
        fine = self.levels[0]
        fine.fixed = _view((model.bc_mask_host != 0).astype(np.int32), wp.int32)
        self.source = _view(self.recharge)
        self.storage_active = False
        self.r, self.p, self.ap = (_zeros(fine.n) for _ in range(3))
        self.cp, self.cap = (_zeros(self.levels[-1].n) for _ in range(2))
        self.scalar = _zeros(1)

    def _dot(self, x, y):
        n = x.shape[0]
        _run(_dot, 1, x, y, n if n < 32768 else 8192, self.scalar)
        return float(self.scalar.numpy()[0])

    def _visit(self, depth):
        level = self.levels[depth]
        level.x.zero_()
        level.smooth(self.before)
        _run(_stencil, level.n, *level.operator, level.x, level.rhs, level.tmp, 1, 0.0)
        if depth + 1 == len(self.levels):
            _run(
                _coarse_pcg,
                1,
                *level.operator,
                level.x,
                level.tmp,
                self.cp,
                self.cap,
                self.coarse_steps,
            )
            return
        coarse = self.levels[depth + 1]
        _run(_restrict, coarse.n, level.tmp, coarse.rhs, level.w, level.h)
        self._visit(depth + 1)
        _run(_correct, level.n, level.x, level.inv, coarse.x, level.w)
        level.smooth(self.after)

    def solve(
        self,
        model,
        *,
        initial_head,
        max_cycles,
        return_info,
        rel_tol,
        abs_tol_min,
        dh_rms_tol,
        dh_max_tol,
        transient=False,
        storage_coeff=None,
        dt=None,
        head_prev=None,
        **options,
    ):
        if max_cycles <= 0:
            raise ValueError("Expected positive max_cycles")
        storage = None
        if transient:
            from DARCY_WARP_PACKAGE.warped_darcy import _prepare_5point_transient_terms

            rhs, diag, _, _, _ = _prepare_5point_transient_terms(
                self.recharge,
                None,
                model.active_host,
                model.bc_mask_host,
                model.bc_values_host,
                True,
                storage_coeff,
                dt,
                head_prev,
                initial_head,
                model.dx,
            )
            storage = (diag, rhs)
            model._require_grounded_components(diag)
        else:
            model._require_grounded_steady_components()
        if self.native is not None:
            info = self.native(model.T_field_host, initial_head, max_cycles, storage)
            head = info.pop("head").reshape(initial_head.shape)
            self.total_cycles += info["n_cycles_used"]
            info.update(
                solver_type="rust_v_fcg",
                check_every=self.check_every,
                v_fcg_cycles=self.total_cycles,
                fine_operator_residual_checked=True,
            )
            return (head, info) if return_info else head
        fine = self.levels[0]
        fine.t = _view(np.where(model.active_host, model.T_field_host, 0.0))
        if storage is not None:
            fine.storage = _view(diag)
            self.source = _view(rhs)
        elif self.storage_active:
            fine.storage = _zeros(fine.n)
            self.source = _view(self.recharge)
        self.storage_active = storage is not None
        fine.assemble()
        for parent, child in zip(self.levels, self.levels[1:]):
            _run(
                _coarsen,
                child.n,
                parent.t,
                parent.fixed,
                parent.storage,
                parent.w,
                parent.h,
                child.t,
                child.fixed,
                child.storage,
            )
            child.assemble()

        # Keep the physical head separate from the homogeneous correction.
        head = np.array(initial_head, dtype=np.float64, order="C", copy=True)
        x = _view(head)
        checked = head.copy()
        fine.rhs = self.r
        _run(_stencil, fine.n, *fine.operator, x, self.source, self.r, 1, 0.0)
        norm = math.sqrt(self._dot(self.r, self.r) / self.free)
        if 0.0 < norm <= abs_tol_min:
            abs_tol_min /= max(1.0, float(fine.inv.numpy().max()))
        tol = max(abs_tol_min, rel_tol * norm)
        pap = 0.0
        for count in range(1, max_cycles + 1):
            self._visit(0)
            # Orthogonalise z against the previous direction in the energy
            # inner product. Restart on each new transmissivity.
            if pap > 0.0:
                beta = -self._dot(fine.x, self.ap) / pap
                _run(_axpy, fine.n, fine.x, self.p, beta, self.p)
            else:
                wp.copy(self.p, fine.x)
            _run(_stencil, fine.n, *fine.operator, self.p, self.source, self.ap, 0, 0.0)
            pap = self._dot(self.p, self.ap)
            if pap > 0.0 and math.isfinite(pap):
                alpha = self._dot(self.r, self.p) / pap
                if not math.isfinite(alpha):
                    raise FloatingPointError("Invalid V-FCG step")
                _run(_axpy, fine.n, x, self.p, alpha, x)
            elif pap != 0.0 or np.any(self.r.numpy()):
                raise FloatingPointError("Invalid V-FCG curvature")
            _run(_stencil, fine.n, *fine.operator, x, self.source, self.r, 1, 0.0)
            if count % self.check_every != 0 and count < max_cycles:
                continue
            norm = math.sqrt(self._dot(self.r, self.r) / self.free)
            if not math.isfinite(norm):
                raise FloatingPointError("Nonfinite V-FCG residual")
            if norm <= tol or count == max_cycles:
                delta = head - checked
                rms = math.sqrt(float(np.sum(delta * delta)) / self.free)
                peak = float(np.max(np.abs(delta)))
                converged = (
                    norm <= tol
                    and (dh_rms_tol is None or rms <= dh_rms_tol)
                    and (dh_max_tol is None or peak <= dh_max_tol)
                )
                if converged or count == max_cycles:
                    break
            np.copyto(checked, head)
        self.total_cycles += count
        if not return_info:
            return head
        err = self.r.numpy() * fine.inv.numpy()
        return head, {
            "solver_type": "warp_v_fcg",
            "converged": converged,
            "n_cycles_used": count,
            "v_fcg_cycles": self.total_cycles,
            "check_every": self.check_every,
            "levels_used": len(self.levels),
            "fine_operator_residual_checked": True,
            "tol_abs": tol,
            "r_rms_end": norm,
            "h_rms_end": math.sqrt(float(np.sum(err * err)) / self.free),
            "dh_rms_lastcheck": rms,
            "dh_max_lastcheck": peak,
        }


def solve_confined(model, *, before, after, settings):
    """Solve fixed transmissivity with optional backward-Euler storage."""
    opt = settings
    shape = (model.ny, model.nx)
    guess = opt["initial_head"]
    initial = (
        np.zeros(shape)
        if guess is None
        else np.array(guess, dtype=np.float64, copy=True)
    )
    if initial.shape != shape:
        raise ValueError(f"initial_head must have shape {shape}")
    fixed = model.bc_mask_host != 0
    initial[fixed] = model.bc_values_host[fixed]
    initial[model.active_host == 0] = 0.0
    if not np.isfinite(initial).all():
        raise ValueError("initial_head must be finite")
    engine = WarpVFCG(model, before=before, after=after, settings=opt)
    head, info = engine.solve(
        model,
        initial_head=initial,
        return_info=True,
        **{
            key: opt[key]
            for key in (
                "transient",
                "storage_coeff",
                "head_prev",
                "dt",
                "max_cycles",
                "rel_tol",
                "abs_tol_min",
                "dh_rms_tol",
                "dh_max_tol",
            )
        },
    )
    info.update(
        implementation="v-fcg",
        transient=bool(opt["transient"]),
        storage_active=bool(opt["transient"]),
        n_levels=info["levels_used"],
        max_cycles=opt["max_cycles"],
        residual_converged=info["r_rms_end"] <= info["tol_abs"],
    )
    return (head, info) if opt["return_info"] else head
