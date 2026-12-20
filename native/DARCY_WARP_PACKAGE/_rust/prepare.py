# SPDX-License-Identifier: AGPL-3.0-only
"""Optional Rust construction of host arrays for both CPU and CUDA Warp."""

import os
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=3)
def _load(mode):
    if mode == "numpy":
        return None
    if mode not in ("auto", "rust"):
        raise ValueError("DARCYWARP_PREP must be auto, rust or numpy")
    try:
        import darcywarp_rust as native
    except ModuleNotFoundError as exc:
        if exc.name != "darcywarp_rust":
            raise
        native = None
    if all(hasattr(native, name) for name in
           ("warp_coarse", "warp_diagonal", "warp_links", "warp_packed", "warp_layered",
            "warp_receivers")):
        return native
    if mode == "rust":
        raise ImportError("Rebuild darcywarp_rust to enable Warp preparation")
    return None


def backend():
    """Choose host preparation independently of the numerical solver."""
    return _load(os.environ.get("DARCYWARP_PREP", "auto"))


def flat(array, dtype=np.float64):
    return np.ascontiguousarray(array, dtype=dtype).ravel()


def planar(t, active, fixed, gh_mask, factor, storage, *, recharge=None, width=None):
    native = backend()
    if native is None:
        return None
    shape = np.shape(t)
    ghb = gh_mask is not None and (factor is not None or width is not None)
    # Keep the original path for width-only GHB, nonstandard input shapes
    # and cases needing the original type conversion/validation rules.
    if ghb and (factor is None or (recharge is not None and width is None)):
        return None
    if any(v is not None and np.shape(v) != shape for v in
           (active, fixed, gh_mask, factor, storage, recharge, width)):
        return None
    masks = [flat(active, np.int32), flat(fixed, np.int32)]
    boundary = (flat(gh_mask, np.int32), flat(factor)) if ghb else None
    sd = None if storage is None else flat(storage)
    if recharge is None:
        return native.warp_diagonal(shape, flat(t), masks, boundary, sd).reshape(shape)
    fields, flags, sc = native.warp_coarse(shape, [flat(t), flat(recharge)], masks, boundary,
                                          flat(width) if ghb else None, sd)
    coarse = tuple((n + 1) // 2 for n in shape)
    tc, rc, wc, fc = (a.reshape(coarse) for a in fields)
    ac, bc, gc = (a.reshape(coarse) for a in flags)
    return (tc, rc, ac, bc, np.zeros(coarse), gc, np.zeros(coarse),
            wc, fc, None if sc is None else sc.reshape(coarse))


def layered(active, thickness, fields, dx, dy, links):
    native = backend()
    if native is None:
        return None
    shape = active.shape
    for field in fields:
        raw = np.asarray(field)
        if raw.shape != shape or raw.dtype.kind not in "bifu" or raw.itemsize > 8:
            return None
    widths = [flat(np.broadcast_to(v, n)) for v, n in ((dx, shape[2]), (dy, shape[1]))]
    faces = native.warp_layered(shape, flat(active, np.int32), flat(thickness),
                                [flat(v) for v in fields], widths, links)
    # Very small or large material values still use extended exponents.
    if faces is not None:
        return tuple(face.reshape(shape) for face in faces)
    return None
