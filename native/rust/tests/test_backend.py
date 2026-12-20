# SPDX-License-Identifier: AGPL-3.0-only
"""Numerical qualification of the optional wheel. Run with python -m pytest rust/tests."""

import os
from dataclasses import replace

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import create_solver
from DARCY_WARP_PACKAGE.physics.sfr import Reach, SFRNetwork, SFRPackage
from examples.integrated_hydrology import experiment

pytest.importorskip("darcywarp_rust")


def model(shape=(1, 2, 5), threads=1, *, backend="rust"):
    nz, ny, nx = shape
    return create_solver(
        dim=3,
        backend=backend,
        device=os.environ.get("DW_TEST_DEVICE", "cpu") if backend == "rust-native" else "cpu",
        threads=threads,
        nz=nz,
        ny=ny,
        nx=nx,
        dx=np.linspace(3.0, 5.0, nx),
        dy=np.linspace(2.0, 3.0, ny),
    )


def setup(shape):
    nz, ny, nx = shape
    z, y, x = np.indices(shape)
    return {
        "z_interfaces": np.broadcast_to(
            10.0 - 5.0 * np.arange(nz + 1)[:, None, None], (nz + 1, ny, nx)
        ),
        "kx_field": 1.3 + x * 0.03,
        "ky_field": 1.1 + y * 0.05,
        "kz_field": 0.2 + z * 0.01,
        "active": True,
        "bc_mask": x == 0,
        "bc_values": 9.0 - 0.1 * y,
        "initial_head": 8.5,
        "ghb_conductance": np.where(x == nx - 1, 1.0, 0.0),
        "ghb_head": 8.1,
        "rhs": np.where(x == 2, 0.08, 0.0),
    }


@pytest.mark.parametrize("backend", ["rust", "rust-native"])
def test_anisotropic_transient_gradients(backend):
    shape = (2, 3, 6)
    base = setup(shape)
    rng = np.random.default_rng(344)
    controls = {
        "previous": 8.8 + np.zeros(shape),
        "ss": np.full(shape, 0.001),
        "sy": np.full(shape, 0.18),
        "fixed": base["bc_values"],
        "source": base["rhs"],
        "ghb_head": np.full(shape, 8.1),
        "ghb_conductance": base["ghb_conductance"],
        "conductivity": np.stack(
            [base[k + "_field"] for k in ("kx", "ky", "kz")], axis=-1
        ),
        "stress": np.array(
            [
                [0.2, 8.0, 0, 0],
                [0.1, 8.4, 0, 0],
                [0.14, 8.1, 7.5, 0],
                [0.1, 8.0, 9.8, 0],
                [0.06, 9.6, 2.0, 0.85],
            ]
        ),
        "hfb": np.array([0.7, -0.85]),
    }
    d = {k: rng.normal(size=a.shape) * 0.01 for k, a in controls.items()}
    d["ghb_conductance"] *= controls["ghb_conductance"] > 0.0
    d["ss"] *= 0.01

    def run(t):
        p = {k: x + t * d[k] for k, x in controls.items()}
        b = p["stress"]
        c = (0, 1, 3)
        s = model(shape, backend=backend)
        args = base | {
            "kx_field": p["conductivity"][..., 0],
            "ky_field": p["conductivity"][..., 1],
            "kz_field": p["conductivity"][..., 2],
            "bc_values": p["fixed"],
            "rhs": p["source"],
            "ghb_head": p["ghb_head"],
            "ghb_conductance": p["ghb_conductance"],
            "drn_entries": [(c, *row[:2]) for row in b[:2]],
            "riv_entries": [(c, *b[2, :3])],
            "reducing_wel_entries": [(c, b[3, 0], b[3, 2], b[3, 1])],
            "evt_entries": [(c, *b[4, :3], [0.6], [0.45], b[4, 3])],
            "hfb_entries": [
                ((0, 1, 2), c, p["hfb"][0]),
                ((1, 2, 2), (1, 2, 3), p["hfb"][1]),
            ],
        }
        s.build_from_layers(**args)
        h, info = s.solve(
            unconfined=True,
            npf_cell_type=(np.indices(shape)[0] == 0),
            transient=True,
            dt=0.3,
            ss=p["ss"],
            sy=p["sy"],
            head_prev=p["previous"],
            linear_tolerance=1e-11,
            acceptance_mode="independent",
        )
        assert info["independent_acceptance"]["independent_accepted"]
        budget = s.budget()
        return s, {
            "head": h,
            "flux": budget["flux"],
            "ghb": budget["ghb"],
            "stress": np.concatenate(
                [budget[k] for k in ("drn", "riv", "reducing_wel", "evt")]
            ),
        }

    solver, outputs = run(0.0)
    op = solver.linearize()
    jvp = op.action(d, outputs)
    w = {k: rng.normal(size=x.shape) for k, x in outputs.items()}
    vjp = op.action(w, d, reverse=True)
    expected = sum(np.vdot(w[k], x) for k, x in jvp.items())
    np.testing.assert_allclose(
        expected, sum(np.vdot(d[k], x) for k, x in vjp.items()), rtol=1e-8, atol=1e-10
    )
    for eps in (1e-3, 1e-4):
        _, hi = run(eps)
        _, lo = run(-eps)
        for k, x in jvp.items():
            np.testing.assert_allclose(
                x, (hi[k] - lo[k]) / (2 * eps), rtol=1e-5, atol=3e-9, err_msg=k
            )


def test_isolated_linearization_and_retries():
    s = model()
    s.build_from_layers(**setup(s.shape))
    h, info = s.solve()
    assert info["krylov_method"] == "PCG"
    op = s.linearize()
    snap = op.checkpoint()
    seed = np.ones_like(h)
    g = op.vjp(seed)
    s.update_rhs(rhs=np.full(s.shape, 0.1))
    with pytest.raises(RuntimeError):
        op.jvp({"source": seed})
    next_h, _ = s.solve()
    assert not np.array_equal(next_h, h)
    flux = s.budget()["flux"].copy()
    op.refresh()
    op.restore(snap)
    np.testing.assert_array_equal(g["conductivity"], op.vjp(seed)["conductivity"])
    np.testing.assert_array_equal(s.budget()["flux"], flux)
    with pytest.raises(RuntimeError):
        s.solve(max_cycles=1)
    np.testing.assert_array_equal(s.budget()["flux"], flux)
    for k in (0.0, np.nan, -np.inf):
        with pytest.raises(ValueError):
            s.update_K_fields(kx_field=k, ky_field=1.0, kz_field=1.0)
    s.update_K_fields(kx_field=2.0, ky_field=1.0, kz_field=1.0)
    s.solve()
    op.refresh(conductivity_changed=True)
    with pytest.raises(ValueError):
        op.restore(snap)


@pytest.mark.parametrize("backend", ["rust", "rust-native"])
def test_channel_jvp_vjp(backend):
    # Deliberately put the downstream reach first. Two reaches share a cell.
    cells = [(0, 0, 3), (0, 0, 2), (0, 0, 2)]
    reaches = [Reach(40.0, 2.0, 8.1, 0.5, 0.01, 0.003, 0.03, cell) for cell in cells]
    net = SFRNetwork(reaches, [(1, 2, 1.0), (2, 0, 1.0)])
    rng = np.random.default_rng(12)
    d = rng.normal(size=(3, 7)) * 0.001
    d[:, 5:] = 0.0

    def run(t):
        pkg = SFRPackage(
            net,
            inflow=5 + t * d[:, 0],
            lateral=2 + t * d[:, 1],
            rainfall=1 + t * d[:, 2],
            bed_k_values=0.01 + t * d[:, 3],
            manning_values=0.03 + t * d[:, 4],
            unit_conversion=86400.0,
            depth_tolerance=1.0e-11,
            use_graph=False,
        )
        s = model(backend=backend)
        s.build_from_layers(**setup(s.shape), sfr_packages=(pkg,))
        h, i = s.solve()
        return s, h, i["streams"][:, :4]

    s, h, f = run(0.0)
    op = s.linearize()
    tangent = op.action({"sfr": d}, ["head", "sfr"])
    seeds = {"head": rng.normal(size=h.shape), "sfr": rng.normal(size=f.shape)}
    g = op.action(seeds, ["sfr"], reverse=True)
    np.testing.assert_allclose(
        np.vdot(d, g["sfr"]),
        sum(np.vdot(seeds[k], x) for k, x in tangent.items()),
        rtol=1e-8,
        atol=1e-10,
    )
    for eps in (1e-3, 1e-4):
        _, hh, hf = run(eps)
        _, lh, lf = run(-eps)
        np.testing.assert_allclose(
            tangent["sfr"], (hf - lf) / (2 * eps), rtol=1e-5, atol=2e-9
        )
        np.testing.assert_allclose(
            tangent["head"], (hh - lh) / (2 * eps), rtol=1e-5, atol=2e-9
        )


@pytest.mark.parametrize("backend", ["rust", "rust-native"])
def test_transient_schedule_and_pass_through(backend):
    s = model((3, 1, 1), backend=backend)
    active = np.array([1, 0, 1]).astype(bool).reshape(s.shape)
    s.build_from_layers(
        **(
            setup(s.shape)
            | {
                "active": active,
                "pass_through": ~active,
                "bc_mask": False,
                "initial_head": 12.0,
                "ghb_conductance": None,
                "ghb_head": None,
            }
        )
    )
    h, i = s.solve_transient_npf(
        dt=[0.25, 0.5],
        ss=0.001,
        head_prev=12.0,
        recharge_rates=np.array([0.02, 0.04])[:, None, None],
        wel_rates=[None, [((2, 0, 0), -0.05)]],
    )
    assert i["accepted_steps"] == 2 and h[1, 0, 0, 0] > h[1, 2, 0, 0] > 12.0
    b = s.budget()
    np.testing.assert_allclose(b["storage"].sum(), 0.04 * 6 - 0.05, atol=1.0e-10)
    cells = s._coupled_budget()
    np.testing.assert_allclose(cells["residual"], 0.0, atol=1e-10)
    assert cells["gross"][1, 0, 0] == 0
    # The pass-through link ends at layer 2, below the inactive layer.
    q = abs(b["flux"][0, 0, 0, 2])
    assert q > 0.0
    np.testing.assert_allclose(
        cells["gross"][2, 0, 0], q + 0.05 + abs(b["storage"][2, 0, 0])
    )


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"storage": 1.0},
        {"kc": 0.65, "efficiency": 0.5, "delay": 0.08},
        {"local_runoff": True},
        {"factor": 2},
        {"operating_heads": (11.0, 13.0)},
        {"rain": 0.0, "deficit": 30.0},
    ],
)
def test_coupled(settings, tmp_path):
    w = experiment(**settings)
    r = experiment(backend="rust", **settings)
    ours = list(r.run())
    for a, b in zip(w.run(), ours, strict=True):
        assert a.seconds == b.seconds
        assert abs(b.budget.residual) < 1e-8
        for name in (
            "recharge",
            "outlets",
            "root_et",
            "direct_et",
            "percolation",
            "infiltration",
            "face_x",
            "face_y",
        ):
            np.testing.assert_allclose(
                getattr(a.land, name),
                getattr(b.land, name),
                atol=2e-8,
                rtol=1e-9,
                err_msg=name,
            )
        for name in ("head", "outlet", "stream_gain", "pumping", "stage"):
            np.testing.assert_allclose(
                getattr(a.groundwater, name),
                getattr(b.groundwater, name),
                atol=2e-8,
                rtol=1e-9,
                err_msg=name,
            )
    first = experiment(backend="rust", **settings)
    for _ in range(5):
        first.advance()
    first.save(tmp_path / "step.bin")
    restarted = experiment(backend="rust", **settings)
    restarted.load(tmp_path / "step.bin")
    for expected, actual in zip(ours[5:], restarted.run(), strict=True):
        np.testing.assert_array_equal(
            expected.groundwater.head, actual.groundwater.head
        )
        assert expected.budget == actual.budget


@pytest.mark.parametrize("stored", [False, True])
def test_history_gradient_and_replay(stored):
    shape = (1, 2, 5)
    base = setup(shape)
    periods = np.array([[0.125, 0.9], [0.2, 0.7], [0.6, 1.2], [0.25, 0.93], [0.7, 1.1]])
    observations = [
        (0, 2, 8.1, 2.0),
        (4, 8, 8.8, 1.0),
        (2, 3, 8.4, 3.0),
        (4, 8, 9.4, 0.25),
    ]
    old = np.full(shape, 8.6)
    ss = np.full(shape, 0.0005)
    sy = np.full(shape, 0.17)
    rng = np.random.default_rng(4291)
    d = {
        "source_factors": rng.normal(size=5),
        "ss": rng.normal(size=shape) * 0.0001,
        "sy": rng.normal(size=shape) * 0.01,
        "previous": rng.normal(size=shape) * 0.03,
        "conductivity": rng.normal(size=shape + (3,)) * 0.04,
        "source": rng.normal(size=shape) * 0.01,
    }
    k = np.stack([base[x + "_field"] for x in ["kx", "ky", "kz"]], axis=-1)
    if stored:
        net = SFRNetwork(
            [Reach(10.0, 3.0, 8.0, 0.5, 0.001, 0.001, 0.03, (0, 0, i)) for i in (3, 2)],
            [(1, 0, 1.0)],
        )
        d["sfr"] = np.zeros((2, 7))
        d["sfr"][:, 0] = [0.04, -0.03]
        d["initial_stream"] = np.array([[0.1, 0.02], [0.05, -0.08]])

    def run(t, *, template=False):
        s = model()
        kval = k + t * d["conductivity"]
        packages = ()
        if stored:
            pkg = SFRPackage(
                network=net,
                inflow=1.0 + t * d["sfr"][:, 0],
                lateral=[0.2, 0.1],
                storage_weight=1.0,
                initial_stage=[8.001, 8.0006],
                unit_conversion=86400.0,
                depth_tolerance=1.0e-11,
                use_graph=False,
            )
            packages = (pkg,)
        s.build_from_layers(
            **(
                base
                | {
                    "rhs": base["rhs"] + t * d["source"],
                    "kx_field": kval[..., 0],
                    "ky_field": kval[..., 1],
                    "kz_field": kval[..., 2],
                    "sfr_packages": packages,
                }
            )
        )
        if stored:
            prev = pkg.initial_state()
            s.restore_sfr_state(
                states=(
                    replace(
                        prev,
                        upstream=prev.upstream + t * d["initial_stream"][:, 0],
                        downstream=prev.downstream + t * d["initial_stream"][:, 1],
                    ),
                )
            )
        options = {
            "head_prev": old + t * d["previous"],
            "ss": ss + t * d["ss"],
            "sy": sy + t * d["sy"],
            "unconfined": True,
            "linear_tolerance": 1.0e-12,
            "npf_final_relative_tolerance": 1.0e-12,
        }
        if template:
            s.solve(transient=True, dt=0.25, **options)
            return s
        h, _ = s.solve_transient_npf(
            dt=periods[:, 0],
            source_factors=periods[:, 1] + t * d["source_factors"],
            **options,
        )
        values = [h[q].flat[i] for q, i, _, _ in observations]
        return 0.5 * sum(
            ((v - y) * w) ** 2
            for v, (_, _, y, w) in zip(values, observations, strict=True)
        ), values

    s = run(0.0, template=True)
    before = s.budget()["flux"]
    op = s.linearize()
    a = s.history_gradient(periods, observations, block=2)
    b = s.history_gradient(periods, observations, block=5)
    for key, x in a["gradient"].items():
        np.testing.assert_array_equal(x, b["gradient"][key])
    assert a["replayed"] == 5 and a["peak_checkpoints"] <= 5
    np.testing.assert_array_equal(before, s.budget()["flux"])
    op.checkpoint()
    cost, sim = run(0.0)
    np.testing.assert_allclose(a["simulated"], sim, atol=1e-11, rtol=0)
    np.testing.assert_allclose(a["cost"], cost, rtol=1e-10)
    expected = sum(np.vdot(x, a["gradient"][key]) for key, x in d.items())
    errors = []
    for eps in (1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6):
        hi = run(eps)[0]
        lo = run(-eps)[0]
        errors.append(abs(hi - cost - eps * expected))
        if eps in (1.0e-3, 1.0e-4):
            np.testing.assert_allclose(
                expected, (hi - lo) / (2 * eps), rtol=1e-5, atol=1e-10
            )
    assert errors[1] < 0.03 * errors[0]
    with pytest.raises(RuntimeError):
        s.history_gradient(periods, [(6, 1, 0.0, 1.0)])
    with pytest.raises(ValueError):
        s.solve_transient_npf(head_prev=old, steps=3, dt=[0.1, 0.1])
    np.testing.assert_array_equal(before, s.budget()["flux"])


def test_clean_build_parallel_and_repeatability():
    shape = (1, 262, 257)
    base = setup(shape)
    ref = None
    for threads in (1, 2, 4):
        s = model(shape, threads)
        s.build_from_layers(**base)
        h, _ = s.solve()
        cost, g = s.log_k_gradient([(8, 8.25, 0.34), (8, 8.2, 0.64), (22, 8.4, 2.0)])
        if ref is None:
            ref = (h, cost, g)
        else:
            for x, y in zip(ref, (h, cost, g), strict=True):
                np.testing.assert_array_equal(x, y)
        new = base | {"kx_field": 1.02 * base["kx_field"]}
        s.update_K_fields(**{k: new[k] for k in ["kx_field", "ky_field", "kz_field"]})
        updated, _ = s.solve()
        s.build_from_layers(**new)
        rebuilt, _ = s.solve()
        np.testing.assert_array_equal(updated, rebuilt)


@pytest.mark.parametrize("initial", [-0.1, 0.0, 1.0e-12, 1.0])
def test_rewet(initial):
    from DARCY_WARP_PACKAGE.validation.npf662_benchmark_cases import (
        make_layered_dry_source,
    )

    c = make_layered_dry_source(initial=initial)
    s = create_solver(dim=3, backend="rust", device="cpu", nx=2, ny=1, nz=1, dx=1.0)
    s.build_from_layers(
        z_interfaces=c.z_interfaces,
        kx_field=c.kx,
        ky_field=c.ky,
        kz_field=c.kz,
        active=c.active,
        bc_mask=c.fixed,
        bc_values=c.values,
        rhs=c.source,
        initial_head=c.initial,
    )
    h, info = s.solve(unconfined=True, acceptance_mode="independent")
    assert info["independent_acceptance"]["independent_accepted"]
    assert h.flat[0] > 0
    np.testing.assert_allclose(s.budget()["flux"].flat[0], 1.0, atol=1.0e-10)


@pytest.mark.parametrize("storage", [None, 1.0])
def test_delay_adjoint(storage):
    obs = [(4, 0, 11.2, 2.0), (10, 0, 12.0, 2.0), (11, 1, 11.45, 0.75)]
    delay = np.full((2, 4), 2.0)
    d = np.array([[0.5, -0.2, 0.9, 0.7], [0.2, -0.4, -0.1, 0.1]])

    def run(t):
        s = experiment(backend="rust", delay=delay + t * d, storage=storage)
        history = list(s.run())
        return 0.5 * sum(
            ((history[q].groundwater.head.flat[i] - y) * w) ** 2 for q, i, y, w in obs
        )

    s = experiment(backend="rust", delay=delay, storage=storage)
    initial = s._state()
    out = s.delay_gradient(obs)
    for k, x in s._state().items():
        np.testing.assert_array_equal(x, initial[k])
    np.testing.assert_allclose(out["cost"], run(0.0), rtol=1e-12)
    for eps in (1e-3, 1e-4):
        np.testing.assert_allclose(
            np.vdot(d, out["gradient"]),
            (run(eps) - run(-eps)) / (2 * eps),
            rtol=1e-5,
            atol=1e-10,
        )
    with pytest.raises(NotImplementedError):
        experiment(backend="rust", operating_heads=(11.0, 12.0)).delay_gradient(obs)


def test_two_cell_and_evt_thresholds():
    s = create_solver(dim=3, backend="rust", device="cpu", nx=2, ny=1, nz=1, dx=1.0)
    s.build_from_layers(
        z_interfaces=np.array([[[1.0, 1.0]], [[0.0, 0.0]]]),
        kx_field=2.0,
        ky_field=0.1,
        kz_field=1.0,
        active=True,
        initial_head=2.0,
        bc_mask=np.array([[[True, False]]]),
        bc_values=2.0,
        rhs=np.array([[[0.0, -0.3]]]),
        evt_entries=[
            ((0, 0, 1), 0.1, 2.0, 1.0, [], [], 0.5),
            ((0, 0, 1), 0.1, 1.0, 0.0, [], [], 0.7),
        ],
    )
    h, _ = s.solve()
    # 2*(2-h) = 0.3 + 0.1*(h-1) + 0.07.
    expected = 3.73 / 2.1
    np.testing.assert_allclose(h.flat[1], expected, rtol=0, atol=1.0e-12)
    np.testing.assert_allclose(
        s.budget()["chd"].sum(), 2.0 * (2.0 - expected), atol=1.0e-12
    )
    np.testing.assert_allclose(
        s.budget()["evt"], [0.1 * (expected - 1), 0.07], atol=1.0e-12
    )


def test_distributed_controls_and_prior():
    s = model()
    args = setup(s.shape)
    wells = [((0, 0, 2), -0.04), ((0, 0, 2), 0.01), ((0, 1, 3), -0.02)]
    rng = np.random.default_rng(64)
    obs = [(2, 8.5, 0.5), (2, 8.6, 0.2), (7, 8.3, 0.6)]
    z = rng.normal(size=s.shape) * 0.05
    d = rng.normal(size=s.shape)
    weight = 0.3
    s.build_from_layers(**args, R_field=0.002, wel_entries=wells)
    f, g, h, _info = s.log_k_objective(z, obs, prior_weight=weight)
    op = s.linearize()
    v = {"wel": rng.normal(size=3), "recharge": rng.normal(size=s.shape[1:]) * 0.01}
    seed = rng.normal(size=s.shape)
    p = op.vjp(seed, fields=tuple(v))
    expected = np.vdot(seed, op.jvp(v))
    np.testing.assert_allclose(
        expected, sum(np.vdot(x, p[k]) for k, x in v.items()), rtol=1.0e-8
    )
    assert p["wel"][0] == p["wel"][1]

    def run(t):
        w = [(c, q + t * v["wel"][j]) for j, (c, q) in enumerate(wells)]
        a = model()
        a.build_from_layers(**args, R_field=0.002 + t * v["recharge"], wel_entries=w)
        return np.vdot(seed, a.log_k_objective(z, obs)[2])

    for eps in (1e-3, 1e-4):
        hi, lo = [
            s.log_k_objective(z + t * d, obs, prior_weight=weight)[0]
            for t in (eps, -eps)
        ]
        np.testing.assert_allclose((hi - lo) / (2 * eps), np.vdot(d, g), rtol=1.0e-5)
        np.testing.assert_allclose(
            (run(eps) - run(-eps)) / (2 * eps), expected, rtol=1e-6
        )
    restored = s.log_k_objective(z, obs, prior_weight=weight)
    assert f == restored[0]
    np.testing.assert_array_equal(h, restored[2])
    np.testing.assert_array_equal(g, restored[1])


def test_low_courant_storage_derivative():
    from DARCY_WARP_PACKAGE.physics.sfr import ChannelState

    reach = Reach(10.0, 3.0, 8.0, 0.5, 0.001, 0.001, 0.03, (0, 0, 2))
    net = SFRNetwork([reach], [])
    pkg = SFRPackage(
        net,
        inflow=[1.0],
        lateral=[0.01],
        storage_weight=0.8,
        depth_tolerance=1.0e-10,
        use_graph=False,
    )

    def run(t):
        s = model()
        s.build_from_layers(**setup(s.shape), sfr_packages=(pkg,))
        st = ChannelState(
            np.array([1.0 + t * 0.1]), np.array([1.1 - t * 0.08]), net.fingerprint
        )
        s.restore_sfr_state(states=(st,))
        h, info = s.solve(transient=True, dt=0.1, head_prev=8.5, ss=0.001)
        assert 0.0 < info["streams"][0, 5] < 1.0
        return s, h, info["streams"][:, :4]

    s, _, _ = run(0.0)
    d = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.1, -0.08]])
    tangent = s.linearize().action({"sfr": d}, ["sfr", "head"])
    for eps in (1.0e-3, 1.0e-4):
        _, a, b = run(eps)
        _, c, e = run(-eps)
        np.testing.assert_allclose(
            tangent["head"], (a - c) / (2 * eps), atol=1e-9, rtol=1e-5
        )
        np.testing.assert_allclose(
            tangent["sfr"], (b - e) / (2 * eps), atol=1e-9, rtol=1e-5
        )


def test_tabular_manning_section():
    from DARCY_WARP_PACKAGE.physics.sfr import manning_flow

    reach = Reach(
        100.0,
        2.0,
        10.0,
        0.5,
        0.0,
        0.001,
        0.03,
        (0, 0, 1),
        cross_section=(
            (0.0, 0.8, 1.0),
            (0.4, 0.5, 1.2),
            (0.8, 0.0, 0.9),
            (1.2, 0.0, 0.7),
            (1.6, 0.3, 1.5),
            (2.0, 0.7, 2.0),
        ),
    )
    pkg = SFRPackage(
        SFRNetwork([reach], []),
        inflow=[2.5],
        lateral=[0.0],
        depth_tolerance=1e-10,
        use_graph=False,
    )
    s = model()
    s.build_from_layers(**setup(s.shape), sfr_packages=(pkg,))
    _, info = s.solve()
    np.testing.assert_allclose(
        manning_flow(depth=info["streams"][0, 0], reach=reach),
        2.5,
        atol=1e-10,
        rtol=0.0,
    )


def test_threaded_ensemble_order_and_paired_predictions():
    from examples.integrated_uncertainty import compare

    args = {"count": 4, "seed": 137}
    rust = list(compare(**args, backend="rust", workers=2))
    serial = list(compare(**args, backend="rust"))
    assert rust == serial
    for r, w in zip(rust, compare(**args), strict=True):
        assert r["model"] == w["model"]
        for k, v in r.items():
            if k != "model":
                np.testing.assert_allclose(v, w[k], rtol=1e-6, atol=1e-7, err_msg=k)


def test_canterbury_adapter_on_generated_inputs():
    import warp as wp

    from working_tests.benchmark_npf_canterbury import measure

    wp.init()
    y, x = np.indices((6, 12))
    fixed = (x == 0) | (x == 11)
    top = 80.0 + 0.05 * y
    d = {
        "active": np.ones_like(x),
        "bc_mask": fixed,
        "aq_thickness": np.full_like(x, 40.0),
        "transmissivity": 100.0 + 0.1 * x,
        "mass_balance_ghb_conductance": np.where(x == 6, 0.1, 0.0),
        "top": top,
        "bc_values": np.where(fixed, top - x * 0.25, 0.0),
        "recharge": np.full(x.shape, 0.0001),
        "gh_head": top - 0.2,
        "obs_i": np.array([0, 1, 4, 4]),
        "obs_j": np.array([2, 4, 7, 7]),
        "obs": np.array([80.0, 81.0, 80.0, 81.0]),
        "sigma": np.array([1.0, 0.2, 0.1, 0.5]),
    }
    reference, _ = measure(d, "cpu", "packed", levels=None)
    h, result = measure(d, "cpu", "rust", reference=reference, check_gradient=True)
    np.testing.assert_allclose(h, reference, atol=1.0e-8, rtol=0.0)
    assert result["dot_error"] < 1.0e-8


@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.float64])
@pytest.mark.parametrize("vary", [False, True])
def test_native_and_independent_schedule_dtypes(dtype, vary):
    rates = np.zeros((2, 1, 14), dtype=dtype)
    rates[1, 0, 6] = 1
    rates = rates[:, :, ::2] if vary else rates[1, :, ::2]
    heads = []
    for acceptance in ("native", "independent"):
        s = model((1, 1, 7))
        s.build_from_layers(**setup(s.shape))
        h, _ = s.solve_transient_npf(
            dt=[1, 2], recharge_rates=rates, head_prev=8.5, ss=0.01,
            acceptance_mode=acceptance,
        )
        heads.append(h)
    np.testing.assert_allclose(*heads, rtol=0, atol=1e-10)
    with pytest.raises(ValueError, match="real numeric"):
        s.solve_transient_npf(
            dt=[1, 2], recharge_rates=rates.astype(complex), head_prev=8.5,
            ss=0.01, acceptance_mode="native",
        )


@pytest.mark.parametrize("free", [0, 1])
def test_coupled_audit_is_invariant_under_reflection(free):
    from DARCY_WARP_PACKAGE.integrated import Aquifer, Grid
    from DARCY_WARP_PACKAGE.integrated.rust_backend import Groundwater

    fixed = np.ones((1, 1, 2), bool)
    fixed[0, 0, free] = False
    head = np.full(fixed.shape, 5.0)
    aq = Aquifer(
        grid=Grid([0.0, 10.0, 20.0], [0.0, 10.0]),
        interfaces=np.array([10.0, 0.0])[:, None, None],
        initial_head=head, k=10.0, ss=0.0, fixed=fixed,
    )
    driver = Groundwater(aq, 1)
    recharge = np.zeros((1, 2))
    recharge[0, free] = 120
    result = driver.solve(
        head=head, channel=None, seconds=86400, recharge=recharge,
        wells=[(0, 0, free)], pumping=[20.0], lateral=[],
    )
    b = driver.model._coupled_budget()
    np.testing.assert_allclose(result.head[0, 0, free], 6.0)
    np.testing.assert_allclose(b["residual"], 0, atol=1e-11)
    # Free cell has 120 recharge, 20 pumping and 100 net outward flux.
    # Fixed cell has 100 net inward flux and 100 of CHD extraction.
    np.testing.assert_allclose(b["gross"][0, 0, [free, 1 - free]], [240, 200])


def test_fixed_stage_stream_supply_and_line_cycle():
    """Reach 0 loses its entire supply. Reach 1 gains from the aquifer."""
    shape = (3, 9, 11)
    data = setup(shape)
    data["kz_field"] *= 1e4
    data["active"] = np.ones(shape, dtype=bool)
    data["active"][1, 3, 3] = False
    data["rhs"][~data["active"]] = 0
    reaches = [
        Reach(10.0, 2.0, 8.0, 0.5, 0.1, 0.001, 0.03, (0, 2, 2)),
        Reach(10.0, 2.0, 7.0, 0.5, 0.01, 0.001, 0.03, (0, 2, 5)),
    ]
    pkg = SFRPackage(
        SFRNetwork(reaches, [(0, 1, 1.0)]),
        inflow=[0.1, 0.0],
        lateral=[0.0, 0.0],
        reach_status=[-1, -1],
        constant_stage=[11.0, 8.0],
    )
    with model(shape) as s:
        s.build_from_layers(**data, sfr_packages=(pkg,))
        controls = dict(
            unconfined=True,
            transient=True,
            ss=1e-4,
            sy=0.2,
            head_prev=8.5,
            dt=0.7,
            npf_final_relative_tolerance=1e-9,
            npf_final_head_tolerance_m=1e-6,
            linear_tolerance=1e-5,
            acceptance_mode="independent",
        )
        h, info = s.solve(**controls)
        assert info["krylov_method"] == "FGMRES"
        assert info["independent_acceptance"]["independent_accepted"]
        assert info["streams"][0, 0] == 0.0
        assert info["streams"][0, 1] == 0.0
        assert info["streams"][0, 2] == -0.1
        assert info["streams"][1, 2] > 0.0
        for stages in ([11.0, 8.0], [7.5, 8.2]):
            updated = replace(pkg, constant_stage=stages)
            s.update_sfr_packages(packages=(updated,))
            h, info = s.solve(**controls)
            ref = updated.evaluate(head=h, active=data["active"], fixed=data["bc_mask"])
            np.testing.assert_allclose(
                info["streams"][:, :4],
                np.column_stack((ref.depth, ref.outflow, ref.exchange, ref.upstream)),
                atol=1e-10,
            )
        assert info["streams"][0, 0] == info["streams"][0, 2] == 0.0
        s.update_sfr_packages(packages=(replace(pkg, reach_status=[1, -1]),))
        with pytest.raises(NotImplementedError):
            s.solve(**controls)


@pytest.mark.parametrize("backend", ["rust", "rust-native"])
def test_fixed_stage_stream_tangent_and_adjoint(backend):
    # Downstream reach comes first in public order. The upstream reach is
    # supply-limited. Its discharge and its discharge derivative are zero.
    network = SFRNetwork(
        [
            Reach(10.0, 2.0, 7.0, 0.5, 0.01, 0.001, 0.03, (0, 0, 3)),
            Reach(10.0, 2.0, 8.0, 0.5, 0.1, 0.001, 0.03, (0, 0, 2)),
        ],
        [(1, 0, 1.0)],
    )
    direction = np.zeros((2, 7))
    direction[0, 3] = 0.003
    direction[1, 0] = 0.01

    def solve(t):
        pkg = SFRPackage(
            network,
            inflow=[0.0, 0.1 + t * direction[1, 0]],
            lateral=[0.0, 0.0],
            bed_k_values=[0.01 + t * direction[0, 3], 0.1],
            reach_status=[-1, -1],
            constant_stage=[8.0, 11.0],
        )
        s = model((2, 2, 5), backend=backend)
        s.build_from_layers(**setup(s.shape), sfr_packages=(pkg,))
        h, info = s.solve()
        return s, h, info["streams"][:, :4]

    s, h, streams = solve(0.0)
    op = s.linearize()
    tan = op.action({"sfr": direction}, ["head", "sfr"])
    rng = np.random.default_rng(472)
    seeds = {"head": rng.normal(size=h.shape), "sfr": rng.normal(size=streams.shape)}
    adj = op.action(seeds, ["sfr"], reverse=True)
    np.testing.assert_allclose(
        np.vdot(direction, adj["sfr"]),
        sum(np.vdot(tan[k], seed) for k, seed in seeds.items()),
        atol=1e-10,
    )
    eps = 1e-4
    _, hp, fp = solve(eps)
    _, hm, fm = solve(-eps)
    np.testing.assert_allclose(tan["sfr"], (fp - fm) / (2 * eps), atol=1e-8)
    np.testing.assert_allclose(tan["head"], (hp - hm) / (2 * eps), atol=1e-8)


def test_native_checks_by_default_for_layered_rust(monkeypatch):
    with model() as m:
        m.build_from_layers(**setup(m.shape))
        expected, checked = m.solve(acceptance_mode="independent")
        assert checked["independent_acceptance"]["independent_accepted"]
        assert checked["independent_audit_performed"]

        def no_audit(*args, **kwargs):
            pytest.fail("Unexpected independent assembly on the native path")

        monkeypatch.setattr(m, "_audit_forcing", no_audit)
        h, info = m.solve()
        np.testing.assert_array_equal(h, expected)
        assert info["physical_acceptance"] == checked["physical_acceptance"]
        assert info["backend"] == "rust" and info["acceptance_mode"] == "native"
        assert not info["independent_audit_performed"]
        assert info["independent_acceptance"] is None
        times = [0.1, 0.2]
        for schedules in ({}, {"sfr_forcing": [(), ()]}):
            a, trace = m.solve_transient_npf(
                dt=times, head_prev=h, ss=0.01, **schedules
            )
            assert trace["accepted_steps"] == len(times)
            assert all(step["acceptance_mode"] == "native" for step in trace["periods"])
            assert np.isfinite(a).all()


@pytest.mark.parametrize("backend", ["rust-native"])
def test_sparse_layered_against_host_and_integrated_replay(backend, tmp_path):
    device = os.environ.get("DW_TEST_DEVICE", "cpu")
    shape = (2, 3, 6)
    cases = []
    for mode in ("rust", backend):
        flow = model(shape, backend=mode)
        flow.build_from_layers(**setup(shape), wel_entries=[((0, 1, 2), -0.07)])
        h, info = flow.solve(acceptance_mode="independent")
        assert info["independent_acceptance"]["independent_accepted"]
        if mode == backend:
            assert info["compute"]["device"] == device
            assert info["compute"]["iterations"] > 0
            assert info["krylov_method"] == "GMRES"
        cases.append((h, flow.budget()))
    np.testing.assert_allclose(cases[0][0], cases[1][0], atol=1e-9, rtol=0.0)
    for name in ("flux", "storage", "chd", "source", "ghb", "wel"):
        np.testing.assert_allclose(cases[0][1][name], cases[1][1][name], atol=1e-9)

    host = experiment(backend="rust")
    native = experiment(backend=backend, device=device)
    for _ in range(3):
        expected, actual = host.advance(), native.advance()
        assert actual.seconds == expected.seconds
        assert abs(actual.budget.residual) < 1e-8
        for name in ("head", "outlet", "stream_gain", "pumping", "stage"):
            np.testing.assert_allclose(
                getattr(expected.groundwater, name),
                getattr(actual.groundwater, name),
                atol=2e-8,
                rtol=1e-9,
            )
    native.save(tmp_path / "state.bin")
    full = native.advance()
    restored = experiment(backend=backend, device=device)
    restored.load(tmp_path / "state.bin")
    replay = restored.advance()
    np.testing.assert_array_equal(replay.groundwater.head, full.groundwater.head)
    assert replay.budget == full.budget
