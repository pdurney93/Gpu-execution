// SPDX-License-Identifier: AGPL-3.0-only
use dw_core::kcycle::{
    unconfined::{Controls, Model, Storage},
    CycleKind,
};

fn strip(h: usize, w: usize) -> Model {
    let n = h * w;
    let mut fixed = vec![0; n];
    for j in 0..h {
        fixed[j * w] = 1;
        fixed[(j + 1) * w - 1] = 1;
    }
    Model {
        shape: [h, w],
        dx: 2.,
        active: vec![1; n],
        fixed,
        values: vec![5.; n],
        conductivity: vec![2.; n],
        bottom: vec![0.; n],
        top: vec![5.; n],
        recharge: vec![0.001; n],
        initial_head: vec![5.; n],
    }
}

fn precise(kind: CycleKind) -> Controls {
    Controls {
        kind,
        hclose: 1e-9,
        abs_tol_min: 1e-10,
        rel_tol: 1e-10,
        dh_rms_tol: 1e-9,
        min_coarse_cells: 32,
        ..Controls::input_defaults()
    }
}

#[test]
fn saturated_parabola_odd_edges_and_no_flow_gap() {
    let (h, w) = (29, 45);
    let mut model = strip(h, w);
    // Split the strip in two. Both have a prescribed left and right edge.
    model.active[14 * w..15 * w].fill(0);
    model.fixed[14 * w..15 * w].fill(0);
    for kind in [CycleKind::K, CycleKind::V] {
        let solution = model.solve(&precise(kind)).unwrap();
        for (i, &head) in solution.head.iter().enumerate() {
            let x = i % w;
            let exact = if i / w == 14 {
                0.
            } else {
                5. + 0.001 * 4. * (x * (w - 1 - x)) as f64 / (2. * 2. * 5.)
            };
            assert!((head - exact).abs() < 1e-8, "{kind:?} {i} {head} {exact}");
        }
        let b = solution.balance;
        assert!((b.inflow - 0.004 * ((h - 1) * (w - 2)) as f64).abs() < 1e-12);
        assert!((b.inflow - b.outflow).abs() < 1e-6);
    }
}

#[test]
fn storage_crosses_both_contacts_in_both_directions() {
    let mut m = strip(1, 3);
    let storage = Storage {
        dt: 2.,
        sy: 0.2,
        ss: 0.01,
    };
    // The centre cell moves from below the base to one metre above
    // the top. Both boundaries end at the new head, so face fluxes vanish.
    let dy = 5. * storage.sy;
    let ds = (5. * 5. / 2. + 5.) * storage.ss;
    for (old, new, sign) in [(-1., 6., 1.), (6., -1., -1.)] {
        m.initial_head.fill(old);
        m.values.fill(new);
        m.recharge.fill(sign * (dy + ds) / storage.dt);
        let result = m.solve_step(&precise(CycleKind::V), storage).unwrap();
        assert!((result.head[1] - new).abs() < 1e-8);
        let b = result.balance;
        assert!((b.sy_rate - sign * dy * 2.).abs() < 1e-8);
        assert!((b.ss_rate - sign * ds * 2.).abs() < 1e-8);
        assert!((b.inflow - b.outflow).abs() < 1e-7);
    }
}

#[test]
fn no_false_success_for_invalid_or_unconverged_models() {
    let mut m = strip(3, 7);
    let c = Controls {
        max_outer_iterations: 1,
        ..precise(CycleKind::V)
    };
    assert!(m.solve(&c).err().unwrap().contains("did not converge"));
    assert!(m
        .solve_step(
            &c,
            Storage {
                dt: 0.,
                ss: 0.,
                sy: 0.1
            }
        )
        .is_err());
    m.fixed.fill(0);
    assert!(m.solve(&c).err().unwrap().contains("unanchored"));
    m.fixed[0] = 1;
    m.recharge[2] = f64::NAN;
    assert!(m.solve(&c).is_err());
    m.initial_head.pop();
    assert!(m.solve(&c).is_err());
}

#[test]
fn v_cycle_parallel_is_bitwise_repeatable() {
    for accelerated in [false, true] {
        check_parallel(accelerated);
    }
}
fn check_parallel(accelerated: bool) {
    let mut m = strip(173, 191);
    m.top.fill(8.);
    let mut c = Controls::default();
    c.use_cpu_v(true);
    c.fcg = accelerated;
    let step = Storage {
        dt: 7.,
        sy: 0.2,
        ss: 1e-5,
    };
    let solve = |n| {
        dw_core::worker_pool(n)
            .unwrap()
            .install(|| m.solve_step(&c, step))
            .unwrap()
    };
    let a = solve(1);
    let b = solve(4);
    assert!(a
        .head
        .iter()
        .zip(b.head)
        .all(|(x, y)| x.to_bits() == y.to_bits()));
    assert_eq!(a.cycles, b.cycles);
    assert_eq!(a.outer_iterations, b.outer_iterations);
    assert_eq!(a.balance.max_head_residual, b.balance.max_head_residual);
}

#[test]
fn closed_basin_is_anchored_by_storage_only_for_transient_flow() {
    let mut m = strip(5, 7);
    m.fixed.fill(0);
    m.initial_head.fill(2.);
    let c = precise(CycleKind::V);
    assert!(m.solve(&c).is_err());
    let sol = m
        .solve_step(
            &c,
            Storage {
                dt: 7.,
                sy: 0.2,
                ss: 0.,
            },
        )
        .unwrap();
    let expected = 2. + 7. * 0.001 / 0.2;
    for h in sol.head {
        assert!((h - expected).abs() < 1e-8);
    }
    assert!((sol.balance.inflow - sol.balance.outflow).abs() < 1e-8);
}

#[test]
fn contact_predictor_cannot_anchor_an_unforced_or_outward_step() {
    let mut m = strip(8, 8);
    m.fixed.fill(0);
    let sto = Storage {
        dt: 1.,
        sy: 0.2,
        ss: 0.,
    };
    for (start, recharge) in [(0., -0.1), (5., 0.1), (0., 0.), (5., 0.)] {
        m.initial_head.fill(start);
        m.recharge.fill(recharge);
        assert!(m
            .solve_step(&Controls::default(), sto)
            .err()
            .unwrap()
            .contains("unanchored"));
    }
}

#[test]
fn thin_band_transpose_preserves_variable_faces_and_inactive_cells() {
    let (h, w) = (5, 128);
    let mut a = strip(h, w);
    let mut b = strip(w, h);
    for i in 0..h * w {
        a.conductivity[i] += (i % 13) as f64;
        if i == w * 2 + 5 {
            a.active[i] = 0;
            a.initial_head[i] = -1e30;
        }
        let j = i % w * h + i / w;
        b.active[j] = a.active[i];
        b.fixed[j] = a.fixed[i];
        b.initial_head[j] = a.initial_head[i];
        b.conductivity[j] = a.conductivity[i];
    }
    let c = precise(CycleKind::V);
    let x = a.solve(&c).unwrap();
    let y = b.solve(&c).unwrap();
    assert!(x.band_solves > 0 && y.band_solves > 0);
    for i in 0..h * w {
        assert!((x.head[i] - y.head[i % w * h + i / w]).abs() < 1e-11);
    }
    a.values[0] = 1e20;
    assert!(a.solve(&c).is_err());
    a.values[0] = 5.;
    a.initial_head[20] = -1e20;
    assert!(a.solve(&c).is_err());
}

#[test]
fn flow_checks_are_mandatory_without_a_reference() {
    let mut m = strip(8, 101);
    m.top.fill(120.);
    m.initial_head.fill(100.);
    m.values.fill(100.);
    m.conductivity.fill(1000.);
    let c = Controls {
        max_levels: 1,
        max_outer_iterations: 1,
        max_cycles: 1,
        nu_coarse: 1,
        ..Controls::default()
    };
    // The small update and diagonal-scaled residual pass the old head gates.
    let error = m.solve(&c).err().unwrap();
    assert!(error.contains("flow closure"), "{error}");
}

#[test]
fn accelerated_profiles_preserve_fixed_heads_across_a_conductive_channel() {
    // Saturation and K are constant along each row, including the high-K
    // channel. The exact head is linear even across the material interface.
    let (ny, nx) = (33, 65);
    let mut m = strip(ny, nx);
    m.recharge.fill(0.);
    for row in 0..ny {
        m.values[row * nx] = 8.;
    }
    m.conductivity[16 * nx..17 * nx].fill(2000.);
    for kind in [CycleKind::V, CycleKind::K] {
        let mut c = Controls::default();
        c.use_cpu_v_fcg();
        c.kind = kind;
        c.hclose = 1e-7;
        let sol = m.solve(&c).unwrap();
        assert!(sol.cycles > 0);
        for (i, &h) in sol.head.iter().enumerate() {
            let exact = 8. - 3. * (i % nx) as f64 / (nx - 1) as f64;
            assert!((h - exact).abs() < 1e-6, "{kind:?} {i} {h} {exact}");
            if m.fixed[i] != 0 {
                assert_eq!(h, m.values[i]);
            }
        }
        assert!(sol.balance.max_cell_ratio <= 1.);
    }
}

#[test]
fn general_head_can_anchor_and_close_a_transient_component() {
    use dw_core::kcycle::unconfined::{Conditions, GeneralHead};

    // Each free cell receives 1.4 volume/day. At h=3, GHB removes
    // 2*3*0.2*(3-2.5)=0.6 and storage takes up 4*0.2*(3-2)=0.8.
    for (ny, nx) in [(1, 1), (3, 31), (17, 19)] {
        let n = ny * nx;
        let mut m = strip(ny, nx);
        m.initial_head.fill(2.);
        m.fixed.fill(0);
        m.recharge.fill(0.35);
        let mut c = Controls::default();
        c.use_cpu_v_fcg();
        c.hclose = 1e-9;
        let b = GeneralHead {
            stage: vec![2.5; n],
            factor: vec![0.2; n],
        };
        let terms = Conditions {
            storage: Some(Storage {
                dt: 1.,
                sy: 0.2,
                ss: 0.,
            }),
            ghb: Some(&b),
        };
        let sol = m.solve_with(&c, terms).unwrap();
        assert!(sol.head.iter().all(|h| (h - 3.).abs() < 1e-8));
        assert!((sol.balance.ghb_rate / n as f64 + 0.6).abs() < 1e-8);
        assert!((sol.balance.sy_rate / n as f64 - 0.8).abs() < 1e-8);
        let steady = m
            .solve_with(
                &c,
                Conditions {
                    storage: None,
                    ghb: Some(&b),
                },
            )
            .unwrap();
        assert!((steady.balance.ghb_rate / n as f64 + 1.4).abs() < 1e-6);
        m.fixed[0] = 1;
        assert!(m.solve_with(&c, terms).is_err());
    }
}

#[test]
fn default_uses_the_standalone_accelerated_v_cycle() {
    let m = strip(33, 57);
    let mut tuned = Controls::input_defaults();
    assert!(!tuned.fcg);
    tuned.use_cpu_v_fcg();
    let defaults = Controls::default();
    assert!(defaults.fcg && defaults.kind == CycleKind::V);
    let a = m.solve(&defaults).unwrap();
    let b = m.solve(&tuned).unwrap();
    assert_eq!(
        (a.cycles, a.outer_iterations),
        (b.cycles, b.outer_iterations)
    );
    assert_eq!(a.head, b.head);
}

#[test]
fn confined_uses_full_thickness_and_an_elastic_storage_datum() {
    for (height, width) in [(3, 37), (33, 52)] {
        let mut m = strip(height, width);
        m.fixed.fill(0);
        m.initial_head.fill(-2.);
        let c = Controls::confined();
        assert!(m.solve(&c).is_err());
        for dt in [1., 7., 30.] {
            let storage = Storage {
                sy: 0.,
                ss: 0.001,
                dt,
            };
            let sol = m.solve_step(&c, storage).unwrap();
            let dh = 0.001 * dt / (0.001 * 5.);
            for (new, old) in sol.head.iter().zip(&m.initial_head) {
                assert!((new - old - dh).abs() < 1e-8);
            }
            assert_eq!(sol.outer_iterations, 0);
            assert_eq!(sol.balance.sy_rate, 0.);
            assert!((sol.balance.ss_rate - 0.004 * (width * height) as f64).abs() < 1e-8);
            m.initial_head = sol.head;
        }
        assert!(m
            .solve_step(
                &c,
                Storage {
                    sy: 0.1,
                    ss: 0.001,
                    dt: 1.
                }
            )
            .is_err());
    }
}

#[test]
fn steady_confined_preserves_pressure_heads() {
    let mut m = strip(25, 50);
    m.values.fill(20.);
    let sol = m.solve(&Controls::confined()).unwrap();
    for (i, h) in sol.head.iter().enumerate() {
        let x = (i % 50) as f64;
        let expected = 20. + 0.001 * 4. * x * (49. - x) / (2. * 2. * 5.);
        assert!((h - expected).abs() < 1e-8);
    }
}

#[test]
fn backend_cannot_bypass_fixed_heads_or_host_convergence() {
    use dw_core::kcycle::{
        backend::{CycleBackend, System},
        unconfined::Conditions,
    };

    struct Fault(&'static str);
    impl CycleBackend for Fault {
        fn begin(&mut self, s: System<'_>) -> dw_core::Result<()> {
            assert_eq!(s.initial.len(), 17 * 19);
            assert!(s.fcg && s.levels.len() > 1);
            assert!(!s.levels[0].free[0]);
            assert_eq!(s.levels[1].width, 10);
            assert_eq!(s.rhs[1], 0.004);
            Ok(())
        }
        fn advance(&mut self, _: usize, x: &mut [f64]) -> dw_core::Result<()> {
            match self.0 {
                "fixed" => x[0] += 1.,
                "nan" => x[1] = f64::NAN,
                "stall" => (),
                _ => return Err("readback failed".into()),
            }
            Ok(())
        }
    }
    let model = strip(17, 19);
    for (fault, msg) in [
        ("fixed", "invalid backend result"),
        ("nan", "invalid backend result"),
        ("stall", "did not converge"),
        ("error", "readback failed"),
    ] {
        let result = model.solve_on(
            &Controls::confined(),
            Conditions::default(),
            Some(&mut Fault(fault)),
        );
        assert!(result.err().unwrap().contains(msg));
    }
    // Narrow problems still use the host banded solve.
    let result = strip(4, 17)
        .solve_on(
            &Controls::confined(),
            Conditions::default(),
            Some(&mut Fault("error")),
        )
        .unwrap();
    assert_eq!(result.band_solves, 1);
}

#[test]
fn exchange_is_independent_of_transmissivity_and_initial_guess() {
    use dw_core::kcycle::unconfined::{Conditions, Exchange};
    for height in [2, 17] {
        let mut m = strip(height, 19);
        m.fixed.fill(0);
        m.recharge.fill(0.);
        m.initial_head.fill(2.);
        let n = m.active.len();
        let exchange = Exchange {
            conductance: &vec![2.; n],
            stage: &vec![3.; n],
        };
        let c = Controls {
            hclose: 1e-9,
            ..Controls::default()
        };
        let b = Conditions {
            storage: Some(Storage {
                dt: 1.,
                sy: 0.25,
                ss: 0.,
            }),
            ghb: None,
        };
        // 2(3 - h) = 4 * 0.25 (h - 2). The guess is not the storage datum.
        let x = m
            .solve_with_exchange(&c, b, Some(exchange), Some(&vec![4.; n]), None)
            .unwrap();
        assert!(x.head.iter().all(|h| (h - 8. / 3.).abs() < 1e-8));
        assert!((x.balance.sy_rate - 2. / 3. * n as f64).abs() < 1e-6);
        assert_eq!(x.balance.ghb_rate, 0.);
        let x = m
            .solve_with_exchange(&c, Conditions::default(), Some(exchange), None, None)
            .unwrap();
        assert!(x.head.iter().all(|h| (h - 3.).abs() < 1e-8));
        let bad = Exchange {
            conductance: &vec![-1.; n],
            ..exchange
        };
        assert!(m.solve_with_exchange(&c, b, Some(bad), None, None).is_err());
        assert!(m
            .solve_with_exchange(&c, b, Some(exchange), Some(&[0.]), None)
            .is_err());
    }
}

#[test]
fn transient_warm_start_counts_the_first_linear_update() {
    let mut m = strip(4, 5);
    m.initial_head.fill(2.);
    m.fixed.fill(0);
    m.recharge.fill(0.02);
    let storage = Storage {
        dt: 2.,
        sy: 0.2,
        ss: 0.,
    };
    let mut controls = Controls {
        warm_start_picard: true,
        max_outer_iterations: 1,
        omega: 1.,
        omega_max: 1.,
        ..Controls::default()
    };
    assert!(m.solve_step(&controls, storage).is_err());
    controls.max_outer_iterations = 4;
    let solution = m.solve_step(&controls, storage).unwrap();
    assert_eq!(solution.band_solves, 2);
    assert!(solution.head.iter().all(|h| (h - 2.2).abs() < 1e-11));
}
