// SPDX-License-Identifier: AGPL-3.0-only
use dw_core::sparse::{Cpu, SparseBackend};
use dw_coupling::{
    aquifer::{Aquifer, Boundary, Contact, Solution},
    transport::{Inflow, Interval, Outflow},
    Grid,
};

#[test]
fn reversal_keeps_both_donors_and_dry_idle_cells() {
    let mut packet = Interval {
        start_m3: vec![1., 1., 0.],
        end_m3: vec![1., 1., 0.],
        concentration: vec![1., 0., 0.],
        ..Default::default()
    };
    packet.face(0, 1, 0., Some(2.)).unwrap();
    let result = packet.solve(&mut Cpu).unwrap();
    assert_eq!(packet.transfers.len(), 2);
    assert!((result.concentration[0] - 2. / 3.).abs() < 1e-13);
    assert!((result.concentration[1] - 1. / 3.).abs() < 1e-13);
    assert_eq!(result.concentration[2], 0.);
    assert!(result.budget.relative_mass_error.abs() < 1e-13);
    assert!(packet.face(0, 1, 2., Some(1.)).is_err());
}

#[test]
fn check_each_cell_even_if_global_water_closes() {
    let mut packet = Interval {
        start_m3: vec![1., 1.],
        end_m3: vec![0.5, 1.5],
        concentration: vec![1., 0.],
        ..Default::default()
    };
    assert!(packet.solve(&mut Cpu).unwrap_err().contains("cell 0"));
    packet.face(1, 0, -0.5, None).unwrap();
    packet.solve(&mut Cpu).unwrap();
    packet.transfers[0].from = 2;
    assert!(packet.solve(&mut Cpu).is_err());
}

#[test]
fn injection_and_extraction_on_one_cell_have_distinct_mass() {
    let packet = Interval {
        start_m3: vec![1.],
        end_m3: vec![1.],
        concentration: vec![0.],
        inflows: vec![Inflow {
            cell: 0,
            volume_m3: 0.25,
            concentration: 5.,
        }],
        outflows: vec![Outflow {
            cell: 0,
            volume_m3: 0.25,
        }],
        ..Default::default()
    };
    let result = packet.solve(&mut Cpu).unwrap();
    assert!((result.concentration[0] - 1.).abs() < 1e-13);
    assert!((result.budget.output_mass - 0.25).abs() < 1e-13);
}

#[test]
fn verify_local_tracer_even_when_device_preserves_total() {
    use dw_core::sparse::{Controls, Report, System};
    struct Broken;
    impl SparseBackend for Broken {
        fn solve_sparse(&mut self, _: System<'_>, _: Controls) -> dw_core::Result<Report> {
            Ok(Report {
                x: vec![0., 1.],
                initial_residual: 0.,
                residual: 0.,
                iterations: 1,
            })
        }
    }
    let packet = Interval {
        start_m3: vec![1., 1.],
        end_m3: vec![1., 1.],
        concentration: vec![1., 0.],
        ..Default::default()
    };
    assert!(packet
        .solve(&mut Broken)
        .unwrap_err()
        .contains("tracer imbalance"));
}

fn aquifer() -> Aquifer {
    Aquifer {
        bottom_m: vec![0.],
        top_m: vec![5.],
        conductivity_m_day: vec![1.],
        specific_yield: 0.25,
        boundaries: vec![],
    }
}

const CELL: Grid = Grid {
    rows: 1,
    cols: 1,
    dx_m: 1.,
};

fn contact(volume: &f64) -> Contact<'_> {
    Contact {
        mask: &[true],
        bed_m: &[2.],
        predictor_m3: std::slice::from_ref(volume),
    }
}

fn check_single_cell(a: &Aquifer, previous: f64, recharge: f64, predictor: f64, solved: &Solution) {
    let area = 1.;
    let old_groundwater =
        a.specific_yield * (previous.clamp(a.bottom_m[0], a.top_m[0]) - a.bottom_m[0]) * area;
    let groundwater_change = solved.groundwater_storage_m3[0] - old_groundwater;
    let surface_change = solved.surface_storage_m3[0] - predictor;
    let residual = groundwater_change + surface_change - recharge;
    assert!(solved.surface_storage_m3[0] >= 0.);
    assert!((solved.to_surface_m3[0] - surface_change).abs() < 1e-12);
    assert!(residual.abs() < 1e-9, "independent residual {residual}");
    assert!((solved.conservation_error_m3[0] - residual).abs() < 1e-12);
    assert!(solved.max_cell_conservation_error_m3 < 1e-9);
}

#[test]
fn finite_supply_and_both_contact_switches() {
    // 1 m² cell, bed at 2 m. Storage uptake is 0.25 * change in head.
    for (h, volume, leakage, expected) in [
        (1., 0.1, 0., 1.4),
        (1., 0.5, 0., 2.2),
        (2.5, 0., 0., 2.1),
        (2.1, 0.1, -0.15, 1.9),
    ] {
        let a = aquifer();
        let solved = a
            .solve(
                CELL,
                86400.,
                &[h],
                &[leakage],
                Some(contact(&volume)),
                &mut Cpu,
            )
            .unwrap();
        assert!((solved.head_m[0] - expected).abs() < 1e-10);
        assert!(solved.to_surface_m3[0] >= -volume);
        assert!((solved.to_surface_m3[0] + 0.25 * (expected - h) - leakage).abs() < 1e-10);
        check_single_cell(&a, h, leakage, volume, &solved);
        if (h >= 2.) != (expected >= 2.) {
            assert_eq!(solved.active_set_iterations, 2);
        }
    }
}

#[test]
fn wet_to_dry_solution_cannot_accept_the_wet_equation() {
    let a = aquifer();
    let solved = a
        .solve(
            CELL,
            86400.,
            &[2.1],
            &[-0.15],
            Some(contact(&0.1)),
            &mut Cpu,
        )
        .unwrap();
    assert!((solved.head_m[0] - 1.9).abs() < 1e-10);
    check_single_cell(&a, 2.1, -0.15, 0.1, &solved);
}

#[test]
fn negative_recharge_does_not_reactivate_an_invalid_wet_state() {
    let mut a = aquifer();
    a.top_m = vec![2.];
    let solved = a
        .solve(
            CELL,
            3600.,
            &[1.9],
            &[-0.011],
            Some(contact(&0.026)),
            &mut Cpu,
        )
        .unwrap();
    assert!((solved.head_m[0] - 1.96).abs() < 1e-10);
    check_single_cell(&a, 1.9, -0.011, 0.026, &solved);
}

#[test]
fn river_disconnects_drain_shuts_off_and_duplicate_wells_keep_order() {
    let mut a = aquifer();
    a.boundaries = vec![
        Boundary::Drain {
            cell: 0,
            bed_m: 2.,
            conductance_m2_day: 0.5,
        },
        Boundary::River {
            cell: 0,
            bed_m: 2.,
            stage_m: 2.5,
            conductance_m2_day: 0.1,
            concentration: 2.,
        },
        Boundary::Well {
            cell: 0,
            rate_m3_day: -0.2,
            concentration: 0.,
        },
        Boundary::Well {
            cell: 0,
            rate_m3_day: 0.05,
            concentration: 1.,
        },
    ];
    let solved = a
        .solve(CELL, 86400., &[2.1], &[0.], None, &mut Cpu)
        .unwrap();
    assert!((solved.head_m[0] - 1.7).abs() < 1e-10);
    assert_eq!(solved.active_set_iterations, 2);
    for (x, y) in solved.boundary_m3.iter().zip([0., 0.05, -0.2, 0.05]) {
        assert!((x - y).abs() < 1e-12);
    }
}

#[test]
fn contact_activates_at_and_above_available_storage() {
    let mut a = aquifer();
    a.top_m = vec![2.];
    for (volume, expected_head) in [
        (0.000, 1.900),
        (0.010, 1.940),
        (0.024, 1.996),
        (0.025, 2.000),
        (0.026, 2.001),
        (0.100, 2.075),
    ] {
        let solved = a
            .solve(CELL, 3600., &[1.9], &[0.], Some(contact(&volume)), &mut Cpu)
            .unwrap_or_else(|error| panic!("supply {volume}: {error}"));
        assert!(
            (solved.head_m[0] - expected_head).abs() < 1e-10,
            "supply {volume}"
        );
        let infiltrated = volume.min(0.025);
        assert!(
            (solved.to_surface_m3[0] + infiltrated).abs() < 1e-10,
            "incorrect volume split for supply {volume}"
        );
        check_single_cell(&a, 1.9, 0., volume, &solved);
    }
}

#[test]
fn recharge_is_included_in_capacity_recovery() {
    let mut a = aquifer();
    a.top_m = vec![2.];
    let solved = a
        .solve(
            CELL,
            3600.,
            &[1.9],
            &[0.002],
            Some(contact(&0.024)),
            &mut Cpu,
        )
        .unwrap();
    assert!((solved.head_m[0] - 2.001).abs() < 1e-10);
    check_single_cell(&a, 1.9, 0.002, 0.024, &solved);
}

#[test]
fn adjacent_float_supplies_have_continuous_analytical_results() {
    let mut a = aquifer();
    a.top_m = vec![2.];
    for supply in [
        f64::from_bits(0.025f64.to_bits() - 1),
        0.025,
        f64::from_bits(0.025f64.to_bits() + 1),
    ] {
        let expected = if supply <= 0.025 {
            1.9 + supply / 0.25
        } else {
            2. + supply - 0.025
        };
        let solved = a
            .solve(CELL, 3600., &[1.9], &[0.], Some(contact(&supply)), &mut Cpu)
            .unwrap();
        assert!(
            (solved.head_m[0] - expected).abs() < 1e-12,
            "supply {supply:e}"
        );
        check_single_cell(&a, 1.9, 0., supply, &solved);
    }
}

#[test]
fn capacity_recovery_scales_with_area_and_specific_yield() {
    let a = Aquifer {
        bottom_m: vec![0.],
        top_m: vec![2.],
        conductivity_m_day: vec![1.],
        specific_yield: 0.5,
        boundaries: vec![],
    };
    let grid = Grid {
        rows: 1,
        cols: 1,
        dx_m: 2.,
    };
    let solved = a
        .solve(grid, 3600., &[1.9], &[0.], Some(contact(&0.2)), &mut Cpu)
        .unwrap();
    let initial_groundwater: f64 = 0.5 * 4. * 1.9;
    let final_groundwater: f64 = 0.5 * 4. * 2.;
    assert!((initial_groundwater - 3.8).abs() < 1e-14);
    assert!((final_groundwater - initial_groundwater - 0.2).abs() < 1e-14);
    assert!((solved.head_m[0] - 2.).abs() < 1e-10);
    assert!((solved.groundwater_storage_m3[0] - final_groundwater).abs() < 1e-10);
    assert!((solved.to_surface_m3[0] + 0.2).abs() < 1e-12);
    assert_eq!(solved.surface_storage_m3[0], 0.);
    assert!(solved.max_cell_conservation_error_m3 < 1e-9);
}

fn two_cell_reference(conductivity: f64) -> [f64; 2] {
    // Independent scalar bisection of cell 1's combined groundwater and
    // surface inventory. Global conservation gives h2 = 4.6 - h1.
    let defect = |h1: f64| {
        let h2 = 4.6 - h1;
        let lateral = 2. * conductivity * h1 * h2 / (h1 + h2) * (h2 - h1);
        1.25 * h1 - 2. - 0.625 - lateral
    };
    let mut low = 2.;
    let mut high = 2.3;
    assert!(defect(low) < 0. && defect(high) > 0.);
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if defect(middle) < 0. {
            low = middle;
        } else {
            high = middle;
        }
    }
    let h1 = 0.5 * (low + high);
    [h1, 4.6 - h1]
}

#[test]
fn two_cell_contact_matches_independent_solution_over_conductivity_sweep() {
    for conductivity in [
        1e-12, 1e-8, 1e-5, 1e-3, 0.01, 0.1, 0.5, 1., 2., 4., 10., 100., 1e3, 1e4,
    ] {
        let a = Aquifer {
            bottom_m: vec![0.; 2],
            top_m: vec![5.; 2],
            conductivity_m_day: vec![conductivity; 2],
            specific_yield: 0.25,
            boundaries: vec![],
        };
        let mask = [true; 2];
        let bed = [2.; 2];
        let predictor = [0.1, 0.5];
        let contact = Contact {
            mask: &mask,
            bed_m: &bed,
            predictor_m3: &predictor,
        };
        let solved = a
            .solve(
                Grid {
                    rows: 1,
                    cols: 2,
                    dx_m: 1.,
                },
                86400.,
                &[2.1, 2.5],
                &[0.; 2],
                Some(contact),
                &mut Cpu,
            )
            .unwrap_or_else(|error| panic!("K={conductivity:e}: {error}"));
        let expected = two_cell_reference(conductivity);
        for i in 0..2 {
            assert!(
                (solved.head_m[i] - expected[i]).abs() < 1e-9,
                "K={conductivity:e}, cell {i}: got {}, expected {}; residual {:e}",
                solved.head_m[i],
                expected[i],
                solved.conservation_error_m3[i]
            );
            let initial = 0.25 * [2.1, 2.5][i] + predictor[i];
            let final_inventory = solved.groundwater_storage_m3[i] + solved.surface_storage_m3[i];
            let lateral = if i == 0 {
                2. * conductivity * expected[0] * expected[1] / 4.6 * (expected[1] - expected[0])
            } else {
                -2. * conductivity * expected[0] * expected[1] / 4.6 * (expected[1] - expected[0])
            };
            assert!((final_inventory - initial - lateral).abs() < 1e-9);
        }
        assert!((solved.head_m.iter().sum::<f64>() - 4.6).abs() < 1e-12);
        assert!(solved.max_cell_conservation_error_m3 < 1e-9);
    }
}

#[test]
fn stationary_contact_cell_does_not_block_another_cells_transition() {
    let a = Aquifer {
        bottom_m: vec![0.; 2],
        top_m: vec![5.; 2],
        conductivity_m_day: vec![1e-12; 2],
        specific_yield: 0.25,
        boundaries: vec![],
    };
    let mask = [true; 2];
    let bed = [2.; 2];
    let predictor = [0.1; 2];
    let solved = a
        .solve(
            Grid {
                rows: 1,
                cols: 2,
                dx_m: 1.,
            },
            86400.,
            &[1., 2.1],
            &[0., -0.15],
            Some(Contact {
                mask: &mask,
                bed_m: &bed,
                predictor_m3: &predictor,
            }),
            &mut Cpu,
        )
        .unwrap();
    assert!((solved.head_m[0] - 1.4).abs() < 1e-9);
    assert!((solved.head_m[1] - 1.9).abs() < 1e-9);
    assert!(solved.active_set_iterations >= 2);
}

#[test]
fn contact_recovery_does_not_hide_sparse_backend_failures() {
    use dw_core::sparse::{Controls, Report, System};
    struct Failure;
    impl SparseBackend for Failure {
        fn solve_sparse(&mut self, _: System<'_>, _: Controls) -> dw_core::Result<Report> {
            Err("injected device allocation failure".into())
        }
    }
    let a = aquifer();
    let error = a
        .solve(
            CELL,
            86400.,
            &[1.9],
            &[0.],
            Some(contact(&0.026)),
            &mut Failure,
        )
        .unwrap_err();
    assert_eq!(error, "injected device allocation failure");

    struct ZeroCorrection;
    impl SparseBackend for ZeroCorrection {
        fn solve_sparse(&mut self, _: System<'_>, _: Controls) -> dw_core::Result<Report> {
            Ok(Report {
                x: vec![0.],
                initial_residual: 1.,
                residual: 1.,
                iterations: 1,
            })
        }
    }
    let error = a
        .solve(
            CELL,
            86400.,
            &[1.9],
            &[0.],
            Some(contact(&0.026)),
            &mut ZeroCorrection,
        )
        .unwrap_err();
    assert_eq!(error, "zero Newton step before physical acceptance");
}

#[test]
fn ambiguous_backend_messages_propagate_without_retry() {
    use dw_core::sparse::{Controls, Report, System};
    struct Failure {
        message: &'static str,
        calls: usize,
    }
    impl SparseBackend for Failure {
        fn solve_sparse(&mut self, _: System<'_>, _: Controls) -> dw_core::Result<Report> {
            self.calls += 1;
            Err(self.message.into())
        }
    }
    let mut a = aquifer();
    a.top_m = vec![2.];
    for message in [
        "missing or singular CSR diagonal",
        "Newton line search stalled",
        "Newton iteration limit reached before physical acceptance",
    ] {
        let mut backend = Failure { message, calls: 0 };
        let error = a
            .solve(
                CELL,
                3600.,
                &[1.9],
                &[0.],
                Some(contact(&0.026)),
                &mut backend,
            )
            .unwrap_err();
        assert_eq!(error, message);
        assert_eq!(backend.calls, 1, "unexpected retry after {message}");
    }
}

#[test]
fn repeated_contact_steps_close_the_cumulative_inventory() {
    let mut a = aquifer();
    a.top_m = vec![2.];
    let mut head = 1.9;
    let mut surface = 0.;
    let mut expected_total = 0.25 * head;
    for step in 0..8 {
        let rain = if step % 2 == 0 { 0.026 } else { 0. };
        let recharge = if step % 2 == 1 { -0.011 } else { 0. };
        let predictor = surface + rain;
        let previous = [head];
        let solved = a
            .solve(
                CELL,
                3600.,
                &previous,
                &[recharge],
                Some(contact(&predictor)),
                &mut Cpu,
            )
            .unwrap_or_else(|error| {
                panic!("step {step}, head {head}, surface {surface}: {error}")
            });
        expected_total += rain + recharge;
        let actual_total = solved.groundwater_storage_m3[0] + solved.surface_storage_m3[0];
        assert!((actual_total - expected_total).abs() < 1e-11, "step {step}");
        head = solved.head_m[0];
        surface = solved.surface_storage_m3[0];
    }
}

#[test]
fn sparse_convergence_failure_is_not_reclassified_as_contact_recovery() {
    use dw_core::sparse::{Controls, Report, System};
    struct Failure;
    impl SparseBackend for Failure {
        fn solve_sparse(&mut self, _: System<'_>, _: Controls) -> dw_core::Result<Report> {
            Err("GMRES did not converge in 60 iterations, true residual 1e0 exceeds 1e-12".into())
        }
    }
    let previous = [1.9];
    let error = aquifer()
        .solve(
            CELL,
            86400.,
            &previous,
            &[0.],
            Some(contact(&0.026)),
            &mut Failure,
        )
        .unwrap_err();
    assert!(error.starts_with("GMRES did not converge"));
    assert_eq!(previous, [1.9]);
}
