// SPDX-License-Identifier: AGPL-3.0-only
use dw_core::sparse::{Cpu, SparseBackend};
use dw_coupling::{
    aquifer::{Aquifer, Boundary, Contact},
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

#[test]
fn finite_supply_and_both_contact_switches() {
    // 1 m² cell, bed at 2 m. Storage uptake is 0.25 * change in head.
    for (h, volume, leakage, expected) in [
        (1., 0.1, 0., 1.4),
        (1., 0.5, 0., 2.2),
        (2.5, 0., 0., 2.1),
        (2.1, 0.1, -0.15, 1.9),
    ] {
        let surface = Contact {
            mask: &[true],
            bed_m: &[2.],
            predictor_m3: &[volume],
        };
        let solved = aquifer()
            .solve(CELL, 86400., &[h], &[leakage], Some(surface), &mut Cpu)
            .unwrap();
        assert!((solved.head_m[0] - expected).abs() < 1e-10);
        assert!(solved.to_surface_m3[0] >= -volume);
        assert!((solved.to_surface_m3[0] + 0.25 * (expected - h) - leakage).abs() < 1e-10);
        if (h >= 2.) != (expected >= 2.) {
            let preactivated = h < 2. && volume >= 0.25 * (2. - h);
            assert_eq!(solved.active_set_iterations, if preactivated { 1 } else { 2 });
        }
    }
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
        (0.024, 1.996),
        (0.025, 2.),
        (0.026, 2.001),
        (0.100, 2.075),
    ] {
        let surface = Contact {
            mask: &[true],
            bed_m: &[2.],
            predictor_m3: &[volume],
        };
        let solved = a
            .solve(CELL, 3600., &[1.9], &[0.], Some(surface), &mut Cpu)
            .unwrap();
        assert!((solved.head_m[0] - expected_head).abs() < 1e-10, "supply {volume}");
        let infiltrated = volume.min(0.025);
        assert!(
            (solved.to_surface_m3[0] + infiltrated).abs() < 1e-10,
            "incorrect volume split for supply {volume}"
        );
    }
}
