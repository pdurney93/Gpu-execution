// SPDX-License-Identifier: AGPL-3.0-only
use hydrology_reference::sparse::{Cpu, SparseBackend};
use hydrology_reference::transport::{Inflow, Interval, Outflow};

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
    use hydrology_reference::sparse::{Controls, Report, System};
    struct Broken;
    impl SparseBackend for Broken {
        fn solve_sparse(
            &mut self,
            _: System<'_>,
            _: Controls,
        ) -> hydrology_reference::Result<Report> {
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
