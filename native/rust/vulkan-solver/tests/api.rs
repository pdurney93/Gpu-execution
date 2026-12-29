// SPDX-License-Identifier: AGPL-3.0-only
use gpu_execution_fvm::{Exchange, Grid, Period};

fn bar() -> Grid<'static> {
    Grid {
        shape: [4, 1, 1],
        state: &[2, 1, 1, 0],
        initial: &[0.; 4],
        faces: [&[1., 1., 0., 0.], &[0.; 4], &[0.; 4]],
        mobility: None,
    }
}
fn pci() -> String {
    std::env::var("DW_VK_PCI").unwrap_or_default()
}

#[test]
fn validate_before_submission() {
    let mut grid = bar();
    let mut step = Period {
        prescribed: &[1.],
        ..Default::default()
    };
    let mut steps = std::slice::from_ref(&step);
    grid.faces[0] = &[1., 1., 1., 0.];
    assert!(grid.encode(steps).is_err());
    grid.faces[0] = &[1., 0., 0., 0.];
    assert!(grid
        .plan(steps, 4, false, "")
        .err()
        .unwrap()
        .to_string()
        .contains("diagonal"));
    grid = bar();
    step.exchanges = &[
        Exchange::Threshold {
            row: 1,
            c: 1.,
            level: 0.,
        },
        Exchange::Threshold {
            row: 0,
            c: 1.,
            level: 0.,
        },
    ];
    steps = std::slice::from_ref(&step);
    assert!(grid.encode(steps).is_err());
    step.exchanges = &[];
    step.storage = &[1., 0.];
    assert!(grid
        .plan(&[step], 4, false, "")
        .err()
        .unwrap()
        .to_string()
        .contains("scheduled"));
}

#[test]
#[ignore = "Vulkan FP64"]
fn transient_heat_bar_replays_from_original_field() {
    // Linear conduction through two free sites with an insulated right edge.
    // First equilibrium T=[2,3], then T=[1,2] with storage, a left bath at
    // zero, distributed transfer and two independent right-side losses.
    let steps = [
        Period {
            prescribed: &[1.],
            source: &[0., 1.],
            ..Default::default()
        },
        Period {
            prescribed: &[0.],
            transient: true,
            storage: &[1., 2.],
            transfer: &[1., 0.],
            ambient: &[0., 0.],
            source: &[0., 2.],
            exchanges: &[
                Exchange::Threshold {
                    row: 1,
                    c: 2.,
                    level: 1.,
                },
                Exchange::Limited {
                    row: 1,
                    c: 1.,
                    ambient: 1.,
                    floor: 0.,
                },
            ],
            ..Default::default()
        },
    ];
    let mut plan = bar().plan(&steps, 4, false, &pci()).unwrap();
    assert_eq!(plan.rows(), 2);
    assert_eq!(plan.steps(), 2);
    assert!(plan.field(0).is_err());
    let memory = plan.allocated_bytes();
    for _ in 0..2 {
        let reports = plan.run().unwrap();
        assert_eq!(reports.len(), 2);
        for (i, expected) in [[2., 3.], [1., 2.]].iter().enumerate() {
            for (v, w) in plan.field(i).unwrap().iter().zip(expected) {
                assert!((v - w).abs() < 1e-10, "{v} != {w}");
            }
        }
        assert!(plan.field(2).is_err());
        assert_eq!(plan.allocated_bytes(), memory);
    }
}

#[cfg(feature = "hydrology")]
#[test]
#[ignore = "Vulkan FP64"]
fn switching_donor() {
    let grid = Grid {
        shape: [2, 1, 1],
        state: &[1, 2],
        initial: &[1., 0.2],
        faces: [&[1., 0.], &[0.; 2], &[0.; 2]],
        mobility: Some(gpu_execution_fvm::Mobility {
            bottom: &[0., 0.],
            signed_thickness: &[10., 10.],
        }),
    };
    let sat = 0.5 - 0.1 / (1. - 1e-6);
    let upstream = 0.5 + 0.3 / (1. - 1e-6);
    let rate = 0.2 * (-sat + (sat - 0.5) * (5. - 5. * (sat + 0.5))) + 0.75 * (sat - 0.5);
    let source = [rate - 4. * upstream];
    let steps = [
        Period {
            prescribed: &[0.2],
            source: &[2.4],
            ..Default::default()
        },
        Period {
            transient: true,
            prescribed: &[8.],
            storage: &[0.2],
            yield_rates: &[0.75],
            source: &source,
            ..Default::default()
        },
    ];
    let mut plan = grid.plan(&steps, 4, false, &pci()).unwrap();
    plan.run().unwrap();
    for (step, expected) in [5., 4.].into_iter().enumerate() {
        assert!((plan.field(step).unwrap()[0] - expected).abs() < 1e-9);
    }
}

#[test]
#[ignore = "Vulkan FP64"]
fn analytical_transient_objective_and_gradient() {
    use gpu_execution_fvm::{Calibration, Observation};
    let grid = Grid {
        shape: [2, 1, 1],
        state: &[1, 2],
        initial: &[10.; 2],
        faces: [&[2., 0.], &[0.; 2], &[0.; 2]],
        mobility: None,
    };
    let periods = [
        Period {
            prescribed: &[10.],
            source: &[4.],
            ..Default::default()
        },
        Period {
            transient: true,
            prescribed: &[8.],
            storage: &[2.],
            ..Default::default()
        },
    ];
    let experiment = Calibration {
        half_resistance: [&[0.25]; 3],
        log_direction: &[1.],
        observations: &[
            Observation {
                source_direction: &[0.5],
                target: &[11.],
                inverse_sigma: &[2.],
            },
            Observation {
                source_direction: &[],
                target: &[8.],
                inverse_sigma: &[1.],
            },
        ],
    };
    let mut plan = grid
        .calibration(&periods, &experiment, 4, false, &pci())
        .unwrap();
    assert!(plan.log_gradient().is_err());
    for _ in 0..2 {
        let reports = plan.run().unwrap();
        assert_eq!(reports[0].loss, Some(2.));
        assert_eq!(reports[1].loss, Some(2.));
        assert_eq!(
            plan.endpoint_derivatives(0).unwrap(),
            (vec![-0.75], vec![2.5])
        );
        assert_eq!(
            plan.endpoint_derivatives(1).unwrap(),
            (vec![-0.875], vec![0.5])
        );
        assert!(plan.endpoint_derivatives(2).is_err());
        assert_eq!(plan.log_gradient().unwrap(), vec![-6.]);
        let observed = [
            Observation {
                source_direction: &[2.],
                target: &[10.],
                inverse_sigma: &[1.],
            },
            Observation {
                source_direction: &[],
                target: &[10.],
                inverse_sigma: &[1.],
            },
        ];
        let losses = plan.differentiate(&[], &observed).unwrap();
        assert_eq!(losses, vec![2., 0.]);
        assert_eq!(plan.log_gradient().unwrap(), vec![-2.]);
        assert_eq!(plan.endpoint_derivatives(1).unwrap(), (vec![0.5], vec![0.]));
        assert!(plan.differentiate(&[f64::NAN], &observed).is_err());
        assert_eq!(plan.field(1).unwrap(), vec![10.]);
        assert_eq!(
            plan.differentiate(experiment.log_direction, experiment.observations)
                .unwrap(),
            vec![2., 2.]
        );
        assert_eq!(plan.log_gradient().unwrap(), vec![-6.]);
    }
}

#[test]
#[ignore = "Vulkan FP64"]
fn rebind_rebuilds_factors_and_rejects_layout_changes() {
    let mut grid = bar();
    let mut p = Period {
        prescribed: &[1.],
        source: &[0., 1.],
        ..Default::default()
    };
    let mut plan = grid
        .plan(std::slice::from_ref(&p), 4, false, &pci())
        .unwrap();
    let bytes = plan.allocated_bytes();
    plan.run().unwrap();
    let before = plan.field(0).unwrap();
    assert!((before[1] - 3.).abs() < 1e-11);
    let two = [
        Period {
            prescribed: &[0.],
            ..Default::default()
        },
        Period {
            prescribed: &[1.],
            ..Default::default()
        },
    ];
    assert!(plan.rebind(&grid.encode(&two).unwrap()).is_err());
    assert!(plan.rebind(&[0; 23]).is_err());
    assert_eq!(plan.field(0).unwrap(), before);
    grid.faces[0] = &[2., 4., 0., 0.];
    p.source = &[0., 4.];
    p.prescribed = &[5.];
    let payload = grid.encode(&[p]).unwrap();
    plan.rebind(&payload).unwrap();
    assert!(plan.field(0).is_err());
    plan.run().unwrap();
    let after = plan.field(0).unwrap();
    assert!((after[0] - 7.).abs() < 1e-11 && (after[1] - 8.).abs() < 1e-11);
    assert_eq!(plan.allocated_bytes(), bytes);
}

#[cfg(feature = "hydrology")]
#[test]
#[ignore = "Vulkan FP64"]
fn typed_chain_and_steady_plane() {
    use gpu_execution_fvm::{Analysis, DrainControls, Mobility, Reach};
    let grid = Grid {
        shape: [2, 1, 2],
        state: &[1; 4],
        initial: &[2.1; 4],
        faces: [&[1., 0., 1., 0.], &[0.; 4], &[1., 1., 0., 0.]],
        mobility: Some(Mobility {
            bottom: &[0., 0., -10., -10.],
            signed_thickness: &[10., 10., -10., -10.],
        }),
    };
    let root = Reach {
        row: 0,
        root: true,
        top: 1.,
        thickness: 1.,
        bed_conductance: 1.,
        manning_factor: 1.,
        inflow: 1.,
        lateral: 0.,
        tolerance: 1e-7,
        max_iterations: 100,
    };
    let reaches = [
        root,
        Reach {
            row: 1,
            root: false,
            inflow: 0.,
            ..root
        },
    ];
    let timeline = [
        Period {
            transfer: &[0., 0., 1., 1.],
            ambient: &[2.; 4],
            ..Default::default()
        },
        Period {
            transient: true,
            transfer: &[0., 0., 1., 1.],
            ambient: &[2.; 4],
            storage: &[0., 0., 1., 1.],
            ..Default::default()
        },
    ];
    let mut plan = grid
        .plan_with(
            &timeline,
            Analysis::Routed(&[&reaches, &reaches]),
            8,
            true,
            &pci(),
        )
        .unwrap();
    assert!(plan.channel_state(0).is_err());
    plan.run().unwrap();
    for step in 0..2 {
        let records = plan.channel_state(step).unwrap();
        assert_eq!(records.len(), 2);
        for record in records {
            for (value, expected) in record.into_iter().zip([1., 1., 0., 1., 10. / 13.]) {
                assert!((value - expected).abs() < 1e-4);
            }
        }
    }
    assert!(plan.channel_state(2).is_err());
    let plane = Grid {
        shape: [2, 1, 1],
        state: &[1, 1],
        initial: &[10.; 2],
        faces: [&[1., 0.], &[0.; 2], &[0.; 2]],
        mobility: Some(Mobility {
            bottom: &[0.; 2],
            signed_thickness: &[10.; 2],
        }),
    };
    let load = Period {
        source: &[0.75, 0.],
        transfer: &[0., 1.],
        ambient: &[10.; 2],
        exchanges: &[Exchange::Threshold {
            row: 0,
            c: 1.,
            level: 10.,
        }],
        ..Default::default()
    };
    let controls = DrainControls {
        initial_shift: 0.08,
        median_principal: 1.,
        max_displacement: 50.,
    };
    let mut steady = plane
        .plan_with(&[load], Analysis::Drain(controls), 4, false, &pci())
        .unwrap();
    steady.run().unwrap();
    let field = steady.field(0).unwrap();
    assert!((field[0] - 10.5).abs() < 1e-10 && (field[1] - 10.25).abs() < 1e-10);
}

#[test]
fn a_later_steady_step_cannot_borrow_transient_grounding() {
    let grid = Grid {
        shape: [3, 1, 1],
        state: &[1, 1, 1],
        initial: &[9.; 3],
        faces: [&[1., 0., 0.], &[0.; 3], &[0.; 3]],
        mobility: None,
    };
    let steps = [
        Period {
            transient: true,
            storage: &[1.; 3],
            ..Default::default()
        },
        Period {
            transfer: &[1., 0., 0.],
            ..Default::default()
        },
    ];
    let error = grid.plan(&steps, 4, false, "").err().unwrap();
    assert!(error.to_string().contains("ungrounded free component"));
}

#[test]
#[ignore = "requires FP64 Vulkan"]
fn transfer_and_storage_anchor_disconnected_components() -> gpu_execution_fvm::Result<()> {
    let grid = Grid {
        shape: [3, 1, 1],
        state: &[1, 1, 1],
        initial: &[9.; 3],
        faces: [&[1., 0., 0.], &[0.; 3], &[0.; 3]],
        mobility: None,
    };
    let steps = [
        Period {
            transfer: &[1., 0., 1.],
            ambient: &[8., 0., 7.],
            ..Default::default()
        },
        Period {
            transient: true,
            storage: &[1.; 3],
            source: &[0., 0., 1.],
            ..Default::default()
        },
    ];
    let mut plan = grid.plan(&steps, 4, false, &pci())?;
    plan.run()?;
    for (i, expected) in [[8., 8., 7.], [8., 8., 8.]].iter().enumerate() {
        for (a, b) in plan.field(i)?.iter().zip(expected) {
            assert!((a - b).abs() < 1e-9);
        }
    }
    Ok(())
}
