// SPDX-License-Identifier: AGPL-3.0-only
use dw_core::routing::Network;
use dw_core::*;

fn system(status: Vec<i32>, threads: usize) -> (Model, Step) {
    let n = status.len();
    let grid = Grid {
        shape: [1, 1, n],
        dx: vec![1.; n],
        dy: vec![1.],
        interfaces: [vec![1.; n], vec![0.; n]].concat(),
        status,
        barriers: vec![],
    };
    let model = Model::new(grid, vec![1.; 3 * n], threads).unwrap();
    let step = Step {
        initial: vec![0.; n],
        fixed: vec![0.; n],
        source: vec![0.; n],
        ghb: vec![0.; n],
        ghb_head: vec![0.; n],
        convertible: vec![0; n],
        previous: vec![0.; n],
        ss: vec![0.; n],
        sy: vec![0.; n],
        dt: 0.,
        stresses: vec![],
        streams: Network::default(),
    };
    (model, step)
}

#[test]
fn fixed_endpoints_and_duplicate_observations() {
    let (mut m, mut s) = system(vec![2, 1, 1, 1, 2], 1);
    s.fixed[0] = 1.;
    m.solve(s.clone(), Controls::default()).unwrap();
    for (j, h) in m.state().unwrap().head.iter().enumerate() {
        assert!((h - (1. - j as f64 / 4.)).abs() < 1e-12);
    }
    let (cost, g) = m.log_k_gradient(&[(2, 0., 1.), (2, 0., 2.)]).unwrap();
    assert!((cost - 0.625).abs() < 1e-12);
    assert!((g[0] - 5. / 32.).abs() < 1e-12);
    let rev = m.revision();
    s.source[0] = f64::NAN;
    assert!(m.solve(s, Controls::default()).is_err());
    assert_eq!(m.revision(), rev);
    assert_eq!(
        m.log_k_gradient(&[(2, 0., 1.), (2, 0., 2.)]).unwrap(),
        (cost, g)
    );
    m.update_k(vec![2.; 15]).unwrap();
    assert!(m.state().is_err());
}
#[test]
fn signed_storage_and_old_head() {
    let (mut m, mut s) = system(vec![1], 1);
    s.ss[0] = 2.;
    s.previous[0] = 12.;
    s.dt = 0.25;
    s.source[0] = -2.4;
    m.solve(s, Controls::default()).unwrap();
    let a = m.state().unwrap();
    assert!((a.head[0] - 11.7).abs() < 1e-13);
    assert!((a.storage[0] + 2.4).abs() < 1e-13);
    let d = Fields::from([("head".into(), vec![1.])]);
    let g = m
        .action(&d, &["source".into(), "previous".into(), "ss".into()], true)
        .unwrap()
        .values;
    assert!((g["previous"][0] - 1.).abs() < 1e-13);
    assert!((g["ss"][0] - 0.15).abs() < 1e-13);
    assert!((g["source"][0] - 0.125).abs() < 1e-13);
}
#[test]
fn reject_floating_component_even_if_balanced() {
    let (mut m, s) = system(vec![2, 1, 0, 1, 1], 1);
    assert!(m
        .solve(s, Controls::default())
        .unwrap_err()
        .contains("ungrounded"));
}
#[test]
fn hierarchy_recovers_affine_profile() {
    let mut cells = vec![1; 513];
    cells[0] = 2;
    cells[512] = 2;
    let (mut m, mut s) = system(cells, 2);
    s.fixed[512] = 8.;
    let opts = Controls {
        relative: 1e-10,
        absolute: 1e-15,
        ..Default::default()
    };
    m.solve(s.clone(), opts).unwrap();
    let a = m.state().unwrap().head.clone();
    for (j, h) in a.iter().enumerate() {
        assert!((h - j as f64 / 64.).abs() < 1e-8);
    }
    m.solve(
        s,
        Controls {
            force_gmres: true,
            ..opts
        },
    )
    .unwrap();
    for (x, y) in a.iter().zip(&m.state().unwrap().head) {
        assert!((x - y).abs() < 1e-8);
    }
}

#[test]
fn checkpoint_is_bound_to_the_operator_even_at_equilibrium() {
    // A constant head passes the residual test for either conductivity.
    // Its sensitivity to pumping is different, so a residual check alone
    // cannot authenticate the checkpoint.
    let (mut model, step) = system(vec![2, 1, 2], 1);
    model.solve(step.clone(), Controls::default()).unwrap();
    let receipt = model.checkpoint().unwrap();
    let mut replay = model.workspace().unwrap();
    replay.restore(&receipt).unwrap();
    model.update_k(vec![2.; 9]).unwrap();
    model.solve(step, Controls::default()).unwrap();
    assert!(
        model.restore(&receipt).is_err(),
        "stale conductivity accepted"
    );
    let (mut other, _) = system(vec![2, 1, 2], 1);
    assert!(other.restore(&receipt).is_err());
    let tangent = Fields::from([("source".into(), vec![0., 1., 0.])]);
    let solve =
        |m: &mut Model| m.action(&tangent, &["head".into()], false).unwrap().values["head"][1];
    assert_eq!(solve(&mut model), 0.25);
    assert_eq!(solve(&mut replay), 0.5);
    replay.restore(&receipt).unwrap();
}

#[test]
fn cached_hierarchy_tracks_storage_boundary_k_and_rollback() {
    let size = 257;
    let mut status = vec![1; size];
    status[0] = 2;
    let (mut model, mut step) = system(status, 2);
    step.dt = 1.;
    step.source[125] = 0.2;
    step.ss.fill(0.15);
    step.fixed[0] = 1.5;
    let solve = |m: &mut Model, s: &Step| {
        m.solve(s.clone(), Controls::default()).unwrap();
        (
            m.state().unwrap().head.clone(),
            m.log_k_gradient(&[(125, 1., 1.)]).unwrap(),
        )
    };
    let first = solve(&mut model, &step);
    let receipt = model.checkpoint().unwrap();
    step.dt = 0.25;
    step.ghb[123] = 2.;
    step.ghb_head[123] = 0.45;
    let next = solve(&mut model, &step);
    assert_ne!(first, next);
    assert_eq!(next, solve(&mut model.workspace().unwrap(), &step));
    model.restore(&receipt).unwrap();
    assert_eq!(model.log_k_gradient(&[(125, 1., 1.)]).unwrap(), first.1);
    // Fail after changing the diagonal, then use the old accepted adjoint.
    let limit = Controls {
        max_linear: 1,
        ..Controls::default()
    };
    assert!(model.solve(step.clone(), limit).is_err());
    assert_eq!(model.state().unwrap().head, first.0);
    assert_eq!(model.log_k_gradient(&[(125, 1., 1.)]).unwrap(), first.1);
    // Positive finite input, but the two half resistances overflow.
    assert!(model.update_k(vec![f64::from_bits(1); size * 3]).is_err());
    assert_eq!(model.log_k_gradient(&[(125, 1., 1.)]).unwrap(), first.1);
    model.update_k(vec![2.; size * 3]).unwrap();
    let after = solve(&mut model, &step);
    assert_ne!(after, next);
    assert_eq!(after, solve(&mut model.workspace().unwrap(), &step));
}

#[test]
fn storage_cannot_mask_a_later_floating_component() {
    let (mut m, mut s) = system(vec![1, 1, 0, 1, 1], 1);
    s.ss.fill(1.);
    s.dt = 1.;
    m.solve(s.clone(), Controls::default()).unwrap();
    s.ss[3..].fill(0.);
    assert!(m
        .solve(s, Controls::default())
        .unwrap_err()
        .contains("ungrounded"));
}

#[test]
fn parallel_jacobian_and_transpose_match_serial_scatter() {
    // Exercise both sides of the gather threshold with the same model.
    let (nx, ny) = (133, 131);
    let plane = nx * ny;
    let n = 4 * plane;
    let mut status = vec![1; n];
    for (i, s) in status.iter_mut().enumerate() {
        if i % nx == 0 || i % nx == nx - 1 {
            *s = 2;
        } else if i % 101 == 0 {
            *s = if i / plane == 1 { -1 } else { 0 };
        }
    }
    let grid = Grid {
        shape: [4, ny, nx],
        dx: vec![2.; nx],
        dy: vec![3.; ny],
        interfaces: (0..5 * plane).map(|p| 4. - (p / plane) as f64).collect(),
        barriers: vec![(1, 2, 0.1), (2, 3, -0.2)],
        status,
    };
    let run = |threads| {
        let mut model = Model::new(grid.clone(), vec![0.2; 3 * n], threads).unwrap();
        assert!(model.rows() >= 65536);
        let mut head = vec![3.5; n];
        head[0] = 3.8;
        let mut source = vec![0.; n];
        source[4] = -0.01;
        let step = Step {
            initial: head.clone(),
            previous: head.clone(),
            fixed: head,
            source,
            ghb: vec![0.; n],
            ghb_head: vec![0.; n],
            convertible: (0..n).map(|i| i32::from(i < plane)).collect(),
            ss: vec![1.; n],
            sy: vec![0.1; n],
            dt: 1.,
            stresses: vec![],
            streams: Network::default(),
        };
        let report = model.solve(step, Controls::default()).unwrap();
        assert!(!report.pcg);
        let gradient = model.log_k_gradient(&[(4, 3., 1.), (2, 3.5, 1.)]).unwrap();
        let state = model.state().unwrap();
        (
            report.iterations,
            state.head.clone(),
            state.flux.clone(),
            gradient,
        )
    };
    let serial = run(1);
    let threaded = run(3);
    assert_eq!(serial.0, threaded.0);
    assert!(serial.1 == threaded.1);
    assert!(serial.2 == threaded.2);
    assert!(serial.3 == threaded.3);
}

#[test]
fn sparse_backend_solves_forward_and_adjoint_and_rejects_bad_answers() {
    let (mut model, mut step) = system(vec![2, 1, 1, 1, 2], 2);
    model.set_sparse_backend(sparse::Cpu).unwrap();
    step.fixed[0] = 1.;
    model.solve(step.clone(), Controls::default()).unwrap();
    let (cost, gradient) = model.log_k_gradient(&[(2, 0., 1.), (2, 0., 2.)]).unwrap();
    assert!((cost - 0.625).abs() < 1e-12);
    assert!((gradient[0] - 5. / 32.).abs() < 1e-12);
    let mut replay = model.workspace().unwrap();
    replay.restore(&model.checkpoint().unwrap()).unwrap();
    assert!(replay.set_sparse_backend(sparse::Cpu).is_err());
    assert_eq!(replay.state().unwrap().head, model.state().unwrap().head);

    struct BadDevice;
    impl sparse::SparseBackend for BadDevice {
        fn solve_sparse(
            &mut self,
            a: sparse::System<'_>,
            _: sparse::Controls,
        ) -> Result<sparse::Report> {
            Ok(sparse::Report {
                x: vec![0.; a.rhs.len()],
                iterations: 0,
                initial_residual: 0.,
                residual: 0.,
            })
        }
    }
    let (mut other, _) = system(vec![2, 1, 1, 1, 2], 1);
    other.set_sparse_backend(BadDevice).unwrap();
    let error = other.solve(step, Controls::default()).unwrap_err();
    assert!(error.contains("true scaled residual"));
    assert!(other.state().is_err());
}
