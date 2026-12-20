// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
use dw_core::kcycle::{
    backend::{CycleBackend, Stencil, System},
    unconfined::{Conditions, Controls, GeneralHead, Model, Storage},
    CycleKind,
};
use dw_gpu::Gpu;

fn gpu() -> Gpu {
    let target = std::env::var("DW_TEST_DEVICE")
        .unwrap_or_else(|_| "vulkan".into())
        .parse()
        .unwrap();
    let gpu = Gpu::new(target).unwrap();
    eprintln!("testing {target:?} on {}", gpu.adapter());
    gpu
}

// Use the public operator interface without assembling a groundwater model.
// A screened Poisson equation with an analytic manufactured solution.
// The bottom grid is deliberately larger than one workgroup.
#[test]
#[ignore = "requires an FP64 compute device"]
fn one_level_poisson_and_restart() {
    let mut gpu = gpu();
    let (h, w) = (17, 19);
    let n = h * w;
    let mut out = vec![0.; n];
    let east: Vec<_> = (0..n)
        .map(|i| if i % w + 1 == w { 0. } else { 1. })
        .collect();
    let south: Vec<_> = (0..n).map(|i| if i + w >= n { 0. } else { 1. }).collect();
    let free = vec![true; n];
    let diagonal = vec![6.; n];
    let a = Stencil {
        width: w,
        east: &east,
        south: &south,
        diagonal: &diagonal,
        free: &free,
    };
    assert!(gpu.advance(1, &mut out).is_err());
    for factor in [1., -0.75, 0.] {
        let exact: Vec<_> = (0..n)
            .map(|i| factor * ((i * 3 % 7) as f64 + 1.0000000001))
            .collect();
        let rhs: Vec<_> = (0..n)
            .map(|i| {
                let mut b = 6. * exact[i];
                if i % w > 0 {
                    b -= exact[i - 1];
                }
                if i % w + 1 < w {
                    b -= exact[i + 1];
                }
                if i >= w {
                    b -= exact[i - w];
                }
                if i + w < n {
                    b -= exact[i + w];
                }
                b
            })
            .collect();
        gpu.begin(System {
            levels: vec![a],
            initial: &vec![0.; n],
            rhs: &rhs,
            before: &[0.7],
            after: &[0.7],
            coarse_iterations: 30,
            kind: CycleKind::V,
            fcg: true,
        })
        .unwrap();
        for _ in 0..2 {
            gpu.advance(1, &mut out).unwrap();
        }
        for (i, (&got, &want)) in out.iter().zip(&exact).enumerate() {
            assert!((got - want).abs() < 1e-11, "{i}: {got} vs {want}");
        }
    }
    assert_eq!(gpu.systems(), 3);
    assert_eq!(gpu.batches(), 6);
}

fn strip(h: usize, w: usize) -> Model {
    let n = h * w;
    Model {
        shape: [h, w],
        dx: 2.,
        active: vec![1; n],
        fixed: (0..n)
            .map(|i| i32::from(i % w == 0 || i % w == w - 1))
            .collect(),
        values: vec![5.; n],
        conductivity: vec![2.; n],
        bottom: vec![0.; n],
        top: vec![5.; n],
        recharge: vec![0.001; n],
        initial_head: vec![5.; n],
    }
}

#[test]
#[ignore = "requires an FP64 compute device"]
fn multilevel_odd_even_mask_and_channel() {
    let mut gpu = gpu();
    // Include a disconnected strip and repeated edges, then replace
    // the hierarchy with a different shape and high contrast in K.
    let (h, w) = (29, 46);
    let mut m = strip(h, w);
    m.active[14 * w..15 * w].fill(0);
    m.fixed[14 * w..15 * w].fill(0);
    for kind in [CycleKind::V, CycleKind::K] {
        for fcg in [true, false] {
            let c = Controls {
                kind,
                fcg,
                min_coarse_cells: 32,
                nu_post: 3,
                hclose: 1e-8,
                ..Controls::input_defaults()
            };
            let reference = m.solve(&c).unwrap();
            let solution = m
                .solve_on(&c, Conditions::default(), Some(&mut gpu))
                .unwrap();
            for (i, (&got, &want)) in solution.head.iter().zip(&reference.head).enumerate() {
                assert!(
                    (got - want).abs() < 1e-8,
                    "{kind:?} {fcg} {i}: {got} vs {want}"
                );
                if m.active[i] == 0 {
                    assert_eq!(got, 0.);
                }
                if m.fixed[i] == 1 {
                    assert_eq!(got, 5.);
                }
            }
            assert!(solution.balance.max_cell_ratio <= 1.);
        }
    }
    let (h, w) = (33, 65);
    let mut m = strip(h, w);
    m.recharge.fill(0.);
    m.conductivity[16 * w..17 * w].fill(2000.);
    for row in 0..h {
        m.values[row * w] = 8.;
    }
    for kind in [CycleKind::V, CycleKind::K] {
        let c = Controls {
            kind,
            hclose: 1e-7,
            ..Controls::default()
        };
        let sol = m
            .solve_on(&c, Conditions::default(), Some(&mut gpu))
            .unwrap();
        for (i, &got) in sol.head.iter().enumerate() {
            let want = 8. - 3. * (i % w) as f64 / (w - 1) as f64;
            assert!(
                (got - want).abs() < 1e-6,
                "channel {kind:?} {i}: {got} vs {want}"
            );
        }
    }
    assert!(gpu.batches() > gpu.systems());
}

#[test]
#[ignore = "requires an FP64 compute device"]
fn transient_refresh_storage_and_general_heads() {
    let mut gpu = gpu();
    let mut m = strip(17, 19);
    m.initial_head.fill(2.);
    m.fixed.fill(0);
    let n = m.active.len();
    let b = GeneralHead {
        stage: vec![2.5; n],
        factor: vec![0.2; n],
    };
    for confined in [false, true] {
        let mut c = if confined {
            Controls::confined()
        } else {
            Controls::default()
        };
        c.hclose = 1e-9;
        for (dt, rate) in [(1., 0.35), (2., -0.02)] {
            m.recharge.fill(rate);
            let terms = Conditions {
                storage: Some(Storage {
                    dt,
                    sy: if confined { 0. } else { 0.2 },
                    ss: 0.01,
                }),
                ghb: Some(&b),
            };
            let reference = m.solve_with(&c, terms).unwrap();
            let sol = m.solve_on(&c, terms, Some(&mut gpu)).unwrap();
            for (got, want) in sol.head.iter().zip(reference.head) {
                assert!((got - want).abs() < 1e-8);
            }
            assert!((sol.balance.ghb_rate - reference.balance.ghb_rate).abs() < 1e-6);
            assert!(sol.balance.budget_ratio <= 1.);
            m.initial_head = sol.head;
        }
    }
    assert!(gpu.systems() > 4);
}

#[test]
#[ignore = "requires an FP64 compute device"]
fn sparse_nonsymmetric_restarts_and_transfer_balance() {
    use dw_core::sparse::{Controls as Gmres, SparseBackend, System as Csr};
    let mut gpu = gpu();
    // Periodic upwind transport, including two entries on every diagonal.
    // The final workgroup is partially filled. Row and column sums are one.
    let n = 513;
    let mut offsets = vec![0];
    let mut columns = Vec::new();
    let mut values = Vec::new();
    for i in 0..n {
        columns.extend([i, (i + n - 1) % n, i]);
        values.extend([1., -0.35, 0.35]);
        offsets.push(columns.len() as i32);
    }
    let rhs = (0..n).map(|i| f64::from(i % 17) / 16.).collect::<Vec<_>>();
    let initial = vec![0.1; n as usize];
    let a = Csr {
        offsets: &offsets,
        columns: &columns,
        values: &values,
        rhs: &rhs,
        initial: &initial,
    };
    let c = Gmres {
        restart: 4,
        relative_tolerance: 1e-12,
        ..Default::default()
    };
    let reference = a.solve(c).unwrap();
    assert!(gpu
        .solve_sparse(
            a,
            Gmres {
                maximum_iterations: 1,
                ..c
            }
        )
        .is_err());
    let r = gpu.solve_sparse(a, c).unwrap();
    assert!(r.iterations > c.restart);
    assert!(r.residual <= c.relative_tolerance * r.initial_residual);
    assert!((r.x.iter().sum::<f64>() - rhs.iter().sum::<f64>()).abs() < 1e-9);
    for (v, exact) in r.x.iter().zip(reference.x) {
        assert!((v - exact).abs() < 1e-10);
    }
    let exact = Csr { initial: &r.x, ..a };
    let retry = gpu
        .solve_sparse(
            exact,
            Gmres {
                absolute_tolerance: 1e-9,
                ..c
            },
        )
        .unwrap();
    assert_eq!(retry.iterations, 0);
    assert_eq!(gpu.batches(), 1);
}

#[test]
#[ignore = "requires an FP64 compute device"]
fn local_inertia_rough_bed_and_volume_closure() {
    use dw_core::surface::LocalInertia;
    let mut gpu = gpu();
    let width = 19;
    let n = 17 * width;
    let mut depth: Vec<_> = (0..n).map(|i| 0.2 + (i % 7) as f64 * 0.03).collect();
    let bed: Vec<_> = (0..n)
        .map(|i| 0.03 * (i % width) as f64 + 0.04 * (i / width) as f64)
        .collect();
    let mut resistance: Vec<_> = (0..n)
        .map(|i| (0.03 + 0.001 * (i % 13) as f64).powi(2))
        .collect();
    depth[27] = 0.;
    resistance[27] = -1.;
    let original = depth.iter().sum::<f64>();
    let mut flux = vec![0.; 2 * n];
    flux[0] = 100.;
    for floodwarp_exponent in [false, true] {
        for _ in 0..8 {
            let s = LocalInertia {
                width,
                dx: 0.8,
                dy: 1.2,
                dt: 0.03,
                depth: &depth,
                bed: &bed,
                resistance: &resistance,
                previous: &flux,
                floodwarp_exponent,
            };
            let reference = s.advance(None).unwrap();
            let actual = s.advance(Some(&mut gpu)).unwrap();
            for (a, b) in actual
                .depth
                .iter()
                .chain(&actual.discharge)
                .zip(reference.depth.iter().chain(&reference.discharge))
            {
                assert!((a - b).abs() < 1e-12, "{a} != {b}");
            }
            assert!((actual.depth.iter().sum::<f64>() - original).abs() < 1e-11);
            depth = actual.depth;
            flux = actual.discharge;
        }
    }
    assert_eq!(gpu.batches(), 16);
}
