// SPDX-License-Identifier: AGPL-3.0-only
use dw_core::{
    land::Terrain,
    projection::Projection,
    setup::{Channels, Columns, Layers, Package, Period, StressTable},
    terrain::Raster,
    Controls, Model,
};

fn model() -> Model {
    let grid = Layers {
        shape: [2, 1, 4],
        dx: vec![1., 2., 3., 4.],
        dy: vec![2.],
        interfaces: [vec![10.; 4], vec![5.; 4], vec![0.; 4]].concat(),
        active: vec![true, false, true, false, true, true, true, false],
        fixed: vec![true, false, false, false, true, false, false, false],
        pass_through: None,
        barriers: vec![([1, 0, 1], [1, 0, 2], -0.5)],
    };
    Model::from_layers(grid, [&[1.; 8]; 3], 1).unwrap()
}

#[test]
fn period_receivers_duplicate_wells_and_transpose() {
    let mut m = model();
    let p = Period {
        fixed: vec![8.],
        previous: vec![8.],
        dt: 1.,
        ss: vec![0.01],
        depth: vec![0., 0.125, -0.125, 0.],
        wells: vec![1, 0, 1, 1, 0, 1],
        rates: vec![2., -2.5],
        ..Period::default()
    };
    let step = m.prepare_period(p, &StressTable::default()).unwrap();
    assert_eq!(step.recharge[5], 0.5);
    assert_eq!(step.step.source[5], 0.);
    assert_eq!(step.gross[5], 5.);
    assert_eq!(step.step.source[2], -0.75);
    let q = [1., 2., 3., 4., 5., 6., 7., 8.];
    let (r, w) = m.forcing_transpose(&q, &[5, 5]).unwrap();
    assert_eq!(r, [2., 24., 18., 0.]);
    assert_eq!(w, [6., 6.]);
    m.solve(step.step, Controls::default()).unwrap();
    let e = m.exchanges().unwrap();
    assert!(e.residual.iter().all(|x| x.abs() < 1e-10));
    assert!(
        (e.chd.iter().sum::<f64>() + e.source.iter().sum::<f64>()
            - m.state().unwrap().storage.iter().sum::<f64>())
        .abs()
            < 1e-10
    );
    assert!(m.well_cells(&[0, 0, 4]).is_err());
    assert!(m.well_cells(&[-1, 0, 0]).is_err());
    assert!(m.check_field("recharge", &[0., 0., 0., 1.]).is_err());
    assert!(m
        .prepare_period(
            Period {
                dt: 1.,
                ..Period::default()
            },
            &StressTable::default()
        )
        .is_err());
}

#[test]
fn malformed_fields_offsets_and_prior_are_rejected() {
    let mut m = model();
    assert!(m
        .boundary(Package::Ghb, vec![vec![0.; 8]], false, None)
        .is_err());
    assert!(m
        .boundary(
            Package::Riv,
            vec![vec![1.], vec![7.], vec![8.]],
            true,
            Some(&[false, false, true, false, false, false, false, false])
        )
        .is_err());
    let evt = Columns {
        cells: Some(vec![2]),
        fields: vec![vec![1., 9., 1., 1.], vec![]],
        offsets: vec![0, -1],
    };
    assert!(m.stress_table([None, None, None, Some(evt)]).is_err());
    m.update_k(vec![2.; 24]).unwrap();
    let prior = m.update_log_k(&[0.25], &[0.5]).unwrap();
    let (cost, g) = prior.combine(0., vec![0.; 8]).unwrap();
    assert_eq!(cost, 0.0625);
    assert_eq!(g, [0.0625; 8]);
    m.update_log_k(&[0.], &[0.]).unwrap();
    assert_eq!(m.conductivity_fields()[0], [1.; 8]);
    for (z, w) in [(f64::NAN, 1.), (0., -1.), (1., 1e300), (-1000., 0.)] {
        assert!(m.update_log_k(&[z], &[w]).is_err());
    }
}

#[test]
fn unsorted_split_network_and_cycle() {
    let m = model();
    let graph = || Channels {
        fixed_stage: None,
        geometry: [12., 1.5, 8., 1., 0.1, 0.02, 0.04].repeat(3),
        mapped: vec![0, 1, 2],
        coordinates: [vec![0, 1, 1], vec![0, 0, 0], vec![0, 1, 2]],
        offsets: vec![0, 1, 2, 2],
        parents: vec![2, 2],
        fractions: vec![0.5, 0.5],
        upstream_fraction: Some(vec![0.75, 0.25, 1.]),
        sections: vec![],
        section_offsets: vec![0; 4],
        forcing: [vec![0., 0., 1.], vec![0.; 3], vec![0.; 3]],
        previous: None,
        conversion: 1.,
        dt: 0.,
        weight: 1.,
        depth_tolerance: 1e-10,
    };
    let (s, order) = m.channels(vec![graph(), graph()]).unwrap();
    assert_eq!(order, [2, 0, 1, 5, 3, 4]);
    assert_eq!(s.reaches[1].cell, None);
    assert_eq!(s.reaches[2].cell, Some(5));
    assert_eq!(s.reaches[1].parents, [(0, 0.75)]);
    assert_eq!(s.reaches[5].parents, [(3, 0.25)]);
    let mut stages = graph();
    stages.fixed_stage = Some(vec![8.2, 8.3, 8.4]);
    let (s, _) = m.channels(vec![stages]).unwrap();
    assert_eq!(s.reaches[0].fixed_stage, Some(8.4));
    assert_eq!(s.reaches[2].fixed_stage, Some(8.3));
    for invalid in [vec![8.], vec![f64::NAN; 3]] {
        let mut p = graph();
        p.fixed_stage = Some(invalid);
        assert!(m.channels(vec![p]).is_err());
    }
    let mut cycle = graph();
    cycle.offsets[3] = 3;
    cycle.parents.push(0);
    cycle.fractions.push(1.);
    assert!(m.channels(vec![cycle]).is_err());
}

#[test]
fn coverage_and_invalid_rasters() {
    let a = [0., 1., 2.];
    let b = [0.5, 1., 2.];
    assert!(Projection::new([&a, &a, &b, &a], vec![true; 4], vec![true; 4]).is_err());
    let bad = Raster {
        shape: [usize::MAX, 2, 1],
        elevation: vec![],
        active: vec![],
        manning: vec![],
        boundaries: [vec![], vec![]],
    };
    assert!(Terrain::from_dem(bad, 1., 60., 0.4).is_err());
}
