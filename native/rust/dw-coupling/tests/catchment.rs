// SPDX-License-Identifier: AGPL-3.0-only
use dw_core::sparse::Cpu;
use dw_coupling::{catchment::Catchment, Grid};
use std::collections::HashMap;

#[test]
fn eight_fields_match_the_original_coupled_reference() {
    let mut c = Catchment::demo();
    let mut initial = None;
    for _ in 0..100 {
        let b = c.step(&mut Cpu).unwrap().budget;
        assert!((b.end_water_m3 - *initial.get_or_insert(b.start_water_m3)).abs() < 1e-10);
        assert!(b.relative_mass_error.abs() < 1e-9);
    }
    assert!((c.state.time_s - 5.).abs() < 1e-12);
    // Prior interchange used physical upward z for the concentration only.
    let legacy_soil: Vec<_> = c
        .state
        .richards_concentration
        .as_chunks::<63>()
        .0
        .iter()
        .rev()
        .flatten()
        .copied()
        .collect();
    let [x, y] = c.discharge().unwrap();
    let reference: HashMap<String, Vec<f64>> =
        serde_json::from_str(include_str!("catchment_100.json")).unwrap();
    for (name, field) in [
        ("surface_depth_m", &c.state.surface_depth_m),
        ("surface_qx_m2_s", &x),
        ("surface_qy_m2_s", &y),
        ("soil_pressure_head_m", &c.soil_pressure_head_m),
        ("groundwater_head_m", &c.state.groundwater_head_m),
        ("flood_concentration", &c.state.flood_concentration),
        ("richards_concentration", &legacy_soil),
        (
            "groundwater_concentration",
            &c.state.groundwater_concentration,
        ),
    ] {
        let expected = &reference[name];
        assert_eq!(field.len(), expected.len());
        let error = field
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        println!("{name} {error:e}");
        assert!(error < 1e-8);
    }
}

#[test]
fn failed_step_leaves_all_domains_unchanged() {
    let mut c = Catchment::demo();
    c.state.richards_concentration[3] = -1.;
    let before = serde_json::to_string(&c).unwrap();
    assert!(c.step(&mut Cpu).is_err());
    assert_eq!(serde_json::to_string(&c).unwrap(), before);
    c.state.richards_concentration[3] = 1.;
    c.step(&mut Cpu).unwrap();
}

#[test]
fn cap_infiltration_to_rain_plus_ponded_water() {
    let mut c = Catchment::demo();
    c.state.surface_depth_m.fill(0.);
    c.rain_m_s.fill(1e-7);
    c.rain_concentration = 0.5;
    let b = c.step(&mut Cpu).unwrap().budget;
    assert!(c.state.surface_depth_m.iter().all(|&d| d == 0.));
    assert!((b.input_water_m3 - 63. * 1e-7 * 0.05).abs() < 1e-15);
    assert!((b.input_mass - 0.5 * b.input_water_m3).abs() < 1e-15);
}

#[test]
fn sloping_hydrostatic_column_preserves_pressure() {
    let mut c = Catchment::demo();
    c.grid = Grid {
        rows: 1,
        cols: 2,
        dx_m: 1.,
    };
    c.dt_s = 3600.;
    c.bed_m = vec![2.5, 2.6];
    c.manning_n = vec![0.035; 2];
    c.rain_m_s = vec![0.; 2];
    c.infiltration_m_s = vec![0.; 2];
    c.contact = vec![false; 2];
    c.soil.dz_m = vec![0.5];
    c.aquifer.bottom_m = vec![0.; 2];
    c.aquifer.top_m = vec![2.; 2];
    c.aquifer.conductivity_m_day = vec![1.; 2];
    c.state.surface_depth_m = vec![0.; 2];
    c.state.groundwater_head_m = vec![1.6; 2];
    c.state.flood_concentration = vec![2.; 2];
    c.state.richards_concentration = vec![1.; 2];
    c.state.groundwater_concentration = vec![0.; 2];
    c.surface_discharge_m2_s = vec![0.; 4];
    c.soil_pressure_head_m = vec![-0.65, -0.75];

    let report = c.step(&mut Cpu).unwrap();
    assert_eq!(report.soil_iterations, 0);
    assert!(c
        .soil_pressure_head_m
        .iter()
        .zip([-0.65, -0.75])
        .all(|(actual, expected)| (actual - expected).abs() < 1e-12));
    assert!(c.state.groundwater_head_m.iter().all(|h| *h == 1.6));
    assert!(report.budget.max_cell_water_error_m3 < 1e-10);
}
