// SPDX-License-Identifier: AGPL-3.0-only
use dw_core::sparse::Cpu;
use dw_coupling::{
    aquifer::Aquifer,
    exchange::{Faces, Packet, SoilPacket, State, SurfacePacket},
    Grid,
};

#[test]
fn refined_columns_return_water_in_both_directions_without_area_rescaling() {
    let grid = Grid {
        rows: 1,
        cols: 1,
        dx_m: 2.,
    };
    let aquifer = Aquifer {
        bottom_m: vec![0.],
        top_m: vec![4.],
        conductivity_m_day: vec![1.],
        specific_yield: 0.25,
        boundaries: vec![],
    };
    let state = State {
        time_s: 0.,
        surface_depth_m: vec![0.1],
        groundwater_head_m: vec![1.],
        flood_concentration: vec![2.],
        richards_concentration: vec![1.; 4],
        groundwater_concentration: vec![0.],
    };
    // Each fine column covers 1 m². The first two columns exchange equal
    // water with groundwater but different amounts of solute.
    let mut packet = Packet {
        start_s: 0.,
        end_s: 86400.,
        surface: SurfacePacket {
            bed_m: vec![2.],
            contact: vec![false],
            predictor_depth_m: vec![0.075],
            rain_m3: vec![0.],
            rain_concentration: 0.,
            x: Faces::single(vec![0.; 2]),
            y: Faces::single(vec![0.; 2]),
        },
        soil: SoilPacket {
            refinement: 2,
            dz_m: vec![1.],
            theta_start: vec![0.4; 4],
            theta_end: vec![0.35, 0.45, 0.45, 0.45],
            x: Faces::single(vec![0.; 6]),
            y: Faces::single(vec![0.; 6]),
            z: Faces::single(vec![0., 0., 0.05, 0.05, 0.05, -0.05, 0., 0.]),
        },
    };
    let step = packet.solve(grid, &aquifer, &state, &mut Cpu).unwrap();
    assert_eq!(step.leakage_m3, [0.]);
    assert_eq!(step.state.groundwater_head_m, [1.]);
    assert!((step.state.groundwater_concentration[0] - 0.05 / 1.05).abs() < 1e-12);
    assert!(step.budget.relative_mass_error.abs() < 1e-12);
    assert!(packet.solve(grid, &aquifer, &step.state, &mut Cpu).is_err());
    packet.surface.predictor_depth_m[0] = 0.1;
    assert!(packet.solve(grid, &aquifer, &state, &mut Cpu).is_err());
    packet.surface.predictor_depth_m[0] = 0.075;
    packet.soil.x.net_m3[0] = 0.25;
    assert!(packet.solve(grid, &aquifer, &state, &mut Cpu).is_err());
}
