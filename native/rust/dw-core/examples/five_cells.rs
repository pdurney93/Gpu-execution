// SPDX-License-Identifier: AGPL-3.0-only
//! Run with cargo run --release --locked -p dw-core --example five_cells
use dw_core::{
    setup::{Layers, Period, StressTable},
    Controls, Model, Result,
};

fn main() -> Result<()> {
    let layers = Layers {
        shape: [1, 1, 5],
        dx: vec![1.; 5],
        dy: vec![1.],
        interfaces: [vec![1.; 5], vec![0.; 5]].concat(),
        active: vec![true; 5],
        fixed: vec![true, false, false, false, true],
        pass_through: None,
        barriers: vec![],
    };
    let k = [1.; 5];
    let mut model = Model::from_layers(layers, [&k, &k, &k], 1)?;
    let period = Period {
        fixed: vec![1., 0., 0., 0., 0.],
        ..Period::default()
    };
    let prepared = model.prepare_period(period, &StressTable::default())?;
    let report = model.solve(prepared.step, Controls::default())?;
    let (cost, gradient) = model.log_k_gradient(&[(2, 0., 1.), (2, 0., 2.)])?;
    println!("Heads {:?}", model.state()?.head);
    println!(
        "Krylov iterations {}  Loss {cost}  Gradient {gradient:?}",
        report.iterations
    );
    assert!((cost - 0.625).abs() < 1e-12 && (gradient[0] - 5. / 32.).abs() < 1e-12);
    Ok(())
}
