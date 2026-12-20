// SPDX-License-Identifier: AGPL-3.0-only
use super::{device::Session, Result};
use dw_coupling::{
    aquifer::Aquifer,
    catchment::Catchment,
    exchange::{Packet, State},
    transport::Interval,
    Grid,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs::File,
    io::{BufReader, BufWriter, Write},
};

pub const USAGE:&str="dw catchment [--input MODEL.json] [--steps N] [--device DEVICE] [--compare-cpu] [--output CHECKPOINT.json] [--report REPORT.json]\ndw catchment --write-input MODEL.json\ndw couple|transport --input INTERVAL.json [--device DEVICE] [--output RESULT.json]";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    grid: Grid,
    aquifer: Aquifer,
    state: State,
    packet: Packet,
}

fn read<T: serde::de::DeserializeOwned>(path: &str) -> Result<T> {
    Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?)
}

fn save(path: &str, val: &impl Serialize) -> Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    serde_json::to_writer_pretty(&mut file, val)?;
    file.write_all(b"\n")?;
    file.flush()?;
    Ok(())
}

fn simulate(model: &mut Catchment, device: &mut Session, steps: usize) -> Result<Value> {
    let mut expected = None;
    let mut max_water = 0_f64;
    let mut max_tracer = 0_f64;
    let mut max_cell = 0_f64;
    let (mut soil, mut newton, mut tracer) = (0, 0, 0);
    for step in 0..steps {
        let report = model
            .step(device.coupled())
            .map_err(|e| format!("step {} failed: {e}", step + 1))?;
        let b = report.budget;
        let inventory = expected.get_or_insert(b.start_water_m3);
        *inventory += b.input_water_m3 - b.output_water_m3;
        max_water = max_water.max((b.end_water_m3 - *inventory).abs());
        max_cell = max_cell.max(b.max_cell_water_error_m3);
        max_tracer = max_tracer.max(b.relative_mass_error.abs());
        soil += report.soil_iterations;
        newton += report.newton_iterations;
        tracer += b.iterations;
    }
    Ok(
        json!({"steps":steps,"accepted_time_s":model.state.time_s,"precision":"fp64","gpu":device.report(),
        "max_water_error_m3":max_water,"max_cell_water_error_m3":max_cell,"max_relative_solute_error":max_tracer,
        "soil_iterations":soil,"newton_iterations":newton,"tracer_iterations":tracer}),
    )
}

fn differences(c: &Catchment, other: &Catchment) -> Result<Value> {
    if c.state.time_s != other.state.time_s {
        return Err("CPU and selected device clocks differ".into());
    }
    let [x, y] = c.discharge()?;
    let [ox, oy] = other.discharge()?;
    let (a, b) = (&c.state, &other.state);
    let mut errors = json!({});
    for (name, v, w) in [
        ("surface_depth_m", &a.surface_depth_m, &b.surface_depth_m),
        ("surface_qx_m2_s", &x, &ox),
        ("surface_qy_m2_s", &y, &oy),
        (
            "soil_pressure_head_m",
            &c.soil_pressure_head_m,
            &other.soil_pressure_head_m,
        ),
        (
            "groundwater_head_m",
            &a.groundwater_head_m,
            &b.groundwater_head_m,
        ),
        (
            "flood_concentration",
            &a.flood_concentration,
            &b.flood_concentration,
        ),
        (
            "richards_concentration",
            &a.richards_concentration,
            &b.richards_concentration,
        ),
        (
            "groundwater_concentration",
            &a.groundwater_concentration,
            &b.groundwater_concentration,
        ),
    ] {
        if v.len() != w.len() {
            return Err(format!("shape mismatch for {name}").into());
        }
        let err = v
            .iter()
            .zip(w)
            .map(|(u, v)| (u - v).abs())
            .fold(0., f64::max);
        if !err.is_finite() {
            return Err(format!("nonfinite difference for {name}").into());
        }
        errors[name] = json!(err);
    }
    Ok(errors)
}

pub fn run(command: &str, mut args: impl Iterator<Item = String>) -> Result<()> {
    let mut device = "cpu".to_owned();
    let (mut input, mut output, mut report, mut write_input) = (None, None, None, None);
    let mut compare = false;
    let mut steps = 3;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--input" => input = Some(args.next().ok_or(USAGE)?),
            "--output" => output = Some(args.next().ok_or(USAGE)?),
            "--device" => device = args.next().ok_or(USAGE)?,
            "--steps" if command == "catchment" => {
                steps = args.next().ok_or(USAGE)?.parse::<usize>()?
            }
            "--compare-cpu" if command == "catchment" => compare = true,
            "--report" if command == "catchment" => report = Some(args.next().ok_or(USAGE)?),
            "--write-input" if command == "catchment" => {
                write_input = Some(args.next().ok_or(USAGE)?)
            }
            _ => return Err(USAGE.into()),
        }
    }
    if let Some(path) = write_input {
        if input.is_some() || output.is_some() || report.is_some() || compare {
            return Err(USAGE.into());
        }
        return save(&path, &Catchment::demo());
    }
    if steps == 0 || (output.is_some() && output == report) {
        return Err(USAGE.into());
    }
    let mut session = Session::open(&device)?;
    let mut data = match command {
        "couple" => {
            let req: Request = read(&input.ok_or(USAGE)?)?;
            serde_json::to_value(req.packet.solve(
                req.grid,
                &req.aquifer,
                &req.state,
                session.coupled(),
            )?)?
        }
        "transport" => {
            let req: Interval = read(&input.ok_or(USAGE)?)?;
            serde_json::to_value(req.solve(session.coupled())?)?
        }
        _ => {
            let mut c = match input {
                Some(path) => read(&path)?,
                None => Catchment::demo(),
            };
            let reference = compare.then(|| c.clone());
            let mut r = simulate(&mut c, &mut session, steps)?;
            if let Some(mut other) = reference {
                r["cpu"] = simulate(&mut other, &mut Session::open("cpu")?, steps)?;
                let errors = differences(&c, &other)?;
                let ok = errors
                    .as_object()
                    .unwrap()
                    .values()
                    .all(|e| e.as_f64().is_some_and(|v| v <= 1e-8));
                r["max_abs_difference_from_cpu"] = errors;
                r["absolute_tolerance"] = json!(1e-8);
                r["agrees_with_cpu"] = json!(ok);
            }
            if r["agrees_with_cpu"] != false {
                if let Some(path) = output.take() {
                    save(&path, &c)?;
                }
            }
            r
        }
    };
    data["device"] = json!(device);
    data["gpu"] = session.report();
    if let Some(path) = report {
        save(&path, &data)?;
    }
    if data["agrees_with_cpu"] == false {
        return Err("catchment differs from CPU by more than 1e-8".into());
    }
    if let Some(path) = output {
        save(&path, &data)?;
    } else {
        println!("{data}");
    }
    Ok(())
}
