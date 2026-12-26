// SPDX-License-Identifier: AGPL-3.0-only
use gpu_execution::{
    tuning::{devices, Options},
    Device, Result, Target,
};
use serde::{de::DeserializeOwned, Serialize};
use std::{
    env,
    process::ExitCode,
    time::{Duration, Instant},
};

const USAGE: &str = "gpu-execution devices
gpu-execution run REPO --entry SCRIPT [--device vulkan:0] [--gpu-only] [--preflight] [-- ARGS...]
gpu-execution profile --device vulkan:0
gpu-execution tune --device vulkan:0 [--reset | --exhaustive] [filters]
gpu-execution benchmark --device vulkan:0 [--exhaustive] [filters]

Use vulkan-software explicitly for software tests.
Filters: --seconds N --family NAME --precision f32|f64|mixed|integer
         --size tiny|small|medium|large|huge
Families: elementwise stencil2d stencil3d irregular sparse gather_scatter
          checked atomic reduction sum_tail pair_tail graph readback matvec nonlinear iterative";
fn option<T: DeserializeOwned>(arg: Option<String>) -> Result<T> {
    let Some(value) = arg else {
        return Err("missing option value".into());
    };
    serde_json::from_value(serde_json::Value::String(value))
        .map_err(|_| "invalid workload filter".into())
}
fn print_json<T: Serialize>(data: T) -> Result<()> {
    println!(
        "{}",
        serde_json::to_string_pretty(&data).map_err(|_| "could not serialize report")?
    );
    Ok(())
}
#[derive(Serialize)]
struct Run<T: Serialize> {
    initialization_s: f64,
    elapsed_s: f64,
    hardware: gpu_execution::tuning::Hardware,
    result: T,
}
fn run() -> Result<()> {
    let mut args = env::args().skip(1);
    let Some(command) = args.next() else {
        return Err(USAGE.into());
    };
    match command.as_str() {
        "--help" | "-h" | "help" => {
            println!("{USAGE}");
            return Ok(());
        }
        "devices" if args.next().is_none() => return print_json(devices()),
        "profile" | "tune" | "benchmark" => {}
        _ => return Err(USAGE.into()),
    }
    let mut options = Options::default();
    let mut reset = false;
    let mut device = None;
    let mut seconds = None;
    while let Some(name) = args.next() {
        match name.as_str() {
            "--device" if device.is_none() => {
                let raw = args.next().ok_or("missing device")?;
                let parsed = raw
                    .parse::<Target>()
                    .map_err(|_| "invalid device selector")?;
                if !matches!(
                    parsed,
                    Target::VulkanIndex(_) | Target::VulkanSoftware | Target::Vulkan | Target::Arc
                ) {
                    return Err("select a Vulkan adapter".into());
                }
                device = Some(parsed);
            }
            "--reset" if command == "tune" => reset = true,
            "--exhaustive" if command != "profile" => options.exhaustive = true,
            "--seconds" if command != "profile" => {
                seconds = Some(
                    args.next()
                        .ok_or("missing budget")?
                        .parse::<u64>()
                        .map_err(|_| "expected integer seconds")?,
                );
            }
            "--precision" if command != "profile" => options.precision = Some(option(args.next())?),
            "--family" if command != "profile" => options.family = Some(option(args.next())?),
            "--size" if command != "profile" => options.size = Some(option(args.next())?),
            _ => return Err(USAGE.into()),
        }
    }
    let budget = seconds.unwrap_or(if options.exhaustive { 240 } else { 60 });
    if !(1..=86400).contains(&budget) {
        return Err("expected 1 to 86400 seconds".into());
    }
    if reset
        && (options.exhaustive
            || options.family.is_some()
            || options.precision.is_some()
            || options.size.is_some()
            || seconds.is_some())
    {
        return Err("reset clears only the selected device profile and takes no filters".into());
    }
    options.budget = Duration::from_secs(budget);
    let start = Instant::now();
    let d = Device::open(device.ok_or("specify --device vulkan:N or --device vulkan-software")?)?;
    let hardware = d.tuning_profile()?.profile.hardware;
    let initialization_s = start.elapsed().as_secs_f64();
    if reset {
        d.reset_tuning()?;
    }
    if reset || command == "profile" {
        return print_json(d.tuning_profile()?);
    }
    if command == "tune" {
        let result = d.tune(&options)?;
        print_json(Run {
            initialization_s,
            elapsed_s: start.elapsed().as_secs_f64(),
            hardware,
            result,
        })
    } else {
        let result = d.benchmark(&options)?;
        print_json(Run {
            initialization_s,
            elapsed_s: start.elapsed().as_secs_f64(),
            hardware,
            result,
        })
    }
}
fn main() -> ExitCode {
    if env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("run")) {
        let python = env::var_os("GPU_EXECUTION_PYTHON").unwrap_or_else(|| "python3".into());
        let mut command = std::process::Command::new(python);
        command.args(["-I", "-m", "gpu_execution_run"]).args(env::args_os().skip(2));
        if env::var_os("GPU_EXECUTION_IMPORTER").is_none() {
            if let Ok(exe) = env::current_exe() {
                let importer = exe.with_file_name(format!("warp-import{}", std::env::consts::EXE_SUFFIX));
                if importer.is_file() {
                    command.env("GPU_EXECUTION_IMPORTER", importer);
                }
            }
        }
        return match command.status() {
            Ok(status) => ExitCode::from(status.code().unwrap_or(1) as u8),
            Err(e) => {
                eprintln!("Cannot start the installed Python runner: {e}");
                ExitCode::FAILURE
            }
        };
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
