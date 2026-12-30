// SPDX-License-Identifier: AGPL-3.0-only
mod session;
use gpu_execution_fvm::{Plan, Result};
use std::{env, io::Write};
fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    if !(3..=6).contains(&args.len()) {
        return Err(
            "finite-volume INPUT OUTPUT [RESTART [WARM_REPEATS [auto|shuffle|shared|lanes|tree]]]"
                .into(),
        );
    }
    let restart = args.get(3).map(String::as_str).unwrap_or("24").parse()?;
    let repeats = args
        .get(4)
        .map(String::as_str)
        .unwrap_or("2")
        .parse::<usize>()?;
    let mode = args.get(5).map(String::as_str).unwrap_or("auto");
    let lines = env::var("DW_VK_LINES").as_deref() == Ok("1");
    let pci = env::var("DW_VK_PCI").unwrap_or_default();
    if matches!(
        args[1].as_str(),
        "--surface-leaf"
            | "--surface-leaf-actions"
            | "--surface-leaf-pressure"
            | "--surface-leaf-pressure-actions"
            | "--surface-leaf-cycle"
    ) {
        return session::leaf(&pci, &args[1]);
    }
    if matches!(
        args[1].as_str(),
        "--surface"
            | "--surface-linear"
            | "--surface-linear-gravity"
            | "--surface-linear-local"
            | "--surface-local"
            | "--surface-local-tiles"
            | "--surface-gravity-tiles"
            | "--surface-gravity"
            | "--surface-options"
            | "--surface-tiles"
            | "--surface-forcing"
            | "--surface-restart"
            | "--surface-grid"
            | "--surface-grid-restart"
    ) {
        return session::surface(&pci, &args[1]);
    }
    if matches!(
        args[1].as_str(),
        "--transport" | "--transport-transient" | "--heat" | "--heat-tvd" | "--heat-strongest"
    ) {
        return session::transport(
            &pci,
            &args[1],
            if args.len() > 3 { restart } else { 0 },
            repeats,
        );
    }
    if args[1] == "--session" {
        if args.len() > 4 {
            return Err("finite-volume --session INPUT [RESTART]".into());
        }
        return session::start(&args[2], restart, lines, &pci);
    }
    let mut plan = Plan::load(&args[1], restart, lines, mode, &pci)?;
    let mut log = std::io::stdout().lock();
    log.write_all(plan.settings())?;
    for _ in 0..=repeats {
        plan.run_logged(&mut log)?;
    }
    let mut output = std::io::BufWriter::new(std::fs::File::create(&args[2])?);
    plan.write_results(&mut output)?;
    output.flush()?;
    Ok(())
}
