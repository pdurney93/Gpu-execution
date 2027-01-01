// SPDX-License-Identifier: AGPL-3.0-only
//! One local client per plan. No sockets and no device handles across the
//! process boundary. Commands run only at fenced solve boundaries.
mod columns;
use gpu_execution_fvm::{Plan, Result};
use std::io::{self, BufRead, Read, Write};

fn frame(output: &mut impl Write, status: &str, bytes: &[u8]) -> Result<()> {
    writeln!(output, "{status} {}", bytes.len())?;
    output.write_all(bytes)?;
    output.flush()?;
    Ok(())
}

fn request(plan: &mut Plan, line: &str) -> Result<Vec<u8>> {
    let (name, arg) = line.split_once(' ').unwrap_or((line, ""));
    let mut response = Vec::new();
    let field = match (name, arg) {
        ("run", "") => {
            plan.run_logged(&mut response)?;
            return Ok(response);
        }
        ("rebind", path) if !path.is_empty() => {
            plan.rebind_file(path)?;
            return Ok(response);
        }
        ("save_linear", "") => {
            let (slot, bytes) = plan.checkpoint_linearized()?;
            return Ok(format!("{slot} {bytes}").into_bytes());
        }
        ("free_linear", slot) => {
            plan.release_linearized(slot.parse()?)?;
            return Ok(response);
        }
        ("derivatives", "") => {
            plan.write_derivatives(&mut response)?;
            return Ok(response);
        }
        ("field", step) => plan.field(step.parse()?)?,
        ("gradient", "") => plan.log_gradient()?,
        #[cfg(feature = "hydrology")]
        ("low", "") => plan.low_field()?,
        #[cfg(feature = "hydrology")]
        ("channel_storage", step) => plan.channel_storage(step.parse()?)?.into_flattened(),
        #[cfg(feature = "hydrology")]
        ("channels", step) => plan.channel_state(step.parse()?)?.into_flattened(),
        ("pair", step) => {
            let (mut tangent, source) = plan.endpoint_derivatives(step.parse()?)?;
            tangent.extend(source);
            tangent
        }
        _ => return Err("unknown request".into()),
    };
    response.reserve(field.len() * 8);
    for value in field {
        response.extend(value.to_le_bytes());
    }
    Ok(response)
}

pub fn start(path: &str, restart: usize, lines: bool, pci: &str) -> Result<()> {
    if path != "-" && path != "-columns" {
        return serve(Plan::load(path, restart, lines, "auto", pci)?);
    }
    let mut input = io::stdin().lock();
    let mut header = [0; 8];
    input.read_exact(&mut header)?;
    let length = u64::from_le_bytes(header);
    let plan = if path == "-columns" {
        columns::initial(&mut input, length, restart, lines, pci)
    } else {
        Plan::from_reader(&mut input, length, restart, lines, "auto", pci)
    };
    drop(input);
    match plan {
        Ok(plan) => serve(plan),
        Err(error) => frame(
            &mut io::stdout().lock(),
            "error",
            error.to_string().as_bytes(),
        ),
    }
}

fn header(
    writer: &mut impl Write,
    status: &str,
    length: usize,
    stats: Option<gpu_execution_fvm::TransferStats>,
) -> Result<()> {
    if let Some(t) = stats {
        writeln!(
            writer,
            "{status} {length} {} {} {} {}",
            t.uploaded, t.upload_ns, t.downloaded, t.download_ns
        )?;
    } else {
        writeln!(writer, "{status} {length}")?;
    }
    Ok(())
}

fn session_reply(
    writer: &mut impl Write,
    status: &str,
    bytes: &[u8],
    stats: Option<gpu_execution_fvm::TransferStats>,
) -> Result<()> {
    header(writer, status, bytes.len(), stats)?;
    writer.write_all(bytes)?;
    writer.flush()?;
    Ok(())
}

// Only accept the specifically named anonymous descriptor inherited
// from the Python client. No supplied path is opened for writing.
#[cfg(target_os = "linux")]
fn mapped_output() -> Option<std::fs::File> {
    let fd = std::env::var("DW_VK_OUTPUT_FD").ok()?.parse::<u32>().ok()?;
    let path = format!("/proc/self/fd/{fd}");
    let link = std::fs::read_link(&path).ok()?;
    if link != std::path::Path::new("/memfd:dw-vulkan-output (deleted)") {
        return None;
    }
    std::fs::OpenOptions::new().write(true).open(path).ok()
}

#[cfg(not(target_os = "linux"))]
fn mapped_output() -> Option<std::fs::File> {
    None
}

fn serve(mut plan: Plan) -> Result<()> {
    let mut mapped = mapped_output();
    let mut output = io::stdout().lock();
    // Older clients expect exactly two header fields. New clients opt
    // into counters on the same replies without any new synchronization.
    let timed = std::env::var("DW_VK_REPLY_TIMINGS").as_deref() == Ok("1");
    session_reply(
        &mut output,
        "ok",
        plan.settings(),
        timed.then_some(plan.take_transfers()),
    )?;
    let mut input = io::stdin().lock();
    let mut line = String::new();
    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            break;
        }
        let command = line.trim_end_matches(['\r', '\n']);
        if matches!(
            command,
            "trajectory" | "trajectory_columns" | "mapped_columns"
        ) {
            match plan.trajectory_reply(command != "trajectory") {
                Ok(data) => {
                    if command == "mapped_columns" {
                        if let Some(file) = &mut mapped {
                            use std::io::Seek;
                            file.rewind()?;
                            data.write_to(file)?;
                            header(
                                &mut output,
                                "mapped",
                                data.byte_len(),
                                timed.then_some(plan.take_transfers()),
                            )?;
                            output.flush()?;
                            continue;
                        }
                    }
                    header(
                        &mut output,
                        "ok",
                        data.byte_len(),
                        timed.then_some(plan.take_transfers()),
                    )?;
                    data.write_to(&mut output)?;
                }
                Err(error) => frame(&mut output, "error", error.to_string().as_bytes())?,
            }
            continue;
        }
        let result = if let Some(length) = command.strip_prefix("replace ") {
            plan.rebind_reader(&mut input, length.parse()?)
                .map(|_| Vec::new())
        } else if let Some(length) = command.strip_prefix("exported_columns ") {
            columns::rebind(&mut plan, &mut input, length.parse()?, true).map(|_| Vec::new())
        } else if let Some(length) = command.strip_prefix("period_columns ") {
            columns::rebind(&mut plan, &mut input, length.parse()?, false).map(|_| Vec::new())
        } else if let Some(length) = command.strip_prefix("replace_exported ") {
            plan.rebind_exported(&mut input, length.parse()?)
                .map(|_| Vec::new())
        } else if let Some(length) = command.strip_prefix("replace_periods ") {
            plan.rebind_periods(&mut input, length.parse()?)
                .map(|_| Vec::new())
        } else if let Some(length) = command.strip_prefix("replace_shared ") {
            replace_shared(&mut plan, &mut input, length.parse()?).map(|_| Vec::new())
        } else if command == "initial_low" {
            let low = read_values::<f64>(&mut input, plan.rows())?;
            #[cfg(feature = "hydrology")]
            {
                match plan.initial_low(&low) {
                    Ok(()) => Ok(Vec::new()),
                    Err(error) => Err(error),
                }
            }
            #[cfg(not(feature = "hydrology"))]
            {
                drop(low);
                Err("low storage heads require hydrology".into())
            }
        } else if command == "replace_faces" {
            let cells = plan.face_rebind_cells();
            if cells == 0 {
                return Err("unexpected face request".into());
            }
            let faces = read_values::<f64>(&mut input, 3 * cells)?;
            plan.try_rebind_faces(&faces).map(|updated| {
                if updated {
                    Vec::new()
                } else {
                    b"full".to_vec()
                }
            })
        } else if let Some(size) = command.strip_prefix("channels_linear ") {
            let count = size.parse::<usize>()?;
            if count != plan.channel_partial_count() {
                return Err("too many reach partials".into());
            }
            plan.bind_channels(&read_values::<f64>(&mut input, count)?)
                .map(|_| Vec::new())
        } else if matches!(command, "tangent" | "transpose")
            || command.starts_with("tangent ")
            || command.starts_with("transpose ")
        {
            let rhs = read_values::<f64>(&mut input, plan.rows() * plan.steps())?;
            let mut response = Vec::new();
            let result = if let Some((action, slot)) = command.split_once(' ') {
                plan.solve_checkpoint(slot.parse()?, &rhs, action == "transpose", &mut response)
            } else {
                plan.solve_linearized(&rhs, command == "transpose", &mut response)
            };
            match result {
                Ok(values) => {
                    for value in values {
                        response.extend(value.to_le_bytes());
                    }
                    Ok(response)
                }
                Err(error) => Err(error),
            }
        } else if command == "directions" {
            if !plan.has_shared_series() {
                return Err("directions require shared calibration".into());
            }
            reseed(&mut plan, &mut input)
        } else {
            request(&mut plan, command)
        };
        match result {
            Ok(data) => session_reply(
                &mut output,
                "ok",
                &data,
                timed.then_some(plan.take_transfers()),
            )?,
            Err(error) => frame(&mut output, "error", error.to_string().as_bytes())?,
        }
    }
    Ok(())
}

// Iterate borrowed fields without expanding the schedule in memory. Only
// transport changes. The ordinary decoder checks every row and plan binding.
struct Planes<'a> {
    fields: std::vec::IntoIter<&'a [u8]>,
    current: &'a [u8],
}

impl Read for Planes<'_> {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if self.current.is_empty() {
            self.current = self.fields.next().unwrap_or_default();
        }
        self.current.read(dst)
    }
}

fn replace_shared(plan: &mut Plan, input: &mut impl Read, length: u64) -> Result<()> {
    const LIMIT: usize = 128 << 20;
    let mut frame = input.take(length);
    if length > LIMIT as u64 {
        io::copy(&mut frame, &mut io::sink())?;
        return Err("oversized shared frame".into());
    }
    let mut bytes = vec![0; length as usize];
    frame.read_exact(&mut bytes)?;
    let mut data = bytes.as_slice();
    let mut word = [0; 4];
    data.read_exact(&mut word)?;
    let size = u32::from_le_bytes(word) as usize;
    if size > data.len() || !size.is_multiple_of(8) || size > 1 << 20 {
        return Err("invalid plane table".into());
    }
    let (table, payload) = data.split_at(size);
    let mut fields = Vec::new();
    let mut expanded = 0;
    for entry in table.as_chunks::<8>().0 {
        let offset = u32::from_le_bytes(entry[..4].try_into()?) as usize;
        let count = u32::from_le_bytes(entry[4..].try_into()?) as usize;
        if count == 0 || count > LIMIT - expanded || count > payload.len().saturating_sub(offset) {
            return Err("invalid shared plane".into());
        }
        fields.push(&payload[offset..offset + count]);
        expanded += count;
    }
    plan.rebind_reader(
        Planes {
            fields: fields.into_iter(),
            current: &[],
        },
        expanded as u64,
    )
}

// Read one complete sensitivity request. The local client always sends
// one log direction then three FP64 planes per scheduled endpoint.
// The dimensions come exclusively from the checked plan.
fn reseed(plan: &mut Plan, input: &mut impl io::Read) -> Result<Vec<u8>> {
    let n = plan.rows();
    let mut planes = Vec::with_capacity(1 + 3 * plan.steps());
    for _ in 0..1 + 3 * plan.steps() {
        planes.push(read_values::<f64>(input, n)?);
    }
    let mut observations = Vec::with_capacity(plan.steps());
    for p in planes[1..].as_chunks::<3>().0 {
        observations.push(gpu_execution_fvm::Observation {
            source_direction: &p[0],
            target: &p[1],
            inverse_sigma: &p[2],
        });
    }
    let mut response = Vec::new();
    plan.differentiate_logged(&planes[0], &observations, &mut response)?;
    Ok(response)
}

/// # Safety
/// All byte patterns must be valid values and the type must have no padding.
unsafe trait Plain: Default + Copy {}
unsafe impl Plain for f64 {}
unsafe impl Plain for i32 {}
fn read_values<T: Plain>(input: &mut impl io::Read, len: usize) -> Result<Vec<T>> {
    // Only native little-endian f64 and i32 payloads are used by this worker.
    if !cfg!(target_endian = "little") {
        return Err("little endian host required".into());
    }
    let mut data = vec![T::default(); len];
    unsafe {
        input.read_exact(std::slice::from_raw_parts_mut(
            data.as_mut_ptr().cast(),
            std::mem::size_of_val(data.as_slice()),
        ))?;
    }
    Ok(data)
}

pub fn transport(pci: &str, mode: &str, restart: usize, updates: usize) -> Result<()> {
    let transient = mode == "--transport-transient";
    let heat = mode.starts_with("--heat");
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let header = read_values::<i32>(&mut input, 3)?;
    let [n, f, k] = [header[0] as usize, header[1] as usize, header[2] as usize];
    if !(1..=16_000_000).contains(&n) || !(n..=6 * n).contains(&f) || k > i32::MAX as usize {
        return Err("invalid transport size".into());
    }
    let started = std::time::Instant::now();
    let mut plan = {
        let ids = read_values::<i32>(&mut input, 12 * n + 4 * f + 1 + k)?;
        let data = read_values::<f64>(
            &mut input,
            if heat { 9 * n + f } else { 10 * n + 3 * f + k },
        )?;
        if heat && mode != "--heat" {
            let controls = gpu_execution_fvm::HeatLimiter {
                restart,
                updates,
                strongest: mode == "--heat-strongest",
            };
            gpu_execution_fvm::Transport::prepare_tvd(n, f, k, &ids, &data, pci, controls)?
        } else if heat {
            gpu_execution_fvm::Transport::prepare_heat(n, f, k, &ids, &data, pci, restart)?
        } else if transient {
            gpu_execution_fvm::Transport::prepare_transient(n, f, k, &ids, &data, pci, restart)?
        } else {
            gpu_execution_fvm::Transport::prepare(n, f, k, &ids, &data, pci)?
        }
    };
    prepared(
        &mut output,
        plan.device(),
        plan.allocated_bytes(),
        started,
        plan.pipeline_seconds(),
        transient && n >= 2,
        None,
    )?;
    let mut line = String::new();
    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            break;
        }
        let name = line.trim_end();
        if name == "accept" {
            plan.accept()?;
            continue;
        }
        let result = match name.split_once(' ').unwrap_or((name, "")) {
            ("reset", "") => plan
                .reset(&read_values::<f64>(
                    &mut input,
                    if transient { 2 * n } else { n },
                )?)
                .map(|_| Vec::new()),
            (cmd @ ("endpoint" | "fixed"), "") if transient => plan
                .endpoint(&read_values::<f64>(&mut input, n + f + k)?, cmd == "fixed")
                .map(|_| Vec::new()),
            (cmd @ ("normal" | "rescale"), "") if transient => {
                let bind = cmd == "normal";
                let count = n + 2 + if bind { f + k } else { 0 };
                plan.proportional(&read_values::<f64>(&mut input, count)?, bind)
                    .map(empty_field)
            }
            ("stage", "") if transient => plan
                .stage(&read_values::<f64>(&mut input, 2 * (n + f + k))?)
                .map(|_| Vec::new()),
            ("forcing", "") if transient => plan
                .forcing(&read_values::<f64>(&mut input, 3 * n + 2 * f)?)
                .map(|_| Vec::new()),
            ("checkpoint", "") if transient || heat => {
                plan.checkpoint().map(|slot| vec![slot as f64])
            }
            (cmd @ ("restore" | "release"), slot) if transient || heat => plan
                .restore(slot.parse()?, cmd == "release")
                .map(|_| Vec::new()),
            ("inventory", "") if transient => plan.inventory(),
            ("field", "") => plan.field(),
            ("sample", count) => {
                let count = count.parse::<usize>()?;
                if count > n {
                    return Err("too many observations".into());
                }
                plan.sample(&read_values::<f64>(&mut input, count)?)
            }
            ("uniform", budget) if heat => plan
                .heat_step(&read_values::<f64>(&mut input, 32)?, budget.parse()?)
                .map(Vec::from),
            ("heat", budget) if heat => plan
                .heat_step(
                    &read_values::<f64>(&mut input, 4 + 4 * f + 7 * n)?,
                    budget.parse()?,
                )
                .map(Vec::from),
            ("implicit", controls) if transient => {
                let fields = controls.split_whitespace().collect::<Vec<_>>();
                if fields.len() != 4 {
                    return Err("invalid implicit controls".into());
                }
                plan.implicit(
                    fields[0].parse()?,
                    fields[1].parse()?,
                    fields[2].parse()?,
                    fields[3].parse()?,
                )
                .map(Vec::from)
            }
            (mode @ ("muscl" | "upwind"), step) => {
                plan.trial(step.parse()?, mode == "muscl").map(Vec::from)
            }
            _ => Err("unknown transport command".into()),
        };
        field_response(&mut output, result, None)?;
    }
    Ok(())
}

fn prepared(
    mut output: &mut impl Write,
    device: &str,
    bytes: u64,
    started: std::time::Instant,
    pipelines: f64,
    proportional: bool,
    surface: Option<&gpu_execution_fvm::Surface>,
) -> Result<()> {
    let surface_controls = surface.is_some();
    let linear = surface.is_some_and(gpu_execution_fvm::Surface::linearize);
    let tape = surface.map_or(0, gpu_execution_fvm::Surface::tape_steps);
    let seed_limit = if linear {
        gpu_execution_fvm::Surface::MAX_OBSERVED_SEEDS
    } else {
        0
    };
    let pumps = surface.map_or(0, gpu_execution_fvm::Surface::pump_count);
    let links = surface.map_or(0, gpu_execution_fvm::Surface::structure_count);
    let gravity = surface.is_some_and(gpu_execution_fvm::Surface::implicit_gravity);
    let local = surface.is_some_and(gpu_execution_fvm::Surface::local_switching);
    let stats = if std::env::var("DW_VK_REPLY_TIMINGS").as_deref() == Ok("1") {
        surface.map(gpu_execution_fvm::Surface::take_transfers)
    } else {
        None
    };
    let replay = if surface_controls {
        gpu_execution_fvm::Surface::REPLAY_CAPACITY
    } else {
        0
    };
    session_reply(
        &mut output,
        "ok",
        format!(
            r#"{{"device":{:?},"allocated_bytes":{},"setup_s":{},"pipeline_s":{},"proportional_dispersion":{proportional},"surface_controls":{surface_controls},"surface_replay_steps":{replay},"surface_stage_controls":{surface_controls},"surface_initial_state":{surface_controls},"surface_implicit_gravity":{gravity},"surface_local_switching":{local},"surface_hydraulic_actions":{linear},"surface_bed_control":{linear},"surface_bed_gauges":true,"surface_direction_ranges":{linear},"surface_reverse_seeds":{seed_limit},"surface_tape_steps":{tape},"surface_retained_tape":{linear},"surface_record_replay":{linear},"surface_links":{links},"surface_opening_actions":{linear},"surface_pumps":{pumps},"surface_pressure_actions":{gravity}}}"#,
            device,
            bytes,
            started.elapsed().as_secs_f64(),
            pipelines
        )
        .as_bytes(),
        stats,
    )
}

fn field_response(
    output: &mut impl Write,
    result: Result<Vec<f64>>,
    stats: Option<gpu_execution_fvm::TransferStats>,
) -> Result<()> {
    match result {
        Ok(values) => {
            let bytes =
                unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len() * 8) };
            session_reply(output, "ok", bytes, stats)?;
        }
        Err(err) => session_reply(output, "error", err.to_string().as_bytes(), stats)?,
    }
    Ok(())
}

pub fn surface(pci: &str, mode: &str) -> Result<()> {
    use gpu_execution_fvm::{Surface, SurfaceForcing, SurfaceLimiter};
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let header = read_values::<i32>(&mut input, 3)?;
    let (nx, ny) = (header[0] as usize, header[1] as usize);
    let (n, f) = Surface::dimensions(nx, ny)?;
    let started = std::time::Instant::now();
    let mut forcing = SurfaceForcing {
        tiles: mode.ends_with("-tiles"),
        linearize: matches!(
            mode,
            "--surface-linear" | "--surface-linear-gravity" | "--surface-linear-local"
        ),
        implicit_gravity: matches!(
            mode.trim_end_matches("-tiles"),
            "--surface-gravity"
                | "--surface-local"
                | "--surface-linear-gravity"
                | "--surface-linear-local"
        ),
        local_switching: matches!(
            mode.trim_end_matches("-tiles"),
            "--surface-local" | "--surface-linear-local"
        ),
        ..SurfaceForcing::default()
    };
    let mut has_links = false;
    let (restart, graded) = if forcing.linearize
        || forcing.tiles
        || forcing.implicit_gravity
        || mode == "--surface-options"
    {
        let options = read_values::<i32>(&mut input, 5)?;
        // Low bits preserve the original limiter codes. A legacy worker
        // rejects non-default boundary options as an unknown limiter.
        if !(0..256).contains(&options[0]) {
            return Err("invalid surface boundary options".into());
        }
        forcing.stage_law = ((options[0] >> 2) & 3) as u32;
        forcing.constant_free = options[0] & 16 != 0;
        forcing.low_froude = options[0] & 32 != 0;
        forcing.routed_contact = options[0] & 64 != 0;
        has_links = options[0] & 128 != 0;
        forcing.limiter = match options[0] & 3 {
            0 => SurfaceLimiter::Adaptive,
            1 => SurfaceLimiter::Mc,
            2 => SurfaceLimiter::Minmod,
            _ => return Err("invalid slope limiter".into()),
        };
        if !matches!(options[1], 0 | 1)
            || !matches!(options[2], 0..=2)
            || options[3..].iter().any(|&v| v != 0 && v != 1)
        {
            return Err("invalid surface options".into());
        }
        forcing.directional_cfl = options[1] != 0;
        forcing.geometric_predictor = options[2] == 1;
        forcing.damped_predictor = options[2] == 2;
        (options[3] != 0, options[4] != 0)
    } else {
        (
            mode.ends_with("-restart"),
            mode.starts_with("--surface-grid"),
        )
    };
    if mode != "--surface" {
        let options = read_values::<i32>(&mut input, 4)?;
        forcing.counts = [
            options[0] as usize,
            options[1] as usize,
            options[2] as usize,
        ];
        forcing.exponential = options[3] != 0;
        forcing.data = read_values::<f64>(&mut input, forcing.len_for(n)?)?;
    }
    if graded {
        forcing.widths = read_values::<f64>(&mut input, nx + ny)?;
    }
    let extra = if restart {
        Surface::history_len(n, f)
    } else {
        0
    };
    let [rain_count, x_count, y_count] = forcing.counts;
    let mask = read_values::<i32>(&mut input, n + f)?;
    let values = read_values::<f64>(&mut input, 7 + 7 * n + f + extra)?;
    if has_links {
        use gpu_execution_fvm::SurfaceLinks;
        let sizes = read_values::<i32>(&mut input, 3)?;
        let (count, pumps, points) = (sizes[0] as usize, sizes[1] as usize, sizes[2] as usize);
        let size = SurfaceLinks::length(count, pumps, points, n)?;
        forcing.links = Some(SurfaceLinks {
            count,
            pumps,
            points,
            fields: read_values::<f64>(&mut input, size)?,
        });
    }
    let mut plan = match Surface::prepare(nx, ny, header[2] != 0, &mask, &values, forcing, pci) {
        Ok(plan) => plan,
        Err(error) => return frame(&mut output, "error", error.to_string().as_bytes()),
    };
    prepared(
        &mut output,
        plan.device(),
        plan.allocated_bytes(),
        started,
        plan.pipeline_seconds(),
        false,
        Some(&plan),
    )?;
    let timed = std::env::var("DW_VK_REPLY_TIMINGS").as_deref() == Ok("1");
    let mut line = String::new();
    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            break;
        }
        let tokens = line.split_whitespace().collect::<Vec<_>>();
        let result = match tokens.as_slice() {
            ["run", duration, steps] => plan
                .advance(duration.parse()?, steps.parse()?)
                .map(Vec::from),
            ["step", cap] => plan.step(cap.parse()?),
            ["reverse_init"] => plan.begin_reverse().map(empty_field),
            ["reverse_seed", count] => {
                let count = count.parse::<usize>()?;
                if count > 8 * f {
                    return Err("too many hydraulic seeds".into());
                }
                plan.seed(&read_values::<f64>(&mut input, 2 * count)?)
                    .map(empty_field)
            }
            ["reverse_observed", slot, count, first, budget, seeds] => {
                let count = count.parse::<usize>()?;
                let seeds = seeds.parse::<usize>()?;
                if count > Surface::HISTORY_CAPACITY || seeds > Surface::MAX_OBSERVED_SEEDS {
                    return Err("oversize observed hydraulic replay".into());
                }
                let clock = read_values::<f64>(&mut input, 2 * count)?;
                let table = read_values::<f64>(&mut input, 3 * seeds)?;
                plan.reverse_observed(
                    slot.parse()?,
                    &clock,
                    first.parse()?,
                    budget.parse()?,
                    &table,
                )
            }
            ["reverse", slot, count, first, budget] => {
                let count = count.parse::<usize>()?;
                if count > Surface::HISTORY_CAPACITY {
                    return Err("reverse interval too long".into());
                }
                let clock = read_values::<f64>(&mut input, 2 * count)?;
                plan.reverse_steps(slot.parse()?, &clock, first.parse()?, budget.parse()?)
            }
            ["gradient", first, count] => plan.gradient(first.parse()?, count.parse()?),
            ["direction_ranges", spans @ ..] => {
                if spans.len() % 2 != 0 || spans.len() > 48 {
                    return Err("invalid number of hydraulic ranges".into());
                }
                let mut ranges = Vec::new();
                let mut count = 0;
                for pair in spans.chunks_exact(2) {
                    let first = pair[0].parse::<usize>()?;
                    let length = pair[1].parse::<usize>()?;
                    if length > plan.direction_len() - count {
                        return Err("oversized hydraulic tangent".into());
                    }
                    count += length;
                    ranges.push((first, length));
                }
                plan.direction_ranges(&ranges, &read_values::<f64>(&mut input, count)?)
                    .map(empty_field)
            }
            ["direction"] => plan
                .direction(&read_values::<f64>(&mut input, plan.direction_len())?)
                .map(empty_field),
            [op @ ("replay" | "linear_replay" | "record_replay"), count] => {
                let count = count.parse::<usize>()?;
                if count > gpu_execution_fvm::Surface::REPLAY_CAPACITY {
                    return Err("surface replay block exceeds device clock".into());
                }
                let clock = read_values::<f64>(&mut input, 2 * count)?;
                if *op == "linear_replay" {
                    plan.linear_steps(&clock)
                } else if *op == "record_replay" {
                    plan.record_replay(&clock)
                } else {
                    plan.replay_steps(&clock)
                }
            }
            ["clock", duration, steps] => {
                plan.advance_with_clock(duration.parse()?, steps.parse()?)
            }
            ["run_stats", duration, steps] => {
                plan.advance_with_statistics(duration.parse()?, steps.parse()?)
            }
            [op @ ("gauges" | "linear_gauges"), nodes @ ..] if !nodes.is_empty() => {
                let mut indices = Vec::with_capacity(nodes.len());
                for node in nodes {
                    indices.push(node.parse()?);
                }
                if *op == "gauges" {
                    plan.gauges(&indices)
                } else {
                    plan.linear_gauges(&indices)
                }
            }
            ["structure_records"] => plan.structure_records(),
            ["opening_controls"] => plan
                .bind_structures(&read_values::<f64>(
                    &mut input,
                    12 * plan.structure_count(),
                )?)
                .map(empty_field),
            ["pump_enabled"] => plan
                .pump_enabled(&read_values::<f64>(&mut input, plan.pump_count())?)
                .map(empty_field),
            ["pressure_system"] => plan.pressure_system(),
            ["pressure_jvp"] => {
                plan.pressure_action(false, &read_values::<f64>(&mut input, 3 * n)?)
            }
            ["pressure_vjp"] => plan.pressure_action(true, &read_values::<f64>(&mut input, n)?),
            ["volume"] => plan.face_fields(true),
            ["discharge"] => plan.face_fields(false),
            ["fields", first, count] => plan.fields(first.parse()?, count.parse()?),
            ["checkpoint"] => match plan.checkpoint() {
                Ok(slot) => Ok(vec![slot as f64]),
                Err(e) => Err(e),
            },
            ["restore", slot] => plan.restore(slot.parse()?).map(empty_field),
            ["release", slot] => plan.release(slot.parse()?).map(empty_field),
            [name @ ("bed" | "manning" | "rain_rates" | "levels_x" | "levels_y" | "multiplier"
            | "soil")] => {
                let count = match *name {
                    "rain_rates" => rain_count,
                    "levels_x" => x_count,
                    "levels_y" => y_count,
                    "soil" => 3 * n,
                    _ => n,
                };
                plan.bind_control(name, &read_values::<f64>(&mut input, count)?)
                    .map(empty_field)
            }
            ["initial_state"] => plan
                .set_initial_state(&read_values::<f64>(&mut input, 3 * n)?)
                .map(empty_field),
            ["sources"] => plan
                .forcing(false, &read_values::<f64>(&mut input, 2 * n)?)
                .map(empty_field),
            ["stages"] => plan
                .forcing(true, &read_values::<f64>(&mut input, f)?)
                .map(empty_field),
            _ => Err("unknown surface command".into()),
        };
        field_response(&mut output, result, timed.then_some(plan.take_transfers()))?;
    }
    Ok(())
}
fn empty_field(_: ()) -> Vec<f64> {
    Vec::new()
}

fn leaf_planes(input: &mut impl Read, n: usize, external: usize) -> Result<Vec<(usize, Vec<f64>)>> {
    let count = read_values::<i32>(input, 1)?[0] as usize;
    if count > 8 {
        return Err("invalid local plane count".into());
    }
    let mut planes = Vec::with_capacity(count);
    let mut seen = [false; 8];
    for _ in 0..count {
        let index = read_values::<i32>(input, 1)?[0] as usize;
        if index >= 8 || seen[index] {
            return Err("invalid local control plane".into());
        }
        seen[index] = true;
        let data = read_values::<f64>(input, if index == 7 { external } else { n })?;
        planes.push((index, data));
    }
    Ok(planes)
}

pub fn leaf(pci: &str, mode: &str) -> Result<()> {
    use gpu_execution_fvm::Leaf;
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let started = std::time::Instant::now();
    let header = read_values::<i32>(&mut input, 4)?;
    let (n, m, interior) = Leaf::dimensions(&header)?;
    let mut plan = match Leaf::prepare(
        pci,
        &header,
        &read_values::<f64>(&mut input, 5)?,
        &read_values::<f64>(&mut input, 9 * n)?,
        &read_values::<i32>(&mut input, n)?,
        &read_values::<i32>(&mut input, 3 * m)?,
        &read_values::<f64>(&mut input, 6 * m)?,
        &read_values::<f64>(&mut input, 2 * interior)?,
        &if matches!(
            mode,
            "--surface-leaf-pressure" | "--surface-leaf-cycle" | "--surface-leaf-pressure-actions"
        ) {
            let len = read_values::<i32>(&mut input, 1)?[0] as usize;
            if (len == 0 && mode != "--surface-leaf-cycle") || len > 32 * (n + m) + 64 {
                return Err("invalid leaf projection dimensions".into());
            }
            read_values::<i32>(&mut input, len)?
        } else {
            Vec::new()
        },
        &if mode == "--surface-leaf-cycle" {
            read_values::<i32>(&mut input, n)?
        } else {
            Vec::new()
        },
        &if matches!(
            mode,
            "--surface-leaf-actions" | "--surface-leaf-pressure-actions"
        ) {
            read_values::<i32>(&mut input, 2)?
        } else {
            Vec::new()
        },
    ) {
        Ok(plan) => plan,
        Err(e) => return field_response(&mut output, Err(e), None),
    };
    let timed = std::env::var("DW_VK_REPLY_TIMINGS").as_deref() == Ok("1");
    let settings = format!(
        r#"{{"device":{:?},"allocated_bytes":{},"pipeline_s":{},"setup_s":{},"leaf_version":1,"leaf_fast_cap":true,"leaf_sparse_pressure":true,"leaf_undo":true,"leaf_separate_state":true,"control_planes":true,"leaf_gauges":true,"leaf_separate_fields":true,"leaf_forward_roots":true,"leaf_selected_gradients":true,"leaf_actions":{},"leaf_pressure_actions":{},"leaf_history":{}}}"#,
        plan.device(),
        plan.allocated_bytes(),
        plan.pipeline_seconds(),
        started.elapsed().as_secs_f64(),
        matches!(
            mode,
            "--surface-leaf-actions" | "--surface-leaf-pressure-actions"
        ),
        mode == "--surface-leaf-pressure-actions",
        plan.action_history()
    );
    session_reply(
        &mut output,
        "ok",
        settings.as_bytes(),
        timed.then_some(plan.take_transfers()),
    )?;
    let mut line = String::new();
    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            break;
        }
        let tokens = line.split_whitespace().collect::<Vec<_>>();
        let result = match tokens.as_slice() {
            ["trajectory", rows, samples, limit] => {
                let rows = rows.parse::<usize>()?;
                let samples = samples.parse::<usize>()?;
                if !(1..=65536).contains(&rows) || !(rows..=1 << 20).contains(&samples) {
                    return Err("invalid local observation dimensions".into());
                }
                plan.trajectory(
                    &read_values::<f64>(&mut input, rows)?,
                    &read_values::<i32>(&mut input, rows)?,
                    &read_values::<i32>(&mut input, samples)?,
                    limit.parse()?,
                )
            }
            [name @ ("leaf-replay" | "leaf-jvp" | "leaf-vjp"), budget]
            | [name @ "leaf-vjp", budget, _] => {
                let mask = match tokens.get(2) {
                    Some(value) => value.parse::<u8>()?,
                    None => u8::MAX,
                };
                let controls = leaf_planes(&mut input, n, m - interior)?;
                let tangent = if *name == "leaf-jvp" {
                    Some(leaf_planes(&mut input, n, m - interior)?)
                } else {
                    None
                };
                let seed = if *name == "leaf-vjp" {
                    Some(read_values::<f64>(&mut input, plan.sample_count())?)
                } else {
                    None
                };
                plan.fixed_action(controls, tangent, seed, budget.parse()?, mask)
            }
            ["controls"] => plan.controls(
                &read_values::<f64>(&mut input, 2 * n)?,
                &read_values::<i32>(&mut input, m - interior)?,
                &read_values::<f64>(&mut input, m - interior)?,
            ),
            ["planes", mask] => {
                let mask = mask.parse::<u8>()?;
                let ext = if mask & 4 != 0 { m - interior } else { 0 };
                plan.control_planes(
                    mask,
                    &read_values::<f64>(&mut input, (mask & 3).count_ones() as usize * n)?,
                    &read_values::<i32>(&mut input, ext)?,
                    &read_values::<f64>(&mut input, ext)?,
                )
            }
            ["undo"] => plan.undo(),
            [name @ ("state" | "state-fields")] => plan.state(
                &read_values::<f64>(&mut input, 7 * n)?,
                *name == "state-fields",
            ),
            ["volume"] => plan.volumes(),
            ["schedules"] => Ok(plan.schedules.clone()),
            ["samples"] => Ok(plan.samples.clone()),
            ["fast-cap", seconds] => plan.limit_substeps(seconds.parse()?),
            ["predict-substeps"] => plan.predict_substeps(),
            ["measure-methods"] => plan.measure_methods(),
            ["separate-fields"] => {
                plan.separate_fields = true;
                Ok(Vec::new())
            }
            ["gauges", rows, cols, limit, mode] => {
                let rows = rows.parse::<usize>()?;
                let cols = cols.parse::<usize>()?;
                if !(1..=65536).contains(&rows) || cols == 0 || cols > 8_388_608 / rows {
                    return Err("invalid leaf gauge dimensions".into());
                }
                plan.advance(
                    &read_values::<f64>(&mut input, rows)?,
                    &read_values::<i32>(&mut input, cols)?,
                    limit.parse()?,
                    *mode == "1",
                    *mode == "2",
                    false,
                    false,
                )
            }
            ["advance", duration, limit, sparse, one, fixed] => plan.advance(
                &[duration.parse()?],
                &[],
                limit.parse()?,
                *sparse == "1",
                *sparse == "2",
                *one == "1",
                *fixed == "1",
            ),
            _ => Err("unknown leaf command".into()),
        };
        field_response(&mut output, result, timed.then_some(plan.take_transfers()))?;
    }
    Ok(())
}
