// SPDX-License-Identifier: AGPL-3.0-only
//! One local client per plan. No sockets and no device handles across the
//! process boundary. Commands run only at fenced solve boundaries.
use gpu_execution_fvm::{Plan, Result};
use std::io::{self, BufRead, Write};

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
        ("trajectory", "") => {
            plan.write_results(&mut response)?;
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

pub fn serve(mut plan: Plan) -> Result<()> {
    let mut output = io::stdout().lock();
    frame(&mut output, "ok", plan.settings())?;
    let mut input = io::stdin().lock();
    let mut line = String::new();
    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            break;
        }
        let command = line.trim_end_matches(['\r', '\n']);
        let result = if matches!(command, "tangent" | "transpose") {
            let mut data = vec![0u8; 8 * plan.rows() * plan.steps()];
            io::Read::read_exact(&mut input, &mut data)?;
            let rhs: Vec<_> = data
                .as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(f64::from_le_bytes)
                .collect();
            let mut response = Vec::new();
            match plan.solve_linearized(&rhs, command == "transpose", &mut response) {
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
            Ok(data) => frame(&mut output, "ok", &data)?,
            Err(error) => frame(&mut output, "error", error.to_string().as_bytes())?,
        }
    }
    Ok(())
}

// Read one complete sensitivity request. The local client always sends
// one log direction then three FP64 planes per scheduled endpoint.
// The dimensions come exclusively from the checked plan.
fn reseed(plan: &mut Plan, input: &mut impl io::Read) -> Result<Vec<u8>> {
    let n = plan.rows();
    let mut scratch = vec![0u8; 8 * n];
    let mut planes = Vec::new();
    for _ in 0..1 + 3 * plan.steps() {
        input.read_exact(&mut scratch)?;
        let mut values = Vec::with_capacity(n);
        for word in scratch.as_chunks::<8>().0 {
            values.push(f64::from_le_bytes(*word));
        }
        planes.push(values);
    }
    let mut observations = Vec::with_capacity(plan.steps());
    for p in planes[1..].chunks_exact(3) {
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
