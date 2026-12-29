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
    for line in io::stdin().lock().lines() {
        match request(&mut plan, &line?) {
            Ok(data) => frame(&mut output, "ok", &data)?,
            Err(error) => frame(&mut output, "error", error.to_string().as_bytes())?,
        }
    }
    Ok(())
}
