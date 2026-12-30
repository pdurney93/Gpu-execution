// SPDX-License-Identifier: AGPL-3.0-only
//! Harmonic-face head derivatives. Each input set requests one combined
//! log-conductivity and source JVP, followed by a weighted loss VJP.
use crate::{
    engine::{Engine, Replay, REPORT},
    model::{Model, Params},
    Graph, Result, Stats,
};
use std::time::Instant;

pub struct Sensitivity {
    pub linearized: bool,
    pub base: usize,
    pub input: Vec<f64>,
    pub history: usize,
    pub pairs: usize,
    pub shared_k: bool,
    pub gradient_only: bool,
    pub output_len: usize,
}

impl Sensitivity {
    // One in-place right-hand side per step. These commands only run
    // on request, once a complete forward trajectory has been accepted.
    pub fn linearized(doubles: &mut usize, rows: usize, pairs: usize) -> Result<Self> {
        let base = *doubles;
        let len = rows.checked_mul(pairs).ok_or("derivative size overflow")?;
        *doubles = base.checked_add(len).ok_or("derivative address overflow")?;
        if *doubles > i32::MAX as usize {
            return Err("linearized history exceeds the device address range".into());
        }
        Ok(Self {
            linearized: true,
            base,
            input: Vec::new(),
            history: base,
            pairs,
            shared_k: false,
            gradient_only: false,
            output_len: len,
        })
    }

    pub fn read(
        file: &mut impl crate::Source,
        p: Params,
        doubles: &mut usize,
        indices: &[i32],
        faces: &[f64],
        version: u8,
    ) -> Result<Self> {
        let mut count = [0; 4];
        file.read_exact(&mut count)?;
        let pairs = u32::from_le_bytes(count) as usize;
        let n = p[0] as usize;
        let base = *doubles;
        let shared_k = matches!(version, b'9' | b'B');
        // Ordinary slots contain log-K, source, observation and weight.
        // A static series supplies log-K once, before the other triples.
        let directions = if shared_k { 1 } else { pairs };
        let len = (3 + directions + 3 * pairs) * n;
        let gradient_only = std::env::var("DW_VK_GRADIENT_ONLY").as_deref() == Ok("1");
        if gradient_only && !shared_k {
            return Err("gradient-only execution requires a static log-K series".into());
        }
        // The reduced layout uploads just resistances, observations and
        // weights. Keep one rolling adjoint after the aggregate gradient.
        let uploaded = if gradient_only {
            (3 + 2 * pairs) * n
        } else {
            len
        };
        let history = base + uploaded;
        let output_len = if gradient_only {
            n
        } else {
            (2 * pairs + directions) * n
        };
        let end = history + output_len + usize::from(gradient_only) * n;
        let remaining = file.remaining()?;
        if pairs == 0
            || end > i32::MAX as usize
            || remaining < (len * 8) as u64
            || (version == b'4' && remaining != (len * 8) as u64)
        {
            return Err("invalid derivative payload".into());
        }
        let mut input = Vec::new();
        crate::model::append_f64(file, &mut input, len)?;
        if input.iter().any(|x| !x.is_finite()) || input[..3 * n].iter().any(|&r| r <= 0.) {
            return Err("invalid resistance, direction or observation".into());
        }
        // Each directional resistance belongs to the DIS free row. On
        // internal faces check the harmonic law before using its derivative.
        for axis in 0..3 {
            for t in 0..n {
                let j = indices[p[2] as usize + axis * n + t];
                if j >= 0 {
                    let own = indices[n + t] as usize;
                    let other = indices[n + j as usize] as usize;
                    let c = faces[p[3] as usize + axis * n + t];
                    let check = c * (input[axis * n + own] + input[axis * n + other]);
                    if !check.is_finite() || (check - 1.).abs() > 16. * f64::EPSILON {
                        return Err("derivatives require harmonic faces without barriers".into());
                    }
                }
            }
        }
        if gradient_only {
            // Validate the entire original payload, even unused directions.
            for pair in 0..pairs {
                let observation = (5 + 3 * pair) * n;
                input.copy_within(observation..observation + 2 * n, (3 + 2 * pair) * n);
            }
            input.truncate(uploaded);
        }
        *doubles = end;
        Ok(Self {
            linearized: false,
            base,
            input,
            history,
            pairs,
            shared_k,
            gradient_only,
            output_len,
        })
    }
}

pub struct Pair {
    actions: Vec<(Replay, Replay)>,
}

impl Pair {
    pub unsafe fn record(e: &Engine, m: &Model) -> Result<Vec<Self>> {
        let Some(s) = &m.sensitivity else {
            return Ok(Vec::new());
        };
        let mut pairs = Vec::new();
        for pair in 0..s.pairs {
            let mut p = m.levels[0];
            let n = p[0] as usize;
            let steps = m.schedule.as_ref().map_or(1, |v| v.steps.len());
            let step = pair % steps;
            // Seed and gradient borrow the unused parent slot for
            // half-resistances. Keep h0 for convertible geometry.
            p[9] = s.base as i32;
            let stride = if s.shared_k { 2 } else { 3 };
            let seed = if s.gradient_only {
                s.base + (3 + 2 * pair) * n
            } else {
                s.base + (3 + (stride + 1) * pair) * n
            };
            p[12] = if s.shared_k {
                (s.base + 3 * n) as i32
            } else {
                seed as i32
            };
            let mut actions = Vec::new();
            for reverse in usize::from(s.gradient_only)..=1 {
                // Bind the source for a tangent or the observation for an
                // adjoint. The adjacent field holds its observation weight.
                p[30] = if s.gradient_only {
                    seed
                } else {
                    seed + (1 + reverse) * n
                } as i32;
                p[31] = reverse as i32;
                let mut cmd = e.record()?;
                let mut carry = None;
                // Seed reads the derivative at the adjacent endpoint
                // directly from output storage, in free DIS order.
                p[28] = 0;
                if let Some(schedule) = &m.schedule {
                    let record = &schedule.steps[step];
                    let mut stage = m.levels[0];
                    record.bind(&mut stage, (schedule.history + step * n) as i32);
                    if schedule.directed {
                        // Steady planes have no time coupling. Use the transient
                        // flag for the transpose and preserve the low head.
                        stage[26] = reverse as i32;
                    }
                    cmd.launch("stage", stage, p[0] + schedule.fixed as i32);
                    if schedule.directed {
                        // Recreate the unshifted slopes at the accepted endpoint,
                        // including the fixed neighbour and active drain terms.
                        let mut physical = m.levels[0];
                        physical[31] = 3;
                        cmd.launch("physical", physical, p[0]);
                        Graph::plane_hierarchy(&mut cmd, m);
                    } else if schedule.convertible {
                        // Archived heads and instantaneous prescribed values
                        // become visible together after the stage barrier.
                        cmd.launch("differentiate", p, p[0]);
                    }
                    if schedule.reaches > 0 {
                        let mut bind = m.levels[0];
                        bind[27] = (m.indices.len() - m.rows) as i32;
                        bind[28] = schedule.reaches as i32;
                        let stride =
                            crate::streams::derivative_width(schedule.wave) * schedule.reaches;
                        bind[30] = (s.history + s.output_len + step * stride) as i32;
                        bind[25] = (schedule.exchanges
                            + step * schedule.reaches * crate::streams::output_width(schedule.wave))
                            as i32;
                        bind[26] = record.prescribed + schedule.fixed as i32;
                        bind[31] = reverse as i32;
                        cmd.launch("channel_bind", bind, bind[28]);
                        if schedule.wave {
                            bind[9] = schedule.network;
                            bind[12] = 0;
                            bind[13] = (s.history + step * n) as i32;
                            bind[5] = 0;
                            if (reverse == 0 && step > 0) || (reverse == 1 && step + 1 < steps) {
                                let neighbor = if reverse == 0 { step - 1 } else { step + 1 };
                                bind[12] = (s.history
                                    + s.output_len
                                    + neighbor * stride
                                    + 6 * schedule.reaches)
                                    as i32;
                                cmd.launch("channel_memory", bind, bind[28]);
                                cmd.launch("channel_source", bind, bind[28]);
                            }
                            bind[5] = 1;
                            carry = Some(bind);
                        }
                    }
                    if !schedule.directed {
                        Graph::factors(&mut cmd, m);
                    }
                    let future = reverse == 1;
                    let adjacent = step + usize::from(future);
                    if (1..steps).contains(&adjacent) && schedule.steps[adjacent].transient {
                        let coupled = &schedule.steps[adjacent];
                        p[26] = coupled.storage;
                        if schedule.convertible {
                            // Derivative with respect to the old endpoint of
                            // the coupled step. The reverse sweep uses
                            // next step rates at this step's accepted head.
                            p[10] = (schedule.history + (adjacent - 1) * n) as i32;
                            p[11] = coupled.prescribed - n as i32;
                        }
                        let slot = if s.gradient_only {
                            1
                        } else if future {
                            (pair + 1) * stride + 1
                        } else {
                            (pair - 1) * stride
                        };
                        p[28] = if s.linearized {
                            (s.history + (if future { pair + 1 } else { pair - 1 }) * n) as i32
                        } else {
                            (s.history + slot * n) as i32
                        };
                    }
                }
                if s.linearized {
                    p[30] = (s.history + pair * n) as i32;
                    p[31] = 2;
                }
                cmd.launch("seed", p, p[0]);
                // The seed offset is dead during the norm reduction.
                // Tighten only the tangent and transpose solve if requested.
                let mut norm = p;
                norm[30] = i32::from(e.tight_derivatives);
                cmd.launch("seed_norm", norm, 256);
                let init = cmd.finish(true)?;
                let mut cmd = e.record()?;
                let mut output = p;
                // Read the next adjoint in seed, then overwrite that
                // slot only after the linear solve has finished.
                let first = if s.gradient_only { 0 } else { stride * pair };
                output[30] = (s.history + (first + reverse) * n) as i32;
                let gradient = if s.gradient_only {
                    0
                } else if s.shared_k {
                    2 * steps
                } else {
                    first + 2
                };
                output[12] = (s.history + gradient * n) as i32;
                // First reverse step overwrites stale values from a previous replay.
                output[28] = i32::from(s.shared_k && step + 1 < steps);
                if s.linearized {
                    // Store only the solution, with the same DIS ordering as the seed.
                    output[30] = p[30];
                    output[31] = 0;
                }
                if let Some(bind) = carry {
                    cmd.launch("channel_memory", bind, bind[28]);
                }
                cmd.launch("gradient", output, p[0]);
                cmd.launch("check_gradient", output, 1);
                actions.push((init, cmd.finish(true)?));
            }
            pairs.push(Self { actions });
        }
        Ok(pairs)
    }
}

// Parameter slots are series-major and chronological. Each complete
// tangent sweep precedes its reverse sweep. A steady step cuts history.
pub unsafe fn run(
    e: &Engine,
    g: &Graph,
    m: &Model,
    run: usize,
    transpose: Option<bool>,
    log: &mut impl std::io::Write,
) -> Result<Vec<f64>> {
    if m.sensitivity.as_ref().is_some_and(|s| s.linearized) != transpose.is_some() {
        return Ok(Vec::new());
    }
    let steps = g.assembly.len();
    let shared = matches!(&m.sensitivity,Some(s) if s.shared_k);
    let mut losses = if shared { vec![0.; steps] } else { Vec::new() };
    for (pair, series) in g.pairs.chunks_exact(steps).enumerate() {
        let first = 2 - series[0].actions.len();
        for (reverse, direction) in ["jvp", "vjp"].into_iter().enumerate().skip(first) {
            if transpose.is_some_and(|adjoint| adjoint != (reverse == 1)) {
                continue;
            }
            for ordinal in 0..steps {
                let step = if reverse == 0 {
                    ordinal
                } else {
                    steps - 1 - ordinal
                };
                let (init, store) = &series[step].actions[reverse - first];
                let mut stats = Stats::default();
                let start = Instant::now();
                stats.run(e, init)?;
                let residuals = if stats.report[1] == 0. {
                    vec![0.]
                } else {
                    stats.linear(e, g, m, 500)?
                };
                let r: [f64; REPORT] = stats.report;
                stats.run(e, store)?;
                if reverse == 1 && shared {
                    losses[step] = r[15];
                }
                let seconds = start.elapsed().as_secs_f64();
                writeln!(
                    log,
                    r#"{{"run":{run},"pair":{pair},"step":{step},"direction":"{direction}","seconds":{seconds},"target":{},"residuals":{residuals:?},"iterations":{},"loss":{},"gpu_ns":{},"submissions":{},"dispatches":{},"download_bytes":{},{}}}"#,
                    r[2],
                    r[7],
                    r[15],
                    stats.gpu_ns,
                    stats.submits,
                    stats.dispatches,
                    8 * REPORT * stats.downloads as usize,
                    e.c.basis_stats()
                )?;
            }
        }
    }
    Ok(losses)
}
