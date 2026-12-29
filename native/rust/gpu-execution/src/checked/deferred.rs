// SPDX-License-Identifier: AGPL-3.0-only
//! Completion reports for private graph transactions. A trial is never a
//! proof for direct execution. Only scratch outputs can be bound as writers.
use super::*;
use std::{cell::RefCell, rc::Rc};

struct Check {
    first: usize,
    size: usize,
    workers: usize,
    packet: bool,
}

struct Pending {
    data: Buffer<i32>,
    checks: Vec<Check>,
    cursor: usize,
}

#[derive(Clone)]
pub(super) struct Reports(Rc<RefCell<Pending>>);

impl Reports {
    pub(super) fn save(&self, report: &Buffer<i32>, workers: usize, packet: bool) -> Result<()> {
        let mut pending = self.0.borrow_mut();
        let first = pending.cursor;
        let size = report.len();
        pending.data.copy_from(report, first, 0, size)?;
        pending.cursor += size;
        pending.checks.push(Check {
            first,
            size,
            workers,
            packet,
        });
        expansion::note("deferred_report");
        Ok(())
    }
}

/// Internal graph API. All trial values must stay private until finish
/// succeeds. A declined or failed trial is discarded in its entirety.
#[must_use]
pub struct CompletionSet {
    device: Device,
    reports: Reports,
    remaining: usize,
    valid: bool,
}

impl CompletionSet {
    pub fn new(device: &Device, capacity: usize) -> Result<Self> {
        if !(1..=32).contains(&capacity) || device.accelerator().is_none() || device.1.is_some() {
            return Err("invalid checked report batch".into());
        }
        // At most 64 completion counters, an error and a packet width.
        let pending = Pending {
            data: device.scratch::<i32>(capacity * 66, 0)?,
            checks: Vec::with_capacity(capacity),
            cursor: 0,
        };
        Ok(Self {
            device: device.clone(),
            reports: Reports(Rc::new(RefCell::new(pending))),
            remaining: capacity,
            valid: true,
        })
    }

    pub fn submit(
        &mut self,
        program: &Program<'_>,
        n: usize,
        bindings: &mut [Binding<'_>],
        aliases: &[(usize, usize)],
    ) -> Result<bool> {
        if !self.valid || self.remaining == 0 || n == 0 {
            self.valid = false;
            return Ok(false);
        }
        self.remaining -= 1;
        self.valid = false;
        crate::launch_size(&[n])?;
        for binding in bindings.iter() {
            let private = match binding {
                Binding::Update(x, ..) => x.scratch_writer(),
                Binding::Atomic(x, _) => x.recycle,
                Binding::AtomicBits(x, _) => x.recycle,
                Binding::SharedUpdate(..) | Binding::Resource(_) => false,
                _ => true,
            };
            if !private {
                return Ok(false);
            }
        }
        let device = &self.device;
        let verified = program.verify(bindings)?;
        let Some(plan) = program.structured(verified) else {
            return Ok(false);
        };
        let mode = program.structured_shader.resolve(device, n)?;
        if verified.spatial
            || !verified.formats.is_empty()
            || verified.queue.is_some()
            || (!aliases.is_empty() && !plan.allows_aliases())
            || !plan.enabled(mode)
            || !plan.supports(device, n, program.window_registers.max(program.registers))
        {
            return Ok(false);
        }
        for &(input, output) in aliases {
            if !matches!(bindings.get(input), Some(Binding::Alias(..)))
                || !matches!(bindings.get(output), Some(Binding::Update(..)))
                || verified.folds[input].is_some()
                || verified.folds[output].is_some()
            {
                return Ok(false);
            }
        }
        let status = attempt(
            program,
            device,
            n,
            bindings,
            aliases,
            &[],
            buffer_limit(device),
            Schedule::Structured(None, Some(self.reports.clone())),
        )?;
        self.valid = status == 0;
        Ok(self.valid)
    }

    pub fn finish(self) -> Result<bool> {
        if !self.valid {
            return Ok(false);
        }
        let pending = self.reports.0.borrow();
        if pending.checks.is_empty() {
            return Ok(true);
        }
        let data = pending.data.read()?;
        for check in &pending.checks {
            let status = &data[check.first..check.first + check.size];
            if status[0] != 0 {
                return Ok(false);
            }
            if check.packet {
                let mut total = 0i64;
                for &count in &status[2..] {
                    if count < 0 {
                        return Err("invalid packet completion count".into());
                    }
                    total += i64::from(count);
                }
                if total != check.workers as i64 {
                    return Err("incomplete deferred packet".into());
                }
            } else {
                let counters = status.len() - 1;
                for (i, &done) in status[1..].iter().enumerate() {
                    if done as usize
                        != check.workers / counters + usize::from(i < check.workers % counters)
                    {
                        return Err("incomplete deferred dispatch".into());
                    }
                }
            }
        }
        Ok(true)
    }
}
