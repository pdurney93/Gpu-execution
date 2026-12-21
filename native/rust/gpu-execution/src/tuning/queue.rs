// SPDX-License-Identifier: AGPL-3.0-only
//! Disposable work list, indirect gather, divergent update and CFL-like
//! maximum. The CPU oracle computes the expression independently. Both
//! device schedules execute the same verified IR with odd work counts.
use super::{Family, Trial};
use crate::{
    checked::{take_compiled_path, Binding, CompiledPath, Program},
    Buffer, Device, Result, Target,
};
use execution_ir::{op::*, WORDS};

const OPS: &[[u32; WORDS]] = &[
    [LITERAL, 0, 0, 0],
    [LOAD, 1, 0, 0],
    [TID, 2, 0, 0],
    [SIZE, 3, 1, 0],
    [GT, 4, 1, 0],
    [BRANCH_ZERO, 8, 4, 0],
    [LT, 5, 2, 3],
    [JUMP, 9, 0, 0],
    [GT, 5, 2, 3],
    [BRANCH_ZERO, 23, 5, 0],
    [LOAD, 6, 1, 2],
    [BOUNDS, 6, 2, 0],
    [LOAD, 7, 2, 6],
    [GT, 8, 7, 0],
    [BRANCH_ZERO, 17, 8, 0],
    [ADD, 7, 7, 7],
    [JUMP, 18, 0, 0],
    [NEG, 7, 7, 0],
    [STORE, 7, 3, 2],
    [BRANCH_ZERO, 21, 8, 0],
    [F_ATOMIC_MAX, 7, 4, 0],
    [I_ADD, 2, 2, 1],
    [JUMP, 5, 0, 0],
    [END, 0, 0, 0],
];
static PROGRAM: Program<'static> = Program::new(9, OPS.as_flattened(), &[0.]).calibration_queue();

// Two independent directions use tid / stride and tid % stride.
// Each selects its own parity in an odd-length list. The branch after
// the loop test skips inactive work without touching the output.
const GROUPED_OPS: &[[u32; WORDS]] = &[
    [LITERAL, 0, 0, 0],
    [LOAD, 1, 0, 0],
    [TID, 9, 0, 0],
    [I_DIV, 10, 9, 1],
    [I_MOD, 2, 9, 1],
    [SIZE, 3, 1, 0],
    [LITERAL, 11, 1, 0],
    [GT, 4, 1, 0],
    [BRANCH_ZERO, 11, 4, 0],
    [LT, 5, 2, 3],
    [JUMP, 12, 0, 0],
    [GT, 5, 2, 3],
    [BRANCH_ZERO, 29, 5, 0],
    [I_AND, 12, 2, 11],
    [EQ, 12, 12, 10],
    [BRANCH_ZERO, 27, 12, 0],
    [LOAD, 6, 1, 2],
    [BOUNDS, 6, 2, 0],
    [LOAD, 7, 2, 6],
    [GT, 8, 7, 0],
    [BRANCH_ZERO, 23, 8, 0],
    [ADD, 7, 7, 7],
    [JUMP, 24, 0, 0],
    [NEG, 7, 7, 0],
    [STORE, 7, 3, 2],
    [BRANCH_ZERO, 27, 8, 0],
    [F_ATOMIC_MAX, 7, 4, 0],
    [I_ADD, 2, 2, 1],
    [JUMP, 8, 0, 0],
    [END, 0, 0, 0],
];
static GROUPED: Program<'static> =
    Program::new(13, GROUPED_OPS.as_flattened(), &[0., 1.]).calibration_queue();

pub(super) struct QueueTrial {
    family: Family,
    indices: Buffer<i32>,
    field: Buffer<f64>,
    result: Buffer<f64>,
    peak: Buffer<f64>,
}

impl QueueTrial {
    pub fn new(d: &Device, n: usize, family: Family) -> Result<Self> {
        let mut indices = Vec::with_capacity(n);
        let mut field = Vec::with_capacity(n);
        for i in 0..n {
            indices.push((n - 1 - i) as i32);
            field.push(((i * 43) % 101) as f64 - 50.5);
        }
        Ok(Self {
            family,
            indices: d.upload(&indices)?,
            field: d.upload(&field)?,
            result: d.zeros(n)?,
            peak: d.zeros(1)?,
        })
    }
}

impl Trial for QueueTrial {
    fn clear(&mut self) -> Result<()> {
        self.result.fill(f64::NAN)?;
        self.peak.fill(0.)
    }
    fn run(&mut self, device: &Device) -> Result<()> {
        if device.target() == Target::Cpu {
            let values = self.field.host();
            let mut high = 0f64;
            for (y, &index) in self.result.host_mut().iter_mut().zip(self.indices.host()) {
                let x = values[index as usize];
                *y = if x > 0. { 2. * x } else { -x };
                if x > 0. {
                    high = high.max(*y);
                }
            }
            self.peak.host_mut()[0] = high;
            return Ok(());
        }
        take_compiled_path();
        let expected = device.tuned_queue(self.family, self.field.len(), true);
        let (kernel, directions) = if self.family == Family::WorkQueue {
            (&GROUPED, 2)
        } else {
            (&PROGRAM, 1)
        };
        kernel.execute(
            device,
            directions,
            &mut [
                Binding::Scalar(1.),
                Binding::Input(&self.indices, 1, 1),
                Binding::Input(&self.field, 1, 1),
                Binding::Update(&mut self.result, 1, 1),
                Binding::Update(&mut self.peak, 1, 1),
            ],
        )?;
        let committed = take_compiled_path();
        if let Some((width, _)) = expected {
            let path = if directions == 2 {
                CompiledPath::Queue(width * directions)
            } else {
                CompiledPath::DirectQueue(width)
            };
            if committed != Some(path) {
                return Err("queue calibration did not commit the requested schedule".into());
            }
        }
        Ok(())
    }
    fn bits(&self) -> Result<Vec<u64>> {
        let mut bits = Vec::with_capacity(self.result.len() + 1);
        for value in self.result.read()?.into_iter().chain(self.peak.read()?) {
            if !value.is_finite() {
                return Err("nonfinite work-list result".into());
            }
            bits.push(value.to_bits());
        }
        Ok(bits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_queue_programs_agree_with_the_independent_oracle() -> Result<()> {
        let d = Device::cpu();
        let mut trial = QueueTrial::new(&d, 257, Family::CompiledQueue)?;
        trial.clear()?;
        trial.run(&d)?;
        let expected = trial.bits()?;
        for (kernel, directions) in [(&PROGRAM, 1), (&GROUPED, 2)] {
            trial.clear()?;
            let mut bindings = [
                Binding::Scalar(1.),
                Binding::Input(&trial.indices, 1, 1),
                Binding::Input(&trial.field, 1, 1),
                Binding::Update(&mut trial.result, 1, 1),
                Binding::Update(&mut trial.peak, 1, 1),
            ];
            kernel.execute(&d, directions, &mut bindings)?;
            assert_eq!(trial.bits()?, expected);
        }
        Ok(())
    }
}
