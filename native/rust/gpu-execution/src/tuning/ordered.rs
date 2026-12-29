// SPDX-License-Identifier: AGPL-3.0-only
//! One store and an ordered FP64 sum per 256-element slice. Exercise
//! real checked lowering, validation, and subsequent direct replay.
use super::Trial;
use crate::{
    checked::{take_compiled_path, Binding, CompiledPath, Program},
    Buffer, Device, Result, Target,
};
use execution_ir::{op::*, WORDS};

const CODE: [[u32; WORDS]; 26] = [
    [TID, 0, 0, 0],
    [LITERAL, 1, 0, 0],
    [I_MUL, 2, 0, 1],
    [I_ADD, 3, 2, 1],
    [SIZE, 4, 0, 0],
    [MIN, 3, 3, 4],
    [LITERAL, 4, 1, 0],
    [LITERAL, 5, 2, 0],
    [LITERAL, 6, 1, 0],
    [GT, 7, 5, 4],
    [BRANCH_ZERO, 13, 7, 0],
    [LT, 8, 2, 3],
    [JUMP, 14, 0, 0],
    [GT, 8, 2, 3],
    [BRANCH_ZERO, 24, 8, 0],
    [MOV, 8, 2, 0],
    [BOUNDS, 8, 0, 0],
    [LOAD, 9, 0, 8],
    [SUB, 10, 4, 9],
    [STORE, 10, 1, 8],
    [ADD, 10, 6, 9],
    [MOV, 6, 10, 0],
    [I_ADD, 2, 2, 5],
    [JUMP, 10, 0, 0],
    [STORE, 6, 2, 0],
    [END, 0, 0, 0],
];

pub(super) struct Fold {
    input: Buffer<f64>,
    output: Buffer<f64>,
    sums: Buffer<f64>,
    program: Program<'static>,
}

impl Fold {
    pub(super) fn new(device: &Device, n: usize) -> Result<Self> {
        // Cancellation makes a different fold order observable even if
        // the two runs have identical coverage and store counts.
        let mut values = Vec::with_capacity(n);
        for i in 0..n {
            values.push([1.0e18, 1., -1.0e18, 2.][i % 4]);
        }
        Ok(Self {
            input: device.upload(&values)?,
            output: device.zeros(n)?,
            sums: device.zeros(n.div_ceil(256))?,
            program: Program::new(11, CODE.as_flattened(), &[256., 0., 1.])
                .with_structured_shader(true),
        })
    }
}
impl Trial for Fold {
    fn clear(&mut self) -> Result<()> {
        self.output.fill(f64::NAN)?;
        self.sums.fill(f64::NAN)
    }

    fn run(&mut self, device: &Device) -> Result<()> {
        if device.target() == Target::Cpu {
            let output = self.output.host_mut();
            let sums = self.sums.host_mut();
            for (row, input) in self.input.host().chunks(256).enumerate() {
                let mut total = 0.;
                for (pos, &v) in input.iter().enumerate() {
                    output[row * 256 + pos] = 0. - v;
                    total += v;
                }
                sums[row] = total;
            }
            return Ok(());
        }
        take_compiled_path();
        self.program.execute(
            device,
            self.sums.len(),
            &mut [
                Binding::Input(&self.input, 1, 1),
                Binding::Update(&mut self.output, 1, 1),
                Binding::Update(&mut self.sums, 1, 1),
            ],
        )?;
        if take_compiled_path() != Some(CompiledPath::DeviceStructured) {
            return Err("ordered fold calibration did not commit a compiled dispatch".into());
        }
        Ok(())
    }

    fn bits(&self) -> Result<Vec<u64>> {
        let mut bits = Vec::with_capacity(self.output.len() + self.sums.len());
        for value in self.output.read()?.into_iter().chain(self.sums.read()?) {
            if !value.is_finite() {
                return Err("nonfinite ordered fold result".into());
            }
            bits.push(value.to_bits());
        }
        Ok(bits)
    }
}
