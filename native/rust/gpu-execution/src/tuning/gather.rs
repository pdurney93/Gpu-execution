// SPDX-License-Identifier: AGPL-3.0-only
//! Two indirect three-point differences per row. Time the full verified
//! dispatch, including packing, ownership and the completion check.
use super::Trial;
use crate::{
    checked::{take_compiled_path, Binding, CompiledPath, Program},
    Buffer, Device, Result, Target,
};
use execution_ir::{op::*, WORDS};

const WEIGHTS: [f64; 3] = [0.5, -0.25, 0.125];
const CODE: [[u32; WORDS]; 35] = [
    [TID, 0, 0, 0],
    [LITERAL, 1, 0, 0],
    [LITERAL, 2, 1, 0],
    [LITERAL, 3, 2, 0],
    [LITERAL, 4, 3, 0],
    [LITERAL, 5, 4, 0],
    [LITERAL, 6, 5, 0],
    [LITERAL, 7, 6, 0],
    [LOAD, 8, 1, 0],
    [MOV, 9, 1, 0],
    [MOV, 10, 1, 0],
    [LT, 11, 10, 3],
    [BRANCH_ZERO, 33, 11, 0],
    [MOV, 12, 1, 0],
    [LT, 11, 12, 4],
    [BRANCH_ZERO, 31, 11, 0],
    [I_MUL, 13, 0, 3],
    [I_ADD, 13, 13, 10],
    [I_MUL, 13, 13, 4],
    [I_ADD, 13, 13, 12],
    [LOAD, 14, 0, 13],
    [LOAD, 15, 1, 14],
    [LANE_GET, 16, (5 << 8) | 3, 12],
    [SUB, 17, 15, 8],
    [MUL, 17, 17, 16],
    [BRANCH_ZERO, 28, 10, 0],
    [SUB, 9, 9, 17],
    [JUMP, 29, 0, 0],
    [ADD, 9, 9, 17],
    [I_ADD, 12, 12, 2],
    [JUMP, 14, 0, 0],
    [I_ADD, 10, 10, 2],
    [JUMP, 11, 0, 0],
    [STORE, 9, 2, 0],
    [END, 0, 0, 0],
];
const ARGS: &[f64] = &[0., 1., 2., 3., WEIGHTS[0], WEIGHTS[1], WEIGHTS[2]];
static GENERIC: Program<'static> =
    Program::new(18, CODE.as_flattened(), ARGS).with_structured_shader(false);
static DIRECT: Program<'static> =
    Program::new(18, CODE.as_flattened(), ARGS).with_structured_shader(true);

pub(super) struct Gather {
    neighbors: Buffer<i32>,
    x: Buffer<f64>,
    y: Buffer<f64>,
}

impl Gather {
    pub(super) fn new(device: &Device, n: usize) -> Result<Self> {
        let entries = n.checked_mul(6).ok_or("gather length overflow")?;
        if n == 0 || entries > i32::MAX as usize {
            return Err("invalid gather extent".into());
        }
        let mut indices = Vec::with_capacity(entries);
        let mut x = Vec::with_capacity(n);
        for i in 0..n {
            for distance in [1, 11, 503, 41, 907, 3] {
                indices.push(((i + distance) % n) as i32);
            }
            x.push(((i % 137) * 47 % 137) as f64 - 68.5);
        }
        Ok(Self {
            neighbors: device.upload(&indices)?,
            x: device.upload(&x)?,
            y: device.zeros(n)?,
        })
    }
    fn reference(&mut self) {
        let input = self.x.host();
        let indices = self.neighbors.host().chunks_exact(6);
        for ((result, &center), row) in self.y.host_mut().iter_mut().zip(input).zip(indices) {
            let mut total = 0.;
            for (lane, &weight) in WEIGHTS.iter().enumerate() {
                total += weight * (input[row[lane] as usize] - center);
            }
            for (lane, &weight) in WEIGHTS.iter().enumerate() {
                total -= weight * (input[row[lane + 3] as usize] - center);
            }
            *result = total;
        }
    }
}

impl Trial for Gather {
    fn clear(&mut self) -> Result<()> {
        self.y.fill(f64::NAN)
    }
    fn run(&mut self, device: &Device) -> Result<()> {
        if device.target() == Target::Cpu {
            self.reference();
            return Ok(());
        }
        let n = self.x.len();
        let direct = device.tuned_gather(n, true);
        let program = if direct { &DIRECT } else { &GENERIC };
        take_compiled_path();
        program.execute(
            device,
            n,
            &mut [
                Binding::Input(&self.neighbors, 1, 1),
                Binding::Input(&self.x, 1, 1),
                Binding::Update(&mut self.y, 1, 1),
            ],
        )?;
        if take_compiled_path() != direct.then_some(CompiledPath::DeviceStructured) {
            return Err("gather calibration did not commit the selected path".into());
        }
        Ok(())
    }
    fn bits(&self) -> Result<Vec<u64>> {
        let mut bits = Vec::with_capacity(self.y.len());
        for value in self.y.read()? {
            if !value.is_finite() {
                return Err("nonfinite gather result".into());
            }
            bits.push(value.to_bits());
        }
        Ok(bits)
    }
}
