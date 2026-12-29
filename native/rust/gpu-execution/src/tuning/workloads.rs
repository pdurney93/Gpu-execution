// SPDX-License-Identifier: AGPL-3.0-only
//! Resident, disposable inputs with exactly representable results. Use
//! the same generated entry points, index checks and reduction passes as
//! applications. No model data or Python dependency is needed.
use super::{Family, Precision, Size, Workload};
use crate::{
    kernel,
    reduction::{Reduce, Reducible},
    Buffer, Device, Result,
};

#[derive(Clone, Copy)]
pub(super) struct Case {
    pub key: Workload,
    pub shape: [usize; 3],
    pub count: usize,
    pub workers: usize,
    pub bytes: u64,
    pub flops: u64,
}

impl Case {
    pub fn new(family: Family, precision: Precision, scale: usize) -> Self {
        use Family::*;
        let (rank, shape) = match family {
            SumTail | PairTail => (1, [1, 1, 127]),
            // Keep the six register rows inside one 32 MiB window.
            Checked if scale == 2 => (1, [1, 1, 524_287]),
            _ if scale == 4 => (
                1,
                [
                    1,
                    1,
                    if matches!(family, Graph | Elementwise | Readback) {
                        1
                    } else {
                        31
                    },
                ],
            ),
            Stencil2d => (
                2,
                [[1, 97, 103], [1, 313, 321], [1, 997, 1003], [1, 3163, 3167]][scale],
            ),
            Stencil3d => (
                3,
                [[17, 23, 27], [41, 47, 53], [97, 101, 103], [211, 217, 219]][scale],
            ),
            _ => (
                1,
                [1, 1, [10_003usize, 100_003, 1_000_003, 10_000_003][scale]],
            ),
        };
        let count: usize = shape.into_iter().product();
        let workers = match family {
            Reduction | SumTail | PairTail => count.div_ceil(32),
            Atomic => count.div_ceil(3),
            _ => count,
        };
        let key = Workload {
            family,
            precision,
            rank,
            size: Size::of(workers),
            kernel: None,
        };
        // Useful data traffic, not bus transactions. Ignore cache effects.
        let size = if matches!(precision, Precision::F64 | Precision::Mixed) {
            8
        } else {
            4
        };
        let (values, indices, ops) = match family {
            Elementwise => (2, 0, 2),
            Stencil2d => (6, 0, 5),
            Stencil3d => (8, 0, 7),
            GatherScatter => (2, 1, 0),
            Irregular => (4, 1, 3),
            Sparse => (4, 1, 2),
            Matvec => (5, 1, 4),
            Nonlinear => (2, 0, 0), // data-dependent
            Iterative => (3, 0, 2),
            Checked => (3, 0, 3),
            StructuredGather => (8, 6, 18),
            OrderedFold => (2, 0, 2),
            CompiledQueue | WorkQueue => (2, 1, 0),
            Atomic => (3, 1, 1),
            Reduction | SumTail => (1, 0, 1),
            PairTail => (2, 0, 2),
            Graph => (2 * LOOP_STEPS as u64, 0, 0),
            Readback => (1, 1, 0),
        };
        let mut bytes = count as u64 * (size * values + 4 * indices);
        let mut flops = count as u64 * ops;
        if precision == Precision::Mixed {
            bytes = count as u64 * 12;
        }
        if precision == Precision::Integer {
            flops = 0;
        }
        if matches!(family, SumTail | PairTail) {
            // Include the reset, accumulator load and output store.
            bytes += if family == SumTail {
                3 * size
            } else {
                6 * size
            };
        }
        if family == Reduction {
            bytes += workers as u64 * size;
            flops -= workers as u64;
        }
        Self {
            key,
            shape,
            count,
            workers,
            bytes,
            flops,
        }
    }
    pub fn fits(self, hardware: &super::Hardware) -> bool {
        let width = if matches!(self.key.precision, Precision::F64 | Precision::Mixed) {
            8
        } else {
            4
        };
        let bytes = self.count as u64 * width;
        let largest = match self.key.family {
            Family::Checked => 6 * bytes,
            Family::StructuredGather => 7 * bytes + 64,
            Family::OrderedFold => 2 * bytes + 64,
            Family::CompiledQueue | Family::WorkQueue => 2 * bytes + 64,
            _ => bytes,
        };
        largest <= hardware.max_allocation_bytes
            && hardware
                .device_local_heap_bytes
                .is_none_or(|limit| bytes <= limit / 16)
    }
    pub fn checked_loop(self, d: &Device) -> Result<Box<dyn Sample>> {
        if self.key.family != Family::Checked {
            return Err("expected a checked calibration case".into());
        }
        let mut sample = CheckedFields::new(d, self.count)?;
        sample.iterative = true;
        Ok(Box::new(sample))
    }

    pub fn create(self, d: &Device) -> Result<Box<dyn Sample>> {
        if matches!(self.key.family, Family::CompiledQueue | Family::WorkQueue) {
            return Ok(Box::new(super::queue::QueueTrial::new(
                d,
                self.count,
                self.key.family,
            )?));
        }
        if self.key.family == Family::OrderedFold {
            return Ok(Box::new(super::ordered::Fold::new(d, self.count)?));
        }
        if self.key.family == Family::StructuredGather {
            return Ok(Box::new(super::gather::Gather::new(d, self.count)?));
        }
        if self.key.family == Family::Checked {
            return Ok(Box::new(CheckedFields::new(d, self.count)?));
        }
        if self.key.family == Family::Readback {
            return match self.key.precision {
                Precision::F32 => Ok(Box::new(ScalarReads::new(d, -7.5f32, Precision::F32)?)),
                Precision::F64 => Ok(Box::new(ScalarReads::new(
                    d,
                    -7.5f64 + 1e-12,
                    Precision::F64,
                )?)),
                _ => Err("expected a floating-point readback value".into()),
            };
        }
        match self.key.precision {
            Precision::F32 => Ok(Box::new(single::Fields::new(d, self)?)),
            Precision::F64 => Ok(Box::new(double::Fields::new(d, self)?)),
            Precision::Mixed => Ok(Box::new(Mixed::new(d, self.count)?)),
            Precision::Integer if self.key.family == Family::Graph => {
                Ok(Box::new(Loop::new(d, self.count)?))
            }
            Precision::Integer => Ok(Box::new(Indices::new(d, self.count)?)),
        }
    }
}

use super::Trial as Sample;

// Use the actual checked evaluator, including input snapshots, branch
// divergence, ownership checks, staged publication and completion reads.
// A reversed gather has a non-divisible tail and an odd midpoint.
struct CheckedFields {
    iterative: bool,
    input: Buffer<f64>,
    output: Buffer<f64>,
}

impl CheckedFields {
    fn new(d: &Device, n: usize) -> Result<Self> {
        let mut values = Vec::with_capacity(n);
        for i in 0..n {
            values.push(f64::from(input(i)) + 1.0 / 4_294_967_296.);
        }
        Ok(Self {
            iterative: false,
            input: d.upload(&values)?,
            output: d.zeros(n)?,
        })
    }
}
impl Sample for CheckedFields {
    fn clear(&mut self) -> Result<()> {
        self.output.fill(f64::NAN)
    }
    fn run(&mut self, d: &Device) -> Result<()> {
        use crate::checked::{op::*, Binding, Program};
        // x[i] + 0.5 * abs(x[n-1-i] - x[i]), with distinct control paths.
        const CODE: &[[u32; execution_ir::WORDS]] = &[
            [TID, 0, 0, 0],
            [SIZE, 1, 0, 0],
            [LITERAL, 2, 0, 0],
            [I_SUB, 1, 1, 2],
            [I_SUB, 1, 1, 0],
            [LOAD, 2, 0, 1],
            [LOAD, 3, 0, 0],
            [GT, 4, 2, 3],
            [BRANCH_ZERO, 11, 4, 0],
            [SUB, 2, 2, 3],
            [JUMP, 12, 0, 0],
            [SUB, 2, 3, 2],
            [LITERAL, 4, 1, 0],
            [MUL, 2, 2, 4],
            [ADD, 2, 3, 2],
            [STORE, 2, 1, 0],
            [END, 0, 0, 0],
        ];
        static PROGRAM: Program<'static> = Program::new(5, CODE.as_flattened(), &[1., 0.5]);
        // Confirm a winning width with unequal loop trip counts. This
        // uses the same evaluator and bindings, but spends more time in
        // arithmetic and divergent control flow than in the initial gather.
        // After k iterations the answer is b + abs(a-b) / 2^k.
        const LOOP: &[[u32; execution_ir::WORDS]] = &[
            [TID, 0, 0, 0],
            [SIZE, 1, 0, 0],
            [LITERAL, 2, 0, 0],
            [I_SUB, 1, 1, 2],
            [I_SUB, 1, 1, 0],
            [LOAD, 3, 0, 0],
            [LOAD, 1, 0, 1],
            [GT, 4, 3, 1],
            [BRANCH_ZERO, 11, 4, 0],
            [LITERAL, 4, 1, 0],
            [JUMP, 12, 0, 0],
            [LITERAL, 4, 2, 0],
            [SUB, 3, 3, 1],
            [ABS, 3, 3, 0],
            [LITERAL, 2, 3, 0],
            [MUL, 3, 3, 2],
            [ADD, 3, 1, 3],
            [LITERAL, 2, 0, 0],
            [I_SUB, 4, 4, 2],
            [BRANCH_ZERO, 21, 4, 0],
            [JUMP, 12, 0, 0],
            [STORE, 3, 1, 0],
            [END, 0, 0, 0],
        ];
        static ITERATIVE: Program<'static> =
            Program::new(5, LOOP.as_flattened(), &[1., 16., 8., 0.5]);
        let program = if self.iterative { &ITERATIVE } else { &PROGRAM };
        program.execute(
            d,
            self.input.len(),
            &mut [
                Binding::Input(&self.input, 1, 1),
                Binding::Update(&mut self.output, 1, 1),
            ],
        )
    }
    fn bits(&self) -> Result<Vec<u64>> {
        let mut bits = Vec::with_capacity(self.output.len());
        for value in self.output.read()? {
            if !value.is_finite() {
                return Err("nonfinite checked result".into());
            }
            bits.push(value.to_bits());
        }
        Ok(bits)
    }
}

#[cfg(test)]
#[test]
fn checked_loop_matches_both_trip_counts() -> Result<()> {
    check_loop(&Device::cpu())
}

#[cfg(test)]
#[test]
#[ignore = "requires an explicit accelerator"]
fn checked_loop_on_device() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    check_loop(&Device::open(target)?)
}

#[cfg(test)]
fn check_loop(d: &Device) -> Result<()> {
    let n = 259;
    let mut sample = CheckedFields::new(d, n)?;
    sample.iterative = true;
    sample.clear()?;
    sample.run(d)?;
    let values = sample.input.read()?;
    for (i, bits) in sample.bits()?.into_iter().enumerate() {
        let (a, b) = (values[i], values[n - 1 - i]);
        let divisor = if a > b { 65536. } else { 256. };
        assert_eq!(bits, (b + (a - b).abs() / divisor).to_bits());
    }
    Ok(())
}

struct ScalarReads<T: crate::Element> {
    flag: Buffer<i32>,
    value: Buffer<T>,
    precision: Precision,
    observed: Option<(i32, u64)>,
}
impl<T: crate::Element> ScalarReads<T> {
    fn new(d: &Device, value: T, precision: Precision) -> Result<Self> {
        Ok(Self {
            flag: d.upload(&[17])?,
            value: d.upload(&[value])?,
            precision,
            observed: None,
        })
    }
}
impl<T: crate::Element + Into<f64>> Sample for ScalarReads<T> {
    fn clear(&mut self) -> Result<()> {
        self.observed = None;
        Ok(())
    }
    fn run(&mut self, d: &Device) -> Result<()> {
        let (flag, value) = if d.pair_scalar_reads(self.precision) {
            self.flag.read_scalar_pair(&self.value)?
        } else {
            (self.flag.read()?[0], self.value.read()?[0])
        };
        let value = value.into();
        let output = (flag, value.to_bits());
        if !value.is_finite() || self.observed.is_some_and(|prior| prior != output) {
            return Err("invalid or inconsistent scalar readback".into());
        }
        self.observed = Some(output);
        Ok(())
    }
    fn bits(&self) -> Result<Vec<u64>> {
        let (flag, value) = self.observed.ok_or("missing scalar readback")?;
        Ok(vec![integer_bits(flag), value])
    }
}

fn index(i: usize) -> i32 {
    (i % 251) as i32 - 125
}
fn input(i: usize) -> f32 {
    index(i) as f32 * 0.015625
}

macro_rules! fields {
    ($module:ident, $ty:ident, $zero:literal, $eighth:literal, $half:literal,
     $one:literal, $three_halves:literal) => {
        mod $module {
            use super::*;
            #[kernel]
            fn affine(i: usize, x: &[$ty], out: &mut [$ty]) {
                out[i] = x[i] * 0.5 + 0.25;
            }
            #[kernel]
            fn plane(y: usize, x: usize, a: &[$ty], out: &mut [$ty], width: i32) {
                let w = width as usize;
                let i = y * w + x;
                let mut value = a[i];
                if y > 0usize && i + w < a.len() && x > 0usize && x + 1usize < w {
                    value = (a[i - w] + a[i + w] + a[i - 1usize] + a[i + 1usize]) * 0.25 - a[i];
                }
                out[i] = value;
            }
            #[kernel]
            fn volume(
                z: usize,
                y: usize,
                x: usize,
                a: &[$ty],
                out: &mut [$ty],
                height: i32,
                width: i32,
            ) {
                let h = height as usize;
                let w = width as usize;
                let s = h * w;
                let i = z * s + y * w + x;
                let mut value = a[i];
                if x > 0usize
                    && x + 1usize < w
                    && y > 0usize
                    && y + 1usize < h
                    && z > 0usize
                    && i + s < a.len()
                {
                    value =
                        a[i - w] + a[i + w] + a[i - 1usize] + a[i + 1usize] + a[i - s] + a[i + s]
                            - a[i] * 6.0;
                }
                out[i] = value;
            }
            #[kernel]
            #[launch_family(GatherScatter)]
            fn gather(i: usize, a: &[$ty], ids: &[i32], out: &mut [$ty]) {
                out[i] = a[ids[i] as usize];
            }
            #[kernel]
            #[launch_family(Irregular)]
            fn irregular(i: usize, a: &[$ty], ids: &[i32], out: &mut [$ty]) {
                let k = ids[i] as usize;
                out[i] = (a[k] + a[(k + 1usize) % a.len()]) * 0.5 - a[i];
            }
            #[kernel]
            #[launch_family(Sparse)]
            fn sparse(i: usize, a: &[$ty], weights: &[$ty], ids: &[i32], out: &mut [$ty]) {
                let k = ids[i] as usize;
                out[i] = a[i] + a[k] * weights[i];
            }
            #[kernel]
            #[launch_family(Matvec)]
            fn product(i: usize, a: &[$ty], weights: &[$ty], ids: &[i32], out: &mut [$ty]) {
                let k = ids[i] as usize;
                out[i] = a[i] * weights[i] + (a[k] + a[(k + 1usize) % a.len()]) * 0.25;
            }
            #[kernel]
            #[launch_family(Iterative)]
            fn axpy(i: usize, a: &[$ty], b: &[$ty], out: &mut [$ty], alpha: $ty) {
                out[i] = a[i] + b[i] * alpha;
            }
            // Use literals of the same precision as the array. Casting
            // f32 constants makes the f64 launch a mixed-precision key.
            #[kernel]
            #[launch_family(Nonlinear)]
            fn piecewise(i: usize, a: &[$ty], out: &mut [$ty]) {
                let v = a[i];
                let mut z = v * v;
                if v < $zero {
                    z = v * z;
                    if v < -$one {
                        z += $eighth;
                    }
                } else if v > $three_halves {
                    z = $half;
                } else if v > $half {
                    z -= v;
                } else if v > $eighth {
                    z += v;
                } else if v == $zero {
                    z = $one;
                }
                out[i] = z;
            }
            #[kernel]
            fn accumulate(
                i: usize,
                a: &[$ty],
                ids: &[i32],
                #[group_rows(ids, None, false, false)] out: &mut [$ty],
            ) {
                out[ids[i] as usize] += a[i];
            }
            pub(super) struct Fields {
                spec: Case,
                x: Buffer<$ty>,
                y: Option<Buffer<$ty>>,
                ids: Option<Buffer<i32>>,
                out: Buffer<$ty>,
                second: Option<Buffer<$ty>>,
            }
            impl Fields {
                pub(super) fn new(d: &Device, spec: Case) -> Result<Self> {
                    use Family::*;
                    let n = spec.count;
                    let mut data = Vec::with_capacity(n);
                    for i in 0..n {
                        data.push(input(i) as $ty);
                    }
                    // Force a rounding-sensitive partial sum on both trees.
                    if matches!(spec.key.family, SumTail | PairTail) {
                        data[0] = 1e18 as $ty;
                        data[8] = -1e18 as $ty;
                    }
                    let x = d.upload(&data)?;
                    let y = if matches!(spec.key.family, Matvec | Sparse | Iterative | PairTail) {
                        data.reverse();
                        Some(d.upload(&data)?)
                    } else {
                        None
                    };
                    let ids = match spec.key.family {
                        GatherScatter | Irregular | Sparse | Matvec | Atomic => {
                            let mut indices = Vec::with_capacity(n);
                            for i in 0..n {
                                indices.push(if spec.key.family == Atomic {
                                    (i / 3) as i32
                                } else {
                                    ((i * 17 + 3) % n) as i32
                                });
                            }
                            Some(d.upload(&indices)?)
                        }
                        _ => None,
                    };
                    Ok(Self {
                        spec,
                        x,
                        y,
                        ids,
                        out: d.zeros(if matches!(spec.key.family, SumTail | PairTail) {
                            1
                        } else {
                            spec.workers
                        })?,
                        second: if spec.key.family == PairTail {
                            Some(d.zeros(1)?)
                        } else {
                            None
                        },
                    })
                }
            }
            impl Sample for Fields {
                fn clear(&mut self) -> Result<()> {
                    self.out.fill(if self.spec.key.family == Family::Atomic {
                        0.0
                    } else {
                        $ty::NAN
                    })
                }
                fn run(&mut self, d: &Device) -> Result<()> {
                    use Family::*;
                    let n = self.spec.count;
                    let [_, h, w] = self.spec.shape;
                    let y = self.y.as_ref().ok_or("missing weights");
                    let ids = self.ids.as_ref().ok_or("missing connectivity");
                    let x = &self.x;
                    let out = &mut self.out;
                    match self.spec.key.family {
                        Graph | Readback | Checked | StructuredGather | OrderedFold | CompiledQueue
                        | WorkQueue => Err("unexpected array workload".into()),
                        Elementwise => affine(d, n, x, out),
                        Stencil2d => plane(d, [h, w], x, out, w as i32),
                        Stencil3d => volume(d, self.spec.shape, x, out, h as i32, w as i32),
                        GatherScatter => gather(d, n, x, ids?, out),
                        Irregular => irregular(d, n, x, ids?, out),
                        Sparse => sparse(d, n, x, y?, ids?, out),
                        Matvec => product(d, n, x, y?, ids?, out),
                        Iterative => axpy(d, n, x, y?, out, 0.375),
                        Nonlinear => piecewise(d, n, x, out),
                        SumTail => {
                            out.fill(1.25)?;
                            x.reduce_into(out, Reduce::Sum)
                        }
                        PairTail => {
                            let b = self.second.as_mut().ok_or("missing paired accumulator")?;
                            out.fill(1.25)?;
                            b.fill(-2.5)?;
                            x.sum_pair(y?, out, b)
                        }
                        Reduction => <$ty as Reducible>::pass(x, out, Reduce::Sum, None),
                        Atomic => accumulate(d, n, x, ids?, out),
                    }
                }
                fn bits(&self) -> Result<Vec<u64>> {
                    let mut values = self.out.read()?;
                    if let Some(second) = &self.second {
                        values.extend(second.read()?);
                    }
                    let mut result = Vec::with_capacity(values.len());
                    for v in values {
                        if !v.is_finite() {
                            return Err("non-finite calibration output".into());
                        }
                        result.push(v.to_bits() as u64);
                    }
                    Ok(result)
                }
            }
        }
    };
}
fields!(single, f32, 0.0f32, 0.125f32, 0.5f32, 1.0f32, 1.5f32);
fields!(double, f64, 0.0f64, 0.125f64, 0.5f64, 1.0f64, 1.5f64);

#[kernel]
fn promote(i: usize, x: &[f32], out: &mut [f64]) {
    out[i] = (x[i] as f64) * 0.5 + 0.25;
}
struct Mixed {
    x: Buffer<f32>,
    out: Buffer<f64>,
}
impl Mixed {
    fn new(d: &Device, n: usize) -> Result<Self> {
        Ok(Self {
            x: d.upload(&(0..n).map(input).collect::<Vec<_>>())?,
            out: d.zeros(n)?,
        })
    }
}
impl Sample for Mixed {
    fn clear(&mut self) -> Result<()> {
        self.out.fill(f64::NAN)
    }
    fn run(&mut self, d: &Device) -> Result<()> {
        promote(d, self.x.len(), &self.x, &mut self.out)
    }
    fn bits(&self) -> Result<Vec<u64>> {
        let data = self.out.read()?;
        for v in &data {
            if !v.is_finite() {
                return Err("non-finite mixed output".into());
            }
        }
        Ok(data.into_iter().map(f64::to_bits).collect())
    }
}

#[kernel]
fn offset(i: usize, x: &[i32], out: &mut [i32]) {
    out[i] = x[i] * 3i32 + 17i32;
}
struct Indices {
    x: Buffer<i32>,
    out: Buffer<i32>,
}
impl Indices {
    fn new(d: &Device, n: usize) -> Result<Self> {
        Ok(Self {
            x: d.upload(&(0..n).map(index).collect::<Vec<_>>())?,
            out: d.zeros(n)?,
        })
    }
}
fn integer_bits(x: i32) -> u64 {
    x as u64
}
impl Sample for Indices {
    fn clear(&mut self) -> Result<()> {
        self.out.fill(i32::MIN)
    }
    fn run(&mut self, d: &Device) -> Result<()> {
        offset(d, self.x.len(), &self.x, &mut self.out)
    }
    fn bits(&self) -> Result<Vec<u64>> {
        Ok(self.out.read()?.into_iter().map(integer_bits).collect())
    }
}

// Use an odd number of iterations so the last batch crosses convergence.
// All remaining indirect bodies must do zero work.
const LOOP_STEPS: i32 = 37;
#[kernel]
fn advance(i: usize, values: &mut [i32], delta: i32) {
    values[i] += delta;
}

struct Loop {
    remaining: Buffer<i32>,
    values: Buffer<i32>,
    plan: Option<crate::IndirectPlan>,
}
impl Loop {
    fn new(d: &Device, n: usize) -> Result<Self> {
        let plan = if d.target() == crate::Target::Cpu {
            None
        } else {
            Some(d.indirect_plan(&[n, 1])?)
        };
        Ok(Self {
            remaining: d.zeros(1)?,
            values: d.zeros(n)?,
            plan,
        })
    }
}
impl Sample for Loop {
    fn clear(&mut self) -> Result<()> {
        self.remaining.fill(LOOP_STEPS)?;
        self.values.fill(0)
    }
    fn run(&mut self, d: &Device) -> Result<()> {
        let n = self.values.len();
        let Some(plan) = &mut self.plan else {
            for _ in 0..LOOP_STEPS {
                advance(d, n, &mut self.values, 1)?;
                advance(d, 1, &mut self.remaining, -1)?;
            }
            return Ok(());
        };
        let batch = d.indirect_batch(n);
        for _ in 0..(LOOP_STEPS as usize).div_ceil(batch) {
            for _ in 0..batch {
                let (take, _) = plan.update(&self.remaining)?;
                advance(take, n, &mut self.values, 1)?;
                advance(take, 1, &mut self.remaining, -1)?;
            }
            if self.remaining.read()?[0] == 0 {
                return Ok(());
            }
        }
        Err("conditional loop failed to terminate within its iteration budget".into())
    }
    fn bits(&self) -> Result<Vec<u64>> {
        let mut values = self.values.read()?;
        values.push(self.remaining.read()?[0]);
        Ok(values.into_iter().map(integer_bits).collect())
    }
}
