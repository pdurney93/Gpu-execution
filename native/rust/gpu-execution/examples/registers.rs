// SPDX-License-Identifier: AGPL-3.0-only
//! Measure one register policy in each process. A chain of 256 exact
//! dyadic additions isolates register lifetimes from floating point error.
use execution_ir::{Access, Code, Instruction, Layout};
use gpu_execution::{
    checked::{execute, Binding},
    Device, DeviceStats, Result, Target,
};
use serde_json::{json, Value};
use std::time::Instant;

fn instruction(code: Code, dest: u32, left: u32, right: u32) -> Instruction {
    Instruction {
        code,
        dest,
        left,
        right,
    }
}
fn build(compact: bool) -> Result<(Vec<u32>, u32)> {
    let mut source = vec![
        instruction(Code::TID, 0, 0, 0),
        instruction(Code::LITERAL, 1, 0, 0),
        instruction(Code::LOAD, 2, 0, 0),
    ];
    for r in 3..259 {
        source.push(instruction(Code::ADD, r, r - 1, 1));
    }
    source.push(instruction(Code::STORE, 258, 1, 0));
    source.push(instruction(Code::END, 0, 0, 0));
    let spec = [
        Layout {
            rank: 1,
            width: 1,
            access: Access::Input,
        },
        Layout {
            rank: 1,
            width: 1,
            access: Access::Update,
        },
    ];
    if compact {
        execution_ir::allocate(&source, 259, 1, &spec)
    } else {
        let mut code = vec![];
        for ins in source {
            code.extend(ins.words());
        }
        execution_ir::verify(&code, 259, 1, &spec)?;
        Ok((code, 259))
    }
}

fn metrics(device: &Device, before: DeviceStats, started: Instant) -> Value {
    let after = device.stats();
    json!({"seconds":started.elapsed().as_secs_f64(),
        "peak_bytes":after.peak_bytes,"live_bytes":after.allocated_bytes,
        "allocations":after.allocations-before.allocations,
        "scratch_hits":after.scratch_hits-before.scratch_hits,
        "dispatches":after.dispatches-before.dispatches,
        "synchronizations":after.synchronizations-before.synchronizations,
        "d2h_bytes":after.d2h_bytes-before.d2h_bytes,
        "h2d_bytes":after.h2d_bytes-before.h2d_bytes,
        "d2d_bytes":after.d2d_bytes-before.d2d_bytes})
}

/// A dispatch with an expensive conditional path. The cold call takes
/// that path, and later calls skip it. This isolates the cost of verifying
/// unused instructions. It is not an estimate of model throughput.
fn guarded(target: Target, backend: &str, method: &str) -> Result<()> {
    use gpu_execution::checked::{op::*, Program};
    const ADDS: u32 = 32768;
    const REPEATS: usize = 32;
    let n = 33;
    let start = Instant::now();
    let mut words = [
        [TID, 0, 0, 0],
        [LITERAL, 1, 0, 0],
        [LITERAL, 2, 1, 0],
        [LOAD, 3, 0, 1],
        [LOAD, 4, 1, 0],
        [BRANCH_ZERO, 6 + ADDS, 3, 0],
    ]
    .concat();
    for _ in 0..ADDS {
        words.extend([ADD, 4, 4, 2]);
    }
    words.extend([STORE, 4, 2, 0, END, 0, 0, 0]);
    let literals = [0., 0.125];
    let program = Program::new(5, &words, &literals);
    let prepare = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let device = Device::open(target)?;
    let mut values = Vec::with_capacity(n);
    for i in 0..n {
        values.push(i as f64 / 8.);
    }
    let construction = start.elapsed().as_secs_f64();
    let before = device.stats();
    let start = Instant::now();
    let input = device.upload(&values)?;
    let mut output = device.zeros::<f64>(n)?;
    device.synchronize()?;
    let upload = metrics(&device, before, start);
    let mut phases = vec![];
    for (active, repeats) in [(1., 1), (0., REPEATS)] {
        let before = device.stats();
        let start = Instant::now();
        for _ in 0..repeats {
            let mut args = [
                Binding::Scalar(active),
                Binding::Input(&input, 1, 1),
                Binding::Update(&mut output, 1, 1),
            ];
            if method == "retained" {
                program.execute(&device, n, &mut args)?;
            } else {
                execute(&device, n, 5, &words, &literals, &mut args)?;
            }
        }
        device.synchronize()?;
        let execution = metrics(&device, before, start);
        let before = device.stats();
        let start = Instant::now();
        let actual = output.read()?;
        let download = metrics(&device, before, start);
        for (value, source) in actual.into_iter().zip(&values) {
            assert_eq!(value, source + active * f64::from(ADDS) / 8.);
        }
        phases.push(
            json!({"active":active,"launches":repeats,"execution":execution,"download":download}),
        );
    }
    println!(
        "{}",
        json!({"backend":backend,"method":method,"size":n,"instructions":words.len()/4,
        "prepare_seconds":prepare,"construction_seconds":construction,"upload":upload,
        "cold":phases[0],"warm":phases[1],"verified":2*n})
    );
    Ok(())
}
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let backend = args.next().ok_or("expected cpu or a Vulkan device")?;
    let target = backend.parse::<Target>()?;
    let method = args
        .next()
        .ok_or("expected original, compact, reverify or retained")?;
    let compact = match method.as_str() {
        "original" => false,
        "compact" => true,
        "reverify" | "retained" => return guarded(target, &backend, &method),
        _ => return Err("expected original, compact, reverify or retained".into()),
    };
    let n = 50003;
    let start = Instant::now();
    let (words, regs) = build(compact)?;
    let prepare = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let device = Device::open(target)?;
    let mut values = Vec::with_capacity(n);
    for i in 0..n {
        values.push((i % 23) as f64 / 8.);
    }
    let construction = start.elapsed().as_secs_f64();
    let before = device.stats();
    let start = Instant::now();
    let input = device.upload(&values)?;
    let mut output = device.zeros::<f64>(n)?;
    device.synchronize()?;
    let upload = metrics(&device, before, start);
    let mut samples = vec![];
    for repeats in [1, 3] {
        let before = device.stats();
        let start = Instant::now();
        for _ in 0..repeats {
            execute(
                &device,
                n,
                regs,
                &words,
                &[0.125],
                &mut [
                    Binding::Input(&input, 1, 1),
                    Binding::Update(&mut output, 1, 1),
                ],
            )?;
        }
        device.synchronize()?;
        samples.push(metrics(&device, before, start));
    }
    let before = device.stats();
    let start = Instant::now();
    let actual = output.read()?;
    let download = metrics(&device, before, start);
    for (value, source) in actual.into_iter().zip(values) {
        assert_eq!(value, source + 32.);
    }
    println!(
        "{}",
        json!({"backend":backend,"method":method,"size":n,"registers":regs,"verified":n,
        "prepare_seconds":prepare,"construction_seconds":construction,
        "upload":upload,"cold":samples[0],"warm_three":samples[1],"download":download})
    );
    Ok(())
}
