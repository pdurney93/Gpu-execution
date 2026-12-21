// SPDX-License-Identifier: AGPL-3.0-only
//! Large control-flow programs would overwhelm the optimizer as a single
//! Rust function. Split them into bounded regions. Forward edges within a
//! region are ordinary labelled breaks. Only loops, region boundaries and
//! a suspended worker need to select an entry at runtime.
use super::cpu::{instruction, record, record_len};
use execution_ir::{floating_atomic, op::*, WORDS};
use std::fmt::Write;

const WIDTH: usize = 384;
const MAX_LABELS: usize = 48;
const PARAMS: &str = "(w:&mut gpu_execution::checked::CpuWorker<'_>,r:&mut [f64])->i32";

// Negative is private to the region dispatcher. All nonnegative statuses
// have the same meaning as in a regular checked CPU callback.
fn transfer(out: &mut String, pc: usize, to: usize, limit: usize) {
    if to > pc && to < limit {
        writeln!(out, "break 'pc{to};").unwrap();
    } else {
        writeln!(out, "r[0]={to}f64;return -1;").unwrap();
    }
}

pub(super) fn render(
    ops: &[[u32; WORDS]],
    registers: u32,
    constants: &[f64],
    leaders: &[bool],
) -> (String, &'static str) {
    let mut out = String::new();
    let mut dispatch = String::from("loop {let status=match r[0] as usize {\n");
    let mut start = 0;
    while start < ops.len() {
        let mut points = vec![start];
        let mut limit = (start + WIDTH).min(ops.len());
        for (pc, &leader) in leaders.iter().enumerate().take(limit).skip(start + 1) {
            if leader {
                if points.len() == MAX_LABELS {
                    limit = pc;
                    break;
                }
                points.push(pc);
            }
        }
        writeln!(dispatch, "{start}..{limit}=>region_{start}(w,r),").unwrap();
        writeln!(
            out,
            "#[allow(unreachable_code,unused_labels,clippy::all)] #[inline(never)]
            fn region_{start}{PARAMS} {{ assert!(r.len()>{registers});"
        )
        .unwrap();
        for &entry in points[1..].iter().rev() {
            writeln!(out, "'pc{entry}:{{").unwrap();
        }
        writeln!(out, "match r[0] as u32 {{ {start}=>{{}},").unwrap();
        for &entry in &points[1..] {
            writeln!(out, "{entry}=>break 'pc{entry},").unwrap();
        }
        // A tick can stop inside a block. Reenter at the next verified
        // branch target. The original instruction and reduction budgets
        // still apply, including on the last tick.
        out.push_str("pc=>match w.reenter(r,pc){Ok(next)=>{r[0]=next as f64;return -1;},Err(e)=>return e},}\n");
        points.push(limit);
        for pair in points.windows(2) {
            let (mut pc, end) = (pair[0], pair[1]);
            if pc != start {
                out.push_str("}\n");
            }
            // A packet can fill before the next instruction boundary.
            // As for small blocks, defer the entire block to resume in
            // that case. Preserve the exact packet and tick ordering.
            let mut packets = 0;
            for inst in &ops[pc..end] {
                packets += usize::from(floating_atomic(inst[0]));
            }
            writeln!(
                out,
                "if !w.reserve({},{packets}){{return w.resume(r,{pc});}}",
                end - pc
            )
            .unwrap();
            while pc < end {
                let [op, d, a, _] = ops[pc];
                let n = record_len(&ops[pc..end], constants);
                match op {
                    JUMP => transfer(&mut out, pc, d as usize, limit),
                    BRANCH_ZERO => {
                        writeln!(out, "if r[{}]==0.{{", a + 1).unwrap();
                        transfer(&mut out, pc, d as usize, limit);
                        out.push_str("}\n");
                    }
                    _ if n > 1 => record(&mut out, &ops[pc..pc + n]),
                    _ => instruction(&mut out, pc, ops[pc]),
                }
                pc += n;
            }
        }
        writeln!(out, "r[0]={limit}f64; -1 }}").unwrap();
        start = limit;
    }
    dispatch.push_str("_=>return 7,};if status>=0{return status;} }");
    writeln!(out, "fn checked_cpu{PARAMS}{{{dispatch}}}").unwrap();
    (out, ".with_cpu(checked_cpu)")
}
