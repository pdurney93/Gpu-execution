// SPDX-License-Identifier: AGPL-3.0-only
//! Lower verified arithmetic and control flow to host Rust. Memory
//! operations still use the shared checked evaluator at the original PC.
use execution_ir::{floating_atomic, op::*, HEADER, PACKET, QUANTUM, WORDS};
use std::fmt::Write;

pub(super) fn render(code: &[u32], registers: u32) -> (String, &'static str) {
    let (ops, _) = code.as_chunks::<WORDS>();
    // Bound generated source and compiler work. Keep the ordinary
    // interpreter for tiny wrappers and unusually large kernels.
    if !(64..=QUANTUM as usize).contains(&ops.len()) || registers > 256 {
        return (String::new(), "");
    }
    let mut leaders = vec![false; ops.len() + 1];
    let mut bounded = true;
    let mut packets = 0;
    for (i, &[op, d, _, _]) in ops.iter().enumerate() {
        if matches!(op, JUMP | BRANCH_ZERO) {
            leaders[d as usize] = true;
            bounded &= d as usize > i;
        }
        if matches!(op, END | JUMP | BRANCH_ZERO) {
            leaders[i + 1] = true;
        }
        packets += usize::from(floating_atomic(op));
    }
    bounded &= packets < PACKET;
    leaders[ops.len()] = true;
    let mut body = format!(
        "#[allow(unused_mut,unused_assignments,clippy::all)]\n\
         fn checked_cpu(w:&mut gpu_execution::checked::CpuWorker<'_>,r:&mut [f64])->i32{{\n\
         assert!(r.len()>{registers}); let mut pc=r[0] as u32; loop{{ match pc{{\n"
    );
    let mut start = 0;
    for end in 1..=ops.len() {
        if !leaders[end] {
            continue;
        }
        writeln!(body, "{start}=>{{").unwrap();
        if !bounded {
            let mut count = 0;
            for inst in &ops[start..end] {
                count += usize::from(floating_atomic(inst[0]));
            }
            writeln!(body, "if !w.reserve({},{count}){{break;}}", end - start).unwrap();
        }
        for (pc, &inst) in ops.iter().enumerate().take(end).skip(start) {
            instruction(&mut body, pc, inst);
        }
        if !matches!(ops[end - 1][0], END | JUMP | BRANCH_ZERO) {
            writeln!(body, "pc={end};").unwrap();
        }
        body.push_str("}\n");
        start = end;
    }
    if bounded {
        body.push_str("_=>break,");
    } else {
        body.push_str("_=>match w.reenter(r,pc){Ok(next)=>pc=next,Err(status)=>return status},");
    }
    body.push_str("}} w.resume(r,pc) }\n");
    (body, ".with_cpu(checked_cpu)")
}

fn instruction(body: &mut String, pc: usize, [op, d, a, b]: [u32; WORDS]) {
    let dst = format!("r[{}]", u64::from(d) + 1);
    let x = format!("r[{}]", u64::from(a) + 1);
    let y = format!("r[{}]", u64::from(b) + 1);
    let expr = match op {
        TID => "w.tid()".into(),
        LITERAL => format!("w.literal({a})"),
        SIZE => format!("w.extent({})", a as usize * HEADER + 4 + b as usize),
        MOV => x,
        NEG => format!("-{x}"),
        ABS => format!("{x}.abs()"),
        SQRT => format!("{x}.sqrt()"),
        FLOOR => format!("{x}.floor()"),
        FINITE => format!("f64::from({x}.is_finite())"),
        IS_NAN => format!("f64::from({x}.is_nan())"),
        NOT => format!("f64::from({x}==0.)"),
        FLOAT => format!("{{let v={x} as f32; if v.is_nan(){{f32::NAN as f64}}else{{v as f64}}}}"),
        ADD | I_ADD => format!("{x}+{y}"),
        SUB | I_SUB => format!("{x}-{y}"),
        MUL | I_MUL => format!("{x}*{y}"),
        DIV => format!("{x}/{y}"),
        MIN => format!("{x}.min({y})"),
        MAX => format!("{x}.max({y})"),
        EQ => format!("f64::from({x}=={y})"),
        NE => format!("f64::from({x}!={y})"),
        LT => format!("f64::from({x}<{y})"),
        LE => format!("f64::from({x}<={y})"),
        GT => format!("f64::from({x}>{y})"),
        GE => format!("f64::from({x}>={y})"),
        _ => {
            match op {
                LOAD => writeln!(
                    body,
                    "{dst}=match w.read({},{y}){{Ok(v)=>v,Err(e)=>return e}};",
                    a as usize * HEADER
                ),
                STORE => writeln!(
                    body,
                    "let error=w.write({},{y},{dst}); if error!=0{{return error;}}",
                    a as usize * HEADER
                ),
                BOUNDS => writeln!(
                    body,
                    "if !({dst}>=0. && {dst}<w.extent({}) && {dst}=={dst}.floor()){{return 2;}}",
                    a as usize * HEADER + 4 + b as usize
                ),
                END => writeln!(body, "return w.finish(r);"),
                JUMP => writeln!(body, "pc={d};"),
                BRANCH_ZERO => writeln!(body, "pc=if {x}==0.{{{d}}}else{{{}}};", pc + 1),
                _ => writeln!(
                    body,
                    "let status=w.step(r,{pc}); if status!=1{{return status;}}"
                ),
            }
            .unwrap();
            return;
        }
    };
    writeln!(body, "{dst}={expr};").unwrap();
    if matches!(op, I_ADD | I_SUB | I_MUL) {
        writeln!(
            body,
            "if !(-2147483648.0..2147483648.0).contains(&{dst}){{return 6;}}"
        )
        .unwrap();
    }
}
