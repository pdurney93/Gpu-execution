// SPDX-License-Identifier: AGPL-3.0-only
//! Lower verified basic blocks to host Rust. Consecutive record lanes
//! share one range check. Keep the original interpreter positions for
//! suspension and the same ownership and conversion rules per lane.
use execution_ir::{floating_atomic, op::*, HEADER, PACKET, QUANTUM, WORDS};
use std::fmt::Write;

pub(super) fn render(code: &[u32], registers: u32, constants: &[f64]) -> (String, &'static str) {
    let (ops, _) = code.as_chunks::<WORDS>();
    // Bound generated source and compiler work. Keep the ordinary
    // interpreter for tiny wrappers and unusually large kernels.
    // Split regions bound the size of each individual Rust function.
    // Allow longer low-register programs within the previous worst-case
    // instruction x register budget. Source length remains bounded.
    const WINDOW: usize = QUANTUM as usize;
    const REGISTER_BUDGET: usize = 4 * WINDOW * 256;
    if !(64..=8 * WINDOW).contains(&ops.len())
        || registers > 256
        || ops.len() * registers as usize > REGISTER_BUDGET
    {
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
    if ops.len() > QUANTUM as usize {
        // Reduction packet boundaries are observable. Keep their original
        // evaluator for multi-quantum programs until separately qualified.
        if packets > 0 {
            return (String::new(), "");
        }
        return super::regions::render(ops, registers, constants, &leaders);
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
        let mut pc = start;
        while pc < end {
            let count = record_len(&ops[pc..end], constants);
            if count == 1 {
                instruction(&mut body, pc, ops[pc]);
            } else {
                record(&mut body, &ops[pc..pc + count]);
            }
            pc += count;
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

// Match only adjacent lanes in the same basic block. Keep the original
// PCs and budget for interpreter re-entry. Physical registers may be
// reused after their last read, so the base must remain unchanged.
pub(super) fn record_len(ops: &[[u32; WORDS]], constants: &[f64]) -> usize {
    let [op, first, slot, index] = ops[0];
    if !matches!(op, LOAD | STORE) || (op == LOAD && first == index) {
        return 1;
    }
    let mut count = 1;
    for (i, group) in ops[1..]
        .as_chunks::<3>()
        .0
        .iter()
        .take(execution_ir::MAX_RECORD_WIDTH - 1)
        .enumerate()
    {
        let [literal, tmp, pool, _] = group[0];
        let [add, at, base, delta] = group[1];
        let [access, reg, array, offset] = group[2];
        if literal != LITERAL
            || constants[pool as usize] != (i + 1) as f64
            || tmp == index
            || at == index
            || add != I_ADD
            || base != index
            || delta != tmp
            || access != op
            || array != slot
            || offset != at
        {
            break;
        }
        count += 3;
        if op == LOAD && reg == index {
            break;
        }
    }
    count
}

pub(super) fn record(body: &mut String, ops: &[[u32; WORDS]]) {
    let [op, _, array, index] = ops[0];
    let slot = array as usize * HEADER;
    let width = ops.len() / 3 + 1;
    writeln!(body, "let row=r[{}];", index + 1).unwrap();
    if op == LOAD {
        writeln!(
            body,
            "let record=match w.read_record::<{width}>({slot},row){{Ok(v)=>v,Err(e)=>return e}};"
        )
        .unwrap();
    } else {
        writeln!(body, "let mut record=[0.;{width}];").unwrap();
    }
    // Also reproduce every temporary in source order. A subsequent
    // instruction can observe an address or a reused literal register.
    for lane in 0..width {
        let at = lane * 3;
        if lane != 0 {
            let literal = ops[at - 2][1] + 1;
            let offset = ops[at - 1][1] + 1;
            writeln!(body, "r[{literal}]={lane}.;r[{offset}]=row+{lane}.;").unwrap();
        }
        let reg = ops[at][1] + 1;
        if op == LOAD {
            writeln!(body, "r[{reg}]=record[{lane}];").unwrap();
        } else {
            writeln!(body, "record[{lane}]=r[{reg}];").unwrap();
        }
    }
    if op == STORE {
        writeln!(
            body,
            "let error=w.write_record({slot},row,record);if error!=0{{return error;}}"
        )
        .unwrap();
    }
}

pub(super) fn arithmetic(body: &mut String, [op, d, a, b]: [u32; WORDS]) -> bool {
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
        LOG => format!("gpu_execution::math::log64({x})"),
        EXP => format!("gpu_execution::math::exp64({x})"),
        POW32 => format!("gpu_execution::math::pow32_rounded({x} as f32,{y} as f32) as f64"),
        POW => format!("gpu_execution::math::pow64({x},{y})"),
        INT | BYTE | SHORT | USHORT => {
            let cast = match op {
                BYTE => "u8",
                SHORT => "i16",
                USHORT => "u16",
                _ => "i32",
            };
            format!("{{if !(-2147483648.0..2147483648.0).contains(&{x}){{return 6;}} {x} as i32 as {cast} as f64}}")
        }
        I_DIV | I_MOD => {
            let checked = if op == I_DIV {
                "checked_div"
            } else {
                "checked_rem"
            };
            format!("{{if !(-2147483648.0..2147483648.0).contains(&{x}) || !(-2147483648.0..2147483648.0).contains(&{y}){{return 6;}}
                       match ({x} as i32).{checked}({y} as i32){{Some(v)=>v as f64,None=>return 6}}}}")
        }
        LANE_GET | LANE_SET => {
            let (base, width) = (a / 256 + 1, a % 256);
            writeln!(body,"{{let lane={y};if !(lane>=0. && lane<{width}f64 && lane==lane.floor()){{return 2;}}").unwrap();
            if op == LANE_GET {
                writeln!(body, "{dst}=r[{base}+lane as usize];}}").unwrap();
            } else {
                writeln!(body, "r[{base}+lane as usize]={dst};}}").unwrap();
            }
            return true;
        }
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
        _ => return false,
    };
    writeln!(body, "{dst}={expr};").unwrap();
    if matches!(op, I_ADD | I_SUB | I_MUL) {
        writeln!(
            body,
            "if !(-2147483648.0..2147483648.0).contains(&{dst}){{return 6;}}"
        )
        .unwrap();
    }
    true
}

pub(super) fn instruction(body: &mut String, pc: usize, inst: [u32; WORDS]) {
    if arithmetic(body, inst) {
        return;
    }
    let [op, d, a, b] = inst;
    let dst = format!("r[{}]", u64::from(d) + 1);
    let x = format!("r[{}]", u64::from(a) + 1);
    let y = format!("r[{}]", u64::from(b) + 1);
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_addresses_must_survive_register_reuse() {
        let mut ops = [
            [LOAD, 1, 0, 0],
            [LITERAL, 2, 0, 0],
            [I_ADD, 3, 0, 2],
            [LOAD, 4, 0, 3],
            [LITERAL, 2, 1, 0],
            [I_ADD, 3, 0, 2],
            [LOAD, 5, 0, 3],
        ];
        let constants = [1., 2.];
        assert_eq!(record_len(&ops, &constants), 7);
        assert_eq!(record_len(&ops[..3], &constants), 1);
        assert_eq!(record_len(&ops, &[1., 3.]), 4);
        ops[3][1] = 0;
        assert_eq!(record_len(&ops, &constants), 4);
        ops[3][1] = 4;
        ops[0][1] = 0;
        assert_eq!(record_len(&ops, &constants), 1);
        for at in [0, 3, 6] {
            ops[at][0] = STORE;
        }
        assert_eq!(record_len(&ops, &constants), 7);
        ops[3][2] = 1;
        assert_eq!(record_len(&ops, &constants), 1);
        ops[3][2] = 0;
        ops[1][1] = 0;
        ops[2][3] = 0;
        assert_eq!(record_len(&ops, &constants), 1);
    }
}
