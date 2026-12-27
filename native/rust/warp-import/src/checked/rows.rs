// SPDX-License-Identifier: AGPL-3.0-only
//! Compile compact, nested gather loops to a Rust function with typed
//! slice arguments. One worker may update only its own output row. The
//! row test is dynamic so even a bad indirect index cannot affect a peer.
//! A single-worker, storage-bounded range can instead read and update
//! several typed bindings in program order. Multi-output loops use
//! per-element ownership tags and a block journal on touched buffers.
//! Unsupported traces restart through the full checked implementation
//! using the original buffers. No result is committed speculatively.
use super::{compaction::Append, cpu, signed::Signed, structured::Flow, Argument};
use execution_ir::{op::*, Access, Layout, HEADER, QUANTUM, WORDS};
use std::fmt::Write;

// A read-only view can coincide with one writable owner. Route such
// reads through the owner's journal and tags, never a second borrow.
// Bound the number of match arms to keep generated modules compact.
fn shared_owners(input: &Argument, args: &[Argument]) -> Vec<usize> {
    let mut choices = Vec::new();
    if input.array && !input.writable && input.ty == "f64" {
        for (i, writer) in args.iter().enumerate() {
            if writer.writable
                && writer.ty == input.ty
                && writer.rank == input.rank
                && writer.width == input.width
            {
                choices.push(i);
            }
        }
    }
    if choices.len() > 4 {
        choices.clear();
    }
    choices
}

// The serial CPU worker order gives integer atomics a unique
// linearization. The journal includes counters and masks, so an error
// in any later worker also rolls back successful reservations.
fn integer_atomic(body: &mut String, [op, d, a, b]: [u32; WORDS], ty: &str) -> Option<()> {
    let index = format!("r[{}]", b + 1);
    if op == I_ATOMIC_CAS_IDX {
        if ty != "i32" {
            return None;
        }
        let first = (d >> 8) + 1;
        let second = first + 1;
        writeln!(
            body,
            "if !({index}>=0. && {index}<s{a}.len() as f64 && {index}=={index}.floor()){{return 2;}} if !(-2147483648.0..2147483648.0).contains(&r[{first}]) || r[{first}]!=r[{first}].floor() || !(-2147483648.0..2147483648.0).contains(&r[{second}]) || r[{second}]!=r[{second}].floor() {{return 6;}} {{ let pos={index} as usize; let old=s{a}[pos]; if old==r[{first}] as i32 {{s{a}[pos]=r[{second}] as i32;}} r[{first}]=old as f64; }}"
        )
        .unwrap();
        return Some(());
    }
    let dst = format!("r[{}]", d + 1);
    writeln!(
        body,
        "if !({index}>=0. && {index}<s{a}.len() as f64 && {index}=={index}.floor()){{return 2;}}"
    )
    .unwrap();
    writeln!(body, "{{ let pos={index} as usize; let old=s{a}[pos];").unwrap();
    if op == I_FETCH_INC && ty == "i32" {
        writeln!(body,"s{a}[pos]=match old.checked_add(1){{Some(next)=>next,None=>return 6}}; {dst}=old as f64;").unwrap();
    } else {
        writeln!(body,"if !(-2147483648.0..2147483648.0).contains(&{dst}) || {dst}!={dst}.floor(){{return 6;}} let v={dst} as i32;").unwrap();
        let combine = match (op, ty) {
            (I_ATOMIC_ADD, "i32") => "match old.checked_add(v){Some(next)=>next,None=>return 6}",
            (I_ATOMIC_MAX, "i32") => "old.max(v)",
            (I_ATOMIC_MIN, "i32") => "old.min(v)",
            (I_ATOMIC_OR, "u32") => "old | (v as u32)",
            (I_ATOMIC_OR, "i32") => "old | v",
            _ => return None,
        };
        if op == I_ATOMIC_MIN {
            writeln!(body, "s{a}[pos]={combine}; {dst}=old as f64;").unwrap();
        } else {
            writeln!(body, "s{a}[pos]={combine};").unwrap();
        }
    }
    writeln!(body, "}}").unwrap();
    Some(())
}

fn unsigned(body: &mut String, [op, d, a, b]: [u32; WORDS]) -> Option<()> {
    let x = format!("r[{}]", a + 1);
    let dst = format!("r[{}]", d + 1);
    let bounds = if op == U_CAST {
        "-2147483648.0..2147483648.0"
    } else {
        "0.0..4294967296.0"
    };
    writeln!(
        body,
        "if !({bounds}).contains(&{x}) || {x}!={x}.floor(){{return 6;}}"
    )
    .unwrap();
    match op {
        U_CAST => writeln!(body, "{dst}={x} as i32 as u32 as f64;"),
        U_TO_INT => writeln!(body, "{dst}={x} as u32 as i32 as f64;"),
        _ => {
            let y = format!("r[{}]", b + 1);
            let bounds = if matches!(op, U_SHL | U_SHR) {
                "0.0..32.0"
            } else {
                "0.0..4294967296.0"
            };
            let combine = match op {
                U_AND => "&",
                U_OR => "|",
                U_XOR => "^",
                U_SHL => "<<",
                U_SHR => ">>",
                _ => return None,
            };
            writeln!(
                body,
                "if !({bounds}).contains(&{y}) || {y}!={y}.floor(){{return 6;}}"
            )
            .unwrap();
            writeln!(body, "{dst}=(({x} as u32){combine}({y} as u32)) as f64;")
        }
    }
    .unwrap();
    Some(())
}

fn step(
    body: &mut String,
    inst: [u32; WORDS],
    constants: &[f64],
    args: &[Argument],
    range: bool,
    sparse: bool,
    signed: Signed,
) -> Option<()> {
    let [op, d, a, b] = inst;
    let dst = format!("r[{}]", d + 1);
    let index = format!("r[{}]", b + 1);
    // An integral signed index cast to usize maps every negative
    // value above the verified storage limit. A single length test
    // then handles both ends. The generic path still rejects NaNs,
    // fractions, negatives and out-of-range values before conversion.
    let mut index = index;
    if matches!(
        op,
        LOAD | STORE | F_ATOMIC_ADD | F_ATOMIC_MIN | F_ATOMIC_MAX
    ) && (a as usize) < args.len()
    {
        let arg = &args[a as usize];
        let limit = if sparse && !shared_owners(arg, args).is_empty() {
            format!("len{a}")
        } else {
            format!("s{a}.len()")
        };
        if signed.has(b) {
            index = format!("ix[{}]", b + 1);
            writeln!(body, "if {index} as usize >= {limit} {{return 2;}}").unwrap();
        } else {
            writeln!(body, "if !({index}>=0. && {index}<{limit} as f64 && {index}=={index}.floor()){{return 2;}}").unwrap();
        }
    }
    match op {
        TID => writeln!(body, "{dst}=worker as f64;"),
        LITERAL => writeln!(body, "{dst}=f64::from_bits({});", constants.get(a as usize)?.to_bits()),
        SIZE => writeln!(body, "{dst}=shape{a}[{}] as f64;", 4 + b),
        BOUNDS => writeln!(body, "if !({dst}>=0. && {dst}<shape{a}[{}] as f64 && {dst}=={dst}.floor()){{return 2;}}", 4 + b),
        // Hidden scalars describe each launch's extents and host predicate.
        LOAD if a as usize>=args.len()=>{
            let slot=a as usize-args.len();
            writeln!(body,"if {index}!=0.0{{return 2;}} {dst}=hidden[{slot}];")
        }
        I_ATOMIC_ADD | I_ATOMIC_MAX | I_ATOMIC_MIN | I_ATOMIC_CAS_IDX | I_ATOMIC_OR | I_FETCH_INC if sparse=>
            return integer_atomic(body,inst,args.get(a as usize)?.ty),
        U_CAST..=U_SHR=>return unsigned(body,inst),
        LOAD | STORE | F_ATOMIC_ADD | F_ATOMIC_MIN | F_ATOMIC_MAX if sparse && args.get(a as usize)?.writable=>{
            let ty=args.get(a as usize)?.ty;
            match op{
                LOAD=>writeln!(body,"{dst}=match s{a}.read({index} as usize,owner){{Some(x)=>x as f64,None=>return 4}};"),
                STORE=>{
                    if ty!="f64"{
                        let bounds=match ty{"u8"=>"0.0..256.0","u16"=>"0.0..65536.0","i32"=>"-2147483648.0..2147483648.0",_=>return None};
                        writeln!(body,"if !({bounds}).contains(&{dst}) || {dst}!={dst}.floor(){{return 6;}}").unwrap();
                    }
                    writeln!(body,"if !s{a}.write({index} as usize,owner,{dst} as {ty}){{return 3;}}")
                }
                _ if ty!="f64"=>return None,
                _=>{
                    let token=match op{F_ATOMIC_ADD=>execution_ir::SUM,F_ATOMIC_MIN=>execution_ir::MINIMUM,_=>execution_ir::MAXIMUM};
                    writeln!(body,"if !s{a}.reduce({index} as usize,{token},{dst}){{return 5;}}")
                }
            }
        }
        I_AND|I_OR|I_XOR|I_SHL|I_SHR=>{
            let left=format!("r[{}]",a+1);
            let combine=match op{I_AND=>"&",I_OR=>"|",I_XOR=>"^",I_SHL=>"<<",_=>">>"};
            if matches!(op,I_SHL|I_SHR) {
                writeln!(body,"if !(0.0..32.0).contains(&{index}){{return 6;}}").unwrap();
            }
            writeln!(body,"if !(-2147483648.0..2147483648.0).contains(&{left}) || !(-2147483648.0..2147483648.0).contains(&{index}){{return 6;}}
                {dst}=(({left} as i32){combine}({index} as i32)) as f64;")
        }
        LOAD if sparse && !shared_owners(args.get(a as usize)?,args).is_empty() => {
            writeln!(body,"{dst}=match shared{{").unwrap();
            for target in shared_owners(&args[a as usize],args) {
                writeln!(body,"({a},{target})=>match s{target}.read({index} as usize,owner){{Some(x)=>x,None=>return 4}},").unwrap();
            }
            writeln!(body,"_=>s{a}[{index} as usize],}};")
        }
        LOAD | STORE => {
            if op == LOAD {
                writeln!(body, "{dst}=s{a}[{index} as usize] as f64;")
            } else {
                if !range {
                    writeln!(body,"if ({index} as usize)<start || ({index} as usize)>=end{{return 3;}}").unwrap();
                }
                let ty=args.get(a as usize)?.ty;
                if ty=="i32" {
                    writeln!(body,"if !(-2147483648.0..2147483648.0).contains(&{dst}) || {dst}!={dst}.floor(){{return 6;}}").unwrap();
                }
                writeln!(body,"s{a}[{index} as usize]={dst} as {ty};")
            }
        }
        LANE_GET => {
            // A match lets LLVM keep short vectors in scalar registers.
            let (base, width) = (a / 256 + 1, a % 256);
            writeln!(body, "if {index}!={index}.floor() || {index}<0. {{return 2;}} {dst}=match {index} as usize {{").unwrap();
            for lane in 0..width {
                writeln!(body, "{lane}=>r[{}],", base + lane).unwrap();
            }
            writeln!(body, "_=>return 2,}};")
        }
        END => writeln!(body, "continue 'workers;"),
        _ => return cpu::arithmetic(body, inst).then_some(()),
    }.unwrap();
    Some(())
}

// Combine adjacent vector lanes in a single-worker range. Retain
// every observable register in source order, including temporaries
// reused as lane destinations. A successful whole-record length check
// also proves the offsets fit i32 (the checked binding limit).
fn record(body: &mut String, ops: &[[u32; WORDS]], writable: bool) {
    let [op, _, array, index] = ops[0];
    let width = ops.len() / 3 + 1;
    let source = index + 1;
    writeln!(body, "{{let base=ix[{source}] as usize;").unwrap();
    if op == LOAD {
        if writable {
            writeln!(
                body,
                "let Some(record)=s{array}.read_record::<{width}>(base) else {{return 2}};"
            )
            .unwrap();
        } else {
            writeln!(body,"let Some(row)=s{array}.get(base..) else {{return 2}};let Some(record)=row.first_chunk::<{width}>() else {{return 2}};").unwrap();
        }
    } else {
        writeln!(body,"if base>s{array}.len() || s{array}.len()-base<{width} {{return 2;}} let mut record=[0.;{width}];").unwrap();
    }
    for lane in 0..width {
        let at = lane * 3;
        if lane > 0 {
            let literal = ops[at - 2][1] + 1;
            let offset = ops[at - 1][1] + 1;
            writeln!(body,"ix[{literal}]={lane}; r[{literal}]={lane}.; ix[{offset}]=(base+{lane}) as i32; r[{offset}]=ix[{offset}] as f64;").unwrap();
        }
        let reg = ops[at][1] + 1;
        if op == LOAD {
            writeln!(body, "r[{reg}]=record[{lane}];").unwrap();
        } else {
            writeln!(body, "record[{lane}]=r[{reg}];").unwrap();
        }
    }
    if op == STORE {
        writeln!(body, "if !s{array}.write_record(base,record){{return 2;}}").unwrap();
    }
    body.push_str("}\n");
}

pub(super) fn render(
    code: &[u32],
    registers: u32,
    constants: &[f64],
    args: &[Argument],
    storage: &[Layout],
    grid_stride: bool,
    rank: usize,
    host_batch: bool,
    selection: Option<&Append>,
) -> Option<String> {
    let (ops, _) = code.as_chunks::<WORDS>();
    let hidden = rank.checked_sub(1)? + usize::from(host_batch);
    // Bound LLVM input size, control flow depth and generated registers
    // independently. Long workers of any rank still require a verified
    // structured loop with no grid-stride or packet suspension.
    let large = ops.len() > QUANTUM as usize;
    // The row compiler does not implement spatial cursors or the diagnostic
    // journal. Packed spatial outputs are lane descriptors, not scalar IDs.
    if ops.iter().any(|i| i[0] == PRINT_I32 || (MESH_EVAL_POSITION..=MESH_AABB_QUERY_NEXT).contains(&i[0]))
        || ops.len() > 5 * QUANTUM as usize
        || registers > 192
        || args.len() + hidden != storage.len()
        || ops.last()?[0] != END
    {
        return None;
    }
    let flow = Flow::new(ops)?;
    execution_ir::verify(code, registers, constants.len(), storage).ok()?;
    let range = if grid_stride && !host_batch {
        flow.unit_range(ops)
    } else {
        None
    };
    let mut output_count = 0;
    let mut reductions = 0usize;
    let mut folds = vec![false; storage.len()];
    let mut masks = false;
    let mut integer_atomics = false;
    for entry in storage {
        output_count += usize::from(entry.access == Access::Update);
        integer_atomics |= matches!(entry.access, Access::AtomicI32 | Access::AtomicBits);
    }
    for inst in ops {
        if execution_ir::floating_atomic(inst[0]) {
            reductions += 1;
            folds[inst[2] as usize] = true;
        }
        masks |= matches!(inst[0], U_CAST..=U_SHR);
    }
    let nested = if grid_stride && reductions == 0 && !host_batch {
        flow.nested_range(ops)
    } else {
        None
    };
    if large && (grid_stride || host_batch || reductions != 0 || !flow.has_loops()) {
        return None;
    }
    if registers > 96 && nested.is_none() && !large {
        return None;
    }
    // Flattened multidimensional workers and long indirect stencils
    // can share a row. Retain ownership even with just one output.
    // Atomic masks and reservation counters need no independent row
    // output. Use the existing undo journal for their serial ordering.
    let sparse = (integer_atomics || output_count >= 2 || (rank > 1 || large) && output_count == 1 && ops.len() >= 256)
        // Unsigned masks would otherwise require instruction dispatch
        // even in small programs.
        && (ops.len() >= 64 || masks || selection.is_some())
        && (host_batch || !grid_stride || nested.is_some() || range.is_some() && (reductions > 0 || integer_atomics));
    if (hidden > 0 || nested.is_some() || selection.is_some()) && !sparse {
        return None;
    }
    if !sparse && (!flow.has_loops() || registers > 64) {
        return None;
    }
    if !sparse && (ops.len() > 1024 || range.is_none() && !(64..=512).contains(&ops.len())) {
        return None;
    }
    let mut dest = None;
    let mut stage = String::new();
    let mut publish = String::new();
    let mut compact = None;
    let mut limit = "0usize".to_owned();
    let mut guard = String::new();
    let mut aliases = "aliases.is_empty()".to_owned();
    let mut readers = String::new();
    let mut outputs = String::new();
    let mut prepare = String::new();
    let mut params = String::new();
    let mut values = String::new();
    if hidden > 0 {
        // The trailing immutable scalars are exactly the launch
        // extents followed by the optional verified CPU predicate.
        for layout in &storage[args.len()..] {
            if layout.rank != 0 || layout.access != Access::Input || layout.width != 1 {
                return None;
            }
        }
        write!(params, "hidden:[f64;{hidden}],").unwrap();
        values.push('[');
        for axis in 1..rank {
            write!(values, "dim[{axis}] as f64,").unwrap();
        }
        if host_batch {
            values.push_str("1.0,");
        }
        values.push_str("],");
    }
    let mut checks = String::new();
    for (slot, (arg, layout)) in args.iter().zip(storage).enumerate() {
        let (id, ty, rank, width) = (&arg.name, arg.ty, arg.rank, arg.width);
        if matches!(ty, "i64" | "u64") {
            return None;
        }
        if !arg.array {
            if ty == "bool" || layout.access != Access::Input {
                return None;
            }
            write!(params, "s{slot}:&[{ty}],").unwrap();
            write!(values, "&[v_{id}],").unwrap();
            continue;
        }
        let mutable = match layout.access {
            Access::Update
                if match (sparse, range) {
                    (true, _) => matches!(ty, "f64" | "u8" | "u16" | "i32"),
                    (false, Some(_)) => matches!(ty, "f64" | "i32"),
                    (false, None) => ty == "f64" && dest.is_none(),
                } =>
            {
                dest = Some(slot);
                writeln!(
                    outputs,
                    r#"let v_{id}=v_{id}.as_deref_mut().ok_or("missing checked output")?;"#
                )
                .unwrap();
                if sparse || range.is_some() {
                    // The range guard below requires exactly one logical
                    // worker. Ordinary outputs need rollback, but have
                    // no possible peer conflicts. Keep tags for any
                    // binding with a reduction, even on the same worker.
                    let (workspace, output) = if sparse && (range.is_none() || folds[slot]) {
                        ("SparseStorage", "SparseOutput")
                    } else {
                        ("UndoStorage", "Journal")
                    };
                    // An exclusive index append was rewritten to flags[tid].
                    // The private flags may commit first. Keep all visible
                    // side effects journaled until compaction passes capacity
                    // and the initial count checks, including late failures.
                    let buffer = match selection {
                        Some(plan) if plan.owns(id) => {
                            if !sparse || plan.counter != plan.records || compact.is_some() {
                                return None;
                            }
                            writeln!(checks, "v_{id}.check(device,0,false,{id:?})?;").unwrap();
                            compact =
                                Some(format!("pending{slot}.commit();\n{}", plan.commit(true)));
                            writeln!(checks, "let mask{slot}=&mut flags;").unwrap();
                            format!("mask{slot}")
                        }
                        _ => {
                            writeln!(publish, "pending{slot}.commit();").unwrap();
                            format!("v_{id}")
                        }
                    };
                    writeln!(checks,"let shape{slot}=gpu_execution::checked::Array::describe(&*{buffer},device,{rank},{width},n)?;").unwrap();
                    writeln!(stage,"let mut log{slot}=gpu_execution::checked::{workspace}::new(device,{buffer}.len())?;
                        let mut pending{slot}=log{slot}.begin({buffer}.host_mut());").unwrap();
                    write!(values, "&mut pending{slot},shape{slot},").unwrap();
                    write!(
                        params,
                        "s{slot}:&mut gpu_execution::checked::{output}<'_,{ty}>,shape{slot}:[u32;{HEADER}],"
                    )
                    .unwrap();
                    write!(limit, ".max(s{slot}.len())").unwrap();
                    continue;
                }
                writeln!(stage, "let mut pending{slot}=v_{id}.scratch_copy()?;").unwrap();
                writeln!(
                    publish,
                    "v_{id}.copy_from(&pending{slot},0,0,pending{slot}.len())?;"
                )
                .unwrap();
                writeln!(checks,"let shape{slot}=gpu_execution::checked::Array::describe(&*v_{id},device,{rank},{width},n)?;").unwrap();
                write!(values, "pending{slot}.host_mut(),shape{slot},").unwrap();
                "mut "
            }
            Access::AtomicI32 | Access::AtomicBits
                if sparse && width == 1 && selection.is_none() =>
            {
                let atomic_type = match layout.access {
                    Access::AtomicBits => "u32",
                    _ => "i32",
                };
                if ty != atomic_type {
                    return None;
                }
                writeln!(checks,"let shape{slot}=gpu_execution::checked::Array::describe(&*v_{id},device,{rank},1,n)?;").unwrap();
                writeln!(stage,"let mut log{slot}=gpu_execution::checked::UndoStorage::new(device,v_{id}.len())?;
                    let mut pending{slot}=log{slot}.begin(v_{id}.host_mut());").unwrap();
                writeln!(publish, "pending{slot}.commit();").unwrap();
                write!(values, "&mut pending{slot},shape{slot},").unwrap();
                write!(params,"s{slot}:&mut gpu_execution::checked::Journal<'_,{ty}>,shape{slot}:[u32;{HEADER}],").unwrap();
                write!(limit, ".max(s{slot}.len())").unwrap();
                continue;
            }
            Access::Input => {
                let owners = if sparse {
                    shared_owners(arg, args)
                } else {
                    Vec::new()
                };
                if !owners.is_empty() {
                    write!(guard, " && (v_{id}.is_some() || shared.0=={slot})").unwrap();
                    writeln!(readers,"let (input{slot},shape{slot})=match (v_{id},shared){{
                        (Some(x),_) => (x.host(),gpu_execution::checked::Array::describe(x,device,{rank},{width},n)?),").unwrap();
                    writeln!(prepare, "let len{slot}=match shared{{").unwrap();
                    for target in owners {
                        write!(
                            aliases,
                            " || (shared==({slot},{target}) && v_{id}.is_none())"
                        )
                        .unwrap();
                        writeln!(
                            readers,
                            "(None,({slot},{target}))=>(&[][..],shape{target}),"
                        )
                        .unwrap();
                        writeln!(prepare, "({slot},{target})=>s{target}.len(),").unwrap();
                    }
                    writeln!(
                        readers,
                        r#"_=>return Err("inconsistent checked input alias".into()),}};"#
                    )
                    .unwrap();
                    writeln!(prepare, "_=>s{slot}.len(),}};").unwrap();
                    write!(values, "input{slot},shape{slot},").unwrap();
                    write!(params, "s{slot}:&[f64],shape{slot}:[u32;{HEADER}],").unwrap();
                    continue;
                }
                write!(guard, " && v_{id}.is_some()").unwrap();
                writeln!(checks,"let input{slot}=v_{id}.unwrap();let shape{slot}=gpu_execution::checked::Array::describe(input{slot},device,{rank},{width},n)?;").unwrap();
                write!(values, "input{slot}.host(),shape{slot},").unwrap();
                ""
            }
            _ => return None,
        };
        write!(limit, ".max(s{slot}.len())").unwrap();
        write!(
            params,
            "s{slot}:&{mutable}[{ty}],shape{slot}:[u32;{HEADER}],"
        )
        .unwrap();
    }
    let compact = if selection.is_some() {
        compact?
    } else {
        String::new()
    };
    let shared = if readers.is_empty() {
        ""
    } else {
        params.push_str("shared:(usize,usize),");
        values.push_str("shared,");
        "let shared = match aliases { [one] => *one, _ => (usize::MAX,usize::MAX) };"
    };
    let mut body = String::new();
    let mut prelude = String::new();
    if range.is_some() {
        guard.push_str(" && n==1");
    }
    let route = if sparse {
        prelude.push_str("let owner=worker as i32+1;");
        "sparse"
    } else if range.is_some() {
        "range"
    } else {
        let slot = dest?;
        write!(
            prelude,
            "let rows=shape{slot}[4] as usize;
            if rows<n || s{slot}.len()%rows!=0 {{return 2;}}
            let width=s{slot}.len()/rows;
            let start=worker*width;
            let end=start+width;"
        )
        .unwrap();
        "rows"
    };
    let mut inputs = Vec::with_capacity(storage.len());
    for arg in args {
        inputs.push(matches!(arg.ty, "u8" | "u16" | "i16" | "i32"));
    }
    // Nonempty launch_size and the ownership tag limit bound the
    // trailing extents. The optional host flag is exactly one.
    inputs.resize(storage.len(), true);
    let signed = Signed::analyze(ops, constants, &inputs);
    // Every pass is shorter than half a watchdog window. The
    // verified final latch advances a positive integral stride and
    // cannot be skipped on a backedge. No reduction packets intervene.
    let nested_fuel = execution_ir::MAX_TICKS / 2 - 1;
    if nested.is_some() {
        prelude.push_str("let mut passes_left=0usize;");
    }

    let mut next = 0;
    for (pc, &inst) in ops.iter().enumerate() {
        if pc < next {
            continue;
        }
        // A read of any mutable binding would also require tracking
        // readers, even if this worker never writes the same element.
        if let Some((head, grid)) = range {
            if pc == head {
                // Every pass costs at most one quantum of arithmetic
                // plus a bounded number of reduction packets. The latch
                // advances on every backedge, well before MAX_TICKS.
                // Other strides retain the verified scheduler.
                let (index, bound, stride) = (grid.index, grid.bound, grid.stride);
                writeln!(body,"if !(r[{stride}]==1. && r[{index}]>=0. && r[{index}]==r[{index}].floor() &&
                    r[{index}]<=r[{bound}] && r[{bound}]==r[{bound}].floor() && r[{bound}]<=({limit}) as f64){{return 1;}}
                    fuel=(r[{bound}]-r[{index}]) as usize;").unwrap();
            }
        } else if !sparse && inst[0] == LOAD && Some(inst[2] as usize) == dest {
            return None;
        }
        if let Some((head, grid)) = nested {
            if pc == head {
                let (index, bound, step) = (grid.index, grid.bound, grid.stride);
                writeln!(body,"if !(r[{step}]>=1. && r[{step}]<=i32::MAX as f64 && r[{step}]==r[{step}].floor()
                    && r[{index}]>=0. && r[{index}]<=i32::MAX as f64 && r[{index}]==r[{index}].floor()
                    && r[{bound}]>=0. && r[{bound}]<=({limit}) as f64 && r[{bound}]==r[{bound}].floor()){{return 1;}}
                    passes_left=(r[{bound}] as usize).saturating_sub(r[{index}] as usize).div_ceil(r[{step}] as usize);").unwrap();
            }
            if pc == ops.len() - 2 {
                writeln!(
                    body,
                    "if passes_left==0{{return 1;}} passes_left-=1; fuel={nested_fuel}usize;"
                )
                .unwrap();
            }
        }
        if !flow.at(&mut body, pc, inst) && !signed[pc].lower(&mut body, inst, constants) {
            if range.is_some()
                && !sparse
                && matches!(inst[0], LOAD | STORE)
                && signed[pc].has(inst[3])
            {
                let count = cpu::record_len(&ops[pc..], constants);
                if count > 1 && flow.linear(pc + 1..pc + count) {
                    let arg = args.get(inst[2] as usize)?;
                    if arg.array && arg.ty == "f64" && (inst[0] == LOAD || arg.writable) {
                        next = pc + count;
                        record(&mut body, &ops[pc..next], arg.writable);
                        continue;
                    }
                }
            }
            step(
                &mut body,
                inst,
                constants,
                args,
                range.is_some(),
                sparse,
                signed[pc],
            )?;
            signed[pc].mirror(&mut body, inst, constants, &inputs);
        }
    }
    let slots = registers + 1;
    // Each traversal costs at most one program length and one
    // program's worth of reductions. Either limit can end a tick.
    // Bound both conservatively and retry if this proof runs out.
    let fuel = if nested.is_some() {
        nested_fuel
    } else if sparse {
        let ticks =
            ops.len().div_ceil(QUANTUM as usize) + reductions.div_ceil(execution_ir::PACKET);
        (execution_ir::MAX_TICKS / ticks).checked_sub(1)?
    } else {
        (QUANTUM as usize / ops.len()).checked_sub(1)?
    };
    let max = execution_ir::MAXIMUM;
    Some(format!(
        "
    {shared}
    if device.target()==gpu_execution::Target::Cpu && windows.is_empty() && ({aliases}) && n>0 && n<{max} {guard} {{
        #[allow(unreachable_code,unused_variables,unused_mut,unused_assignments,clippy::all)]
        fn compiled_rows(n:usize,{params})->i32 {{
            {prepare}
            'workers: for worker in 0..n {{
                {prelude}
                let mut r=[0f64;{slots}];
                let mut ix=[0i32;{slots}];
                let mut fuel={fuel}usize;
                {body}
            }}
            0
        }}
        {outputs}
        {checks}
        {readers}
        {stage}
        if compiled_rows(n,{values})==0 {{
            {compact}
            {publish}
            gpu_execution::checked::submitted_{route}(device);
            return Ok(());
        }}
    }}\n"
    ))
}
