// SPDX-License-Identifier: AGPL-3.0-only
//! Matrix-free vector-Jacobian products for checked kernels. Each worker
//! replays its actual control path once per active input read. This avoids a
//! device-wide Jacobian and preserves dynamic indexing and loop bounds.
use super::*;
use execution_ir::{Access, Code, Instruction, Layout};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub(crate) struct Primal {
    pub code: Vec<Instruction>,
    pub registers: u32,
    pub literals: Vec<f64>,
    pub layouts: Vec<Layout>,
    pub launch: Launch,
}

/// Extra bindings and launch checks shared by portable forward programs.
#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct Launch {
    pub host_flag: bool,
    pub snapshots: Vec<usize>,
    pub atomic_bits: Vec<usize>,
    pub collapse: bool,
    pub paired: bool,
    pub single_group: bool,
    pub ballot: Option<usize>,
    pub append: Option<usize>,
    pub fixed: Option<usize>,
    pub width: Option<usize>,
    pub scalar_tiles: Vec<(usize, i32)>,
    pub restricted: bool,
}

pub struct Product {
    pub launch: Launch,
    pub arguments: Vec<Argument>,
    pub rank: usize,
    pub code: Vec<u32>,
    pub registers: u32,
    pub literals: Vec<f64>,
    /// In binding order after the primal parameters and trailing extents.
    pub extra: Vec<Extra>,
    /// Runtime flags for output gradients backed by their primal's own storage.
    pub consume: Vec<usize>,
    pub atomic_i32: Vec<usize>,
}

#[derive(Clone, Copy)]
pub enum Extra {
    Seed(usize),
    Gradient(usize),
    LastWrite(usize),
    Replay(usize),
}

pub fn product(
    path: &std::path::Path,
    source: &str,
    name: &str,
    precision: Option<&str>,
    roots: Option<&str>,
    active: &[(usize, String)],
) -> Result<Product> {
    let (t, p) = translate(Some(path), source, name, precision, roots)?;
    build(p, t.arguments, t.rank, active)
}

/// A declaration supplied explicitly to wp.Kernel has no on-disk module.
/// Compile its closed set of helpers through the same checked IR.
pub fn generated(
    source: &str,
    name: &str,
    arity: usize,
    active: Option<&[bool]>,
) -> Result<Product> {
    let (t, p) = translate(None, source, name, None, None)?;
    fixed(t, p, arity, active)
}

/// Compile the module in a single pass. The CLI and runtime must agree on
/// which signatures can be run without a generated Rust entry point.
pub fn module_audit(
    path: &std::path::Path,
    source: &str,
    precision: Option<&str>,
    roots: Option<&str>,
) -> Result<Audit> {
    let mut audit = audit_module(
        Some(path),
        source,
        precision,
        &HashMap::new(),
        roots,
        Modes {
            checked: true,
            forward_only: true,
            ..Default::default()
        },
    )?;
    let mut counts = HashMap::new();
    for row in &audit.findings {
        *counts.entry(row.name.clone()).or_insert(0) += 1;
    }
    for row in &mut audit.findings {
        if counts[&row.name] != 1 {
            row.result = Err(format!("ambiguous kernel name {}", row.name));
        }
    }
    Ok(audit)
}

pub struct Forward {
    pub product: Product,
    pub transfer: Option<(usize, Option<usize>, String)>,
    pub parameters: Vec<String>,
    pub arity: usize,
    pub stamp: String,
    pub float32: Option<(usize, Product)>,
}

pub fn module_forward(mut t: Translation) -> Result<Forward> {
    let stamp = t.translation_id();
    let arity = t.arity;
    let float32 = match (t.generic, t.float32.take()) {
        (Some(slot), Some(other))
            if t.arguments
                .iter()
                .any(|a| a.array && a.position == slot && a.field.is_none()) =>
        {
            Some((slot, portable_product(*other, arity)?))
        }
        (None, None) => None,
        _ => return Err("unsupported generic argument selection".into()),
    };
    Ok(Forward {
        parameters: std::mem::take(&mut t.parameters),
        transfer: t.transfer.take(),
        product: portable_product(t, arity)?,
        arity,
        stamp,
        float32,
    })
}

fn portable_product(mut t: Translation, arity: usize) -> Result<Product> {
    t.generic = None;
    let p = t
        .primal
        .take()
        .ok_or("unsupported portable kernel layout")?;
    if p.layouts.len()
        != t.arguments.len()
            + t.rank.saturating_sub(1)
            + usize::from(p.launch.host_flag)
            + p.launch.snapshots.len()
    {
        return Err("unsupported portable arguments".into());
    }
    fixed(t, p, arity, None)
}

fn fixed(t: Translation, p: Primal, arity: usize, active: Option<&[bool]>) -> Result<Product> {
    if arity != t.arity
        || active.is_some_and(|mask| mask.len() != arity)
        || t.generic.is_some()
        || (active.is_some() && t.arguments.iter().any(|a| a.component.is_some()))
    {
        return Err("expected a fixed typed kernel signature".into());
    }
    if let Some(mask) = active {
        let fields = t
            .arguments
            .iter()
            .filter(|a| {
                mask[a.position]
                    && a.array
                    && (a.field.is_none() || (a.record_column().is_some() && a.ty == "f64"))
            })
            .map(|a| (a.position, a.field.clone().unwrap_or_default()))
            .collect::<Vec<_>>();
        return build(p, t.arguments, t.rank, &fields);
    }
    let (code, registers) =
        execution_ir::allocate(&p.code, p.registers, p.literals.len(), &p.layouts)?;
    Ok(Product {
        launch: p.launch,
        arguments: t.arguments,
        rank: t.rank,
        code,
        registers,
        literals: p.literals,
        extra: vec![],
        consume: vec![],
        atomic_i32: p
            .layouts
            .iter()
            .enumerate()
            .filter_map(|(i, l)| (l.access == Access::AtomicI32).then_some(i))
            .collect(),
    })
}

fn translate(
    path: Option<&std::path::Path>,
    source: &str,
    name: &str,
    precision: Option<&str>,
    roots: Option<&str>,
) -> Result<(Translation, Primal)> {
    let audit = audit_module(
        path,
        source,
        precision,
        &HashMap::new(),
        roots,
        Modes {
            checked: true,
            differentiated: Some(name),
            ..Default::default()
        },
    )?;
    let mut found = audit.findings.into_iter().filter(|f| f.name == name);
    let mut t = found
        .next()
        .ok_or("missing differentiable kernel")?
        .result?;
    if found.next().is_some() {
        return Err("expected an unambiguous differentiable kernel".into());
    }
    let p = t
        .primal
        .take()
        .ok_or("unsupported differentiated kernel layout")?;
    if p.layouts.len() != t.arguments.len() + t.rank.saturating_sub(1) {
        return Err("unsupported differentiated arguments".into());
    }
    Ok((t, p))
}

#[derive(Default)]
struct Builder(Vec<Instruction>);
impl Builder {
    fn op(&mut self, code: Code, dest: u32, left: u32, right: u32) {
        self.0.push(Instruction {
            code,
            dest,
            left,
            right,
        });
    }
    fn branch(&mut self, test: u32) -> usize {
        let pc = self.0.len();
        self.op(Code::BRANCH_ZERO, 0, test, 0);
        pc
    }
    fn patch(&mut self, at: usize) {
        let end = self.0.len() as u32;
        self.0[at].dest = end;
    }
}

fn build(
    mut p: Primal,
    arguments: Vec<Argument>,
    rank: usize,
    active: &[(usize, String)],
) -> Result<Product> {
    use Code::*;
    let mut extra = vec![];
    let mut gradients = BTreeMap::new();
    let mut seeds = BTreeMap::new();
    let mut stamps = BTreeMap::new();
    let mut replay = BTreeMap::new();
    for (i, arg) in arguments.iter().enumerate() {
        let slot = i as u32;
        if !arg.array {
            continue;
        }
        if p.layouts[i].access == Access::AtomicBits {
            return Err("bitwise atomics in an adjoint kernel".into());
        }
        p.layouts[i].access = Access::Input;
        let mut append = |x, access| {
            let id = p.layouts.len() as u32;
            p.layouts.push(Layout {
                rank: arg.rank as u32,
                width: arg.width as u32,
                access,
            });
            extra.push(x);
            id
        };
        let read = p.code.iter().any(|op| op.code == LOAD && op.left == slot);
        let store = p.code.iter().any(|op| op.code == STORE && op.left == slot);
        if store && read {
            if arg.ty != "f64"
                || p.code
                    .iter()
                    .any(|op| op.code == F_ATOMIC_ADD && op.left == slot)
            {
                return Err(format!("unsupported in-place adjoint of {}", arg.name));
            }
            // The same worker may read its latest store. Preserve both its
            // value and derivative until the next directional replay.
            let state: [u32; 3] = std::array::from_fn(|_| append(Extra::Replay(i), Access::Update));
            replay.insert(slot, state);
        }
        if !active
            .iter()
            .any(|(pos, field)| *pos == arg.position && field == arg.field.as_deref().unwrap_or(""))
        {
            continue;
        }
        if arg.ty != "f64" {
            return Err(format!("adjoints require float64 storage for {}", arg.name));
        }
        if arg.writable {
            seeds.insert(slot, append(Extra::Seed(i), Access::Input));
            if store {
                stamps.insert(slot, append(Extra::LastWrite(i), Access::Update));
            }
        }
        if read || store {
            gradients.insert(slot, append(Extra::Gradient(i), Access::Update));
        }
    }
    if gradients.is_empty() || seeds.is_empty() {
        return Err("an adjoint requires input gradients and output seeds".into());
    }
    // If each seeded output has at most one static store and no back
    // edge can revisit it, the first directional pass can also claim
    // ownership and consume seeds. Loops and overwrites need pass zero
    // to record the last dynamic store to each address.
    let single_write = stamps.is_empty()
        || (!p
            .code
            .iter()
            .enumerate()
            .any(|(pc, op)| matches!(op.code, JUMP | BRANCH_ZERO) && op.dest as usize <= pc)
            && stamps.keys().all(|&slot| {
                p.code
                    .iter()
                    .filter(|op| op.code == STORE && op.left == slot)
                    .count()
                    == 1
            }));
    let mut flags = BTreeMap::new();
    for &slot in stamps.keys() {
        flags.insert(slot, p.layouts.len() as u32);
        p.layouts.push(Layout {
            rank: 0,
            width: 1,
            access: Access::Input,
        });
    }
    let n = p.registers;
    let [zero, one, pass, reads, chosen, index, total, serial, x, y, z, flag, delta, term] =
        std::array::from_fn(|i| 2 * n + i as u32);
    let mut out = Builder::default();
    let literal = p.literals.len() as u32;
    p.literals.extend([0., 1.]);
    out.op(LITERAL, zero, literal, 0);
    out.op(LITERAL, one, literal + 1, 0);
    out.op(MOV, pass, if single_write { one } else { zero }, 0);
    let start = out.0.len() as u32;
    for register in [reads, chosen, index, total, serial] {
        out.op(MOV, register, zero, 0);
    }
    let mut labels = vec![];
    let mut jumps = vec![];
    let mut exits = vec![];
    for inst in p.code.iter().copied() {
        labels.push(out.0.len() as u32);
        let Instruction {
            code,
            dest: d,
            left: a,
            right: b,
        } = inst;
        let (dd, da, db) = (n + d, n + a, n + b);
        match code {
            END => {
                exits.push(out.0.len());
                out.op(JUMP, 0, 0, 0);
                continue;
            }
            BRANCH_ZERO | JUMP => {
                jumps.push(out.0.len());
                out.0.push(inst);
                continue;
            }
            BOUNDS | REQUIRE => {
                out.0.push(inst);
                continue;
            }
            LOAD if gradients.contains_key(&a) || replay.contains_key(&a) => {
                let mut done = None;
                if let Some(&[tag, value, tangent]) = replay.get(&a) {
                    out.op(LOAD, x, tag, b);
                    out.op(ADD, y, pass, one);
                    out.op(EQ, flag, x, y);
                    let initial = out.branch(flag);
                    out.op(LOAD, dd, tangent, b);
                    out.op(LOAD, d, value, b);
                    done = Some(out.0.len());
                    out.op(JUMP, 0, 0, 0);
                    out.patch(initial);
                }
                if gradients.contains_key(&a) {
                    out.op(ADD, reads, reads, one);
                    out.op(EQ, dd, reads, pass);
                    let skip = out.branch(dd);
                    out.op(MOV, index, b, 0);
                    let tag = p.literals.len() as u32;
                    p.literals.push(a as f64 + 1.);
                    out.op(LITERAL, chosen, tag, 0);
                    out.patch(skip);
                } else {
                    out.op(MOV, dd, zero, 0);
                }
                out.0.push(inst);
                if let Some(pc) = done {
                    out.patch(pc);
                }
                continue;
            }
            // Integer flags and counters have no cotangent. A reservation
            // whose return value controls later indexing cannot be replayed.
            I_ATOMIC_ADD | I_ATOMIC_MAX => continue,
            I_FETCH_INC | I_ATOMIC_MIN => {
                if p.code[labels.len()..].iter().any(|op| op.reads_register(d)) {
                    out.op(REQUIRE, zero, 0, 0);
                    out.op(MOV, d, zero, 0);
                    out.op(MOV, dd, zero, 0);
                }
                continue;
            }
            F_ATOMIC_MAX | F_ATOMIC_MIN => {
                if let Some(&seed) = seeds.get(&a) {
                    out.op(LOAD, x, a, b);
                    out.op(EQ, flag, x, d);
                    let skip = out.branch(flag);
                    out.op(LOAD, x, seed, b);
                    out.op(MUL, term, x, dd);
                    out.op(ADD, total, total, term);
                    out.patch(skip);
                }
                continue;
            }
            STORE | F_ATOMIC_ADD => {
                if let Some(&[tag, value, tangent]) = replay.get(&a) {
                    out.op(ADD, x, pass, one);
                    out.op(STORE, x, tag, b);
                    out.op(STORE, d, value, b);
                    out.op(STORE, dd, tangent, b);
                }
                let Some(&seed) = seeds.get(&a) else { continue };
                if code == STORE && single_write {
                    out.op(EQ, flag, pass, one);
                    let later = out.branch(flag);
                    out.op(STORE, one, stamps[&a], b);
                    out.op(LOAD, flag, flags[&a], zero);
                    let retained = out.branch(flag);
                    out.op(LOAD, x, seed, b);
                    out.op(NEG, y, x, 0);
                    out.op(F_ATOMIC_ADD, y, gradients[&a], b);
                    out.patch(retained);
                    out.patch(later);
                }
                if code == STORE && !single_write {
                    // Only the final assignment to an output affects its
                    // cotangent. Pass zero records dynamic write ordinals.
                    let stamp = stamps[&a];
                    out.op(ADD, serial, serial, one);
                    let first = out.branch(pass);
                    out.op(LOAD, x, stamp, b);
                    out.op(EQ, flag, x, serial);
                    let skip = out.branch(flag);
                    out.op(LOAD, x, seed, b);
                    out.op(MUL, term, x, dd);
                    out.op(ADD, total, total, term);
                    out.patch(skip);
                    let done = out.0.len();
                    out.op(JUMP, 0, 0, 0);
                    out.patch(first);
                    // Consume an owned seed once. A solver may reuse an
                    // external seed for another matrix-vector product.
                    out.op(LOAD, flag, flags[&a], zero);
                    let retained = out.branch(flag);
                    out.op(LOAD, x, stamp, b);
                    out.op(EQ, flag, x, zero);
                    let seen = out.branch(flag);
                    out.op(LOAD, x, seed, b);
                    out.op(NEG, y, x, 0);
                    out.op(F_ATOMIC_ADD, y, gradients[&a], b);
                    out.patch(seen);
                    out.patch(retained);
                    out.op(STORE, serial, stamp, b);
                    out.patch(done);
                } else {
                    out.op(LOAD, x, seed, b);
                    out.op(MUL, term, x, dd);
                    out.op(ADD, total, total, term);
                }
                continue;
            }
            MOV | FLOAT => out.op(MOV, dd, da, 0),
            NEG => out.op(NEG, dd, da, 0),
            ADD | SUB => out.op(code, dd, da, db),
            MUL => {
                out.op(MUL, x, da, b);
                out.op(MUL, y, a, db);
                out.op(ADD, dd, x, y);
            }
            DIV => {
                out.op(DIV, x, a, b);
                out.op(MUL, y, x, db);
                out.op(SUB, x, da, y);
                out.op(DIV, dd, x, b);
            }
            MIN | MAX | ABS => {
                let other = if code == ABS { zero } else { b };
                out.op(if code == MIN { LE } else { GE }, flag, a, other);
                let no = out.branch(flag);
                out.op(MOV, dd, da, 0);
                let done = out.0.len();
                out.op(JUMP, 0, 0, 0);
                out.patch(no);
                if code == ABS {
                    out.op(NEG, dd, da, 0)
                } else {
                    out.op(MOV, dd, db, 0)
                }
                out.patch(done);
            }
            SQRT | CBRT | ACOS | TAN | ATAN | LOG | EXP | SIN | COS | TANH | POW | POW32 => {
                // Avoid undefined products for a constant subexpression.
                out.op(MOV, delta, zero, 0);
                let skip = out.branch(da);
                match code {
                    SQRT => {
                        out.op(SQRT, x, a, 0);
                        out.op(ADD, y, x, x);
                        out.op(DIV, delta, da, y);
                    }
                    CBRT => {
                        out.op(CBRT, x, a, 0);
                        out.op(MUL, y, x, x);
                        out.op(ADD, x, y, y);
                        out.op(ADD, x, x, y);
                        out.op(DIV, delta, da, x);
                    }
                    ACOS => {
                        out.op(MUL, x, a, a);
                        out.op(SUB, y, one, x);
                        out.op(SQRT, x, y, 0);
                        out.op(NEG, y, da, 0);
                        out.op(DIV, delta, y, x);
                    }
                    ATAN => {
                        out.op(MUL, x, a, a);
                        out.op(ADD, x, x, one);
                        out.op(DIV, delta, da, x);
                    }
                    TAN => {
                        out.op(COS, x, a, 0);
                        out.op(MUL, x, x, x);
                        out.op(DIV, delta, da, x);
                    }
                    LOG => out.op(DIV, delta, da, a),
                    EXP | SIN => {
                        out.op(if code == EXP { EXP } else { COS }, x, a, 0);
                        out.op(MUL, delta, x, da);
                    }
                    COS => {
                        out.op(SIN, x, a, 0);
                        out.op(NEG, y, x, 0);
                        out.op(MUL, delta, y, da);
                    }
                    TANH => {
                        out.op(TANH, x, a, 0);
                        out.op(MUL, y, x, x);
                        out.op(SUB, x, one, y);
                        out.op(MUL, delta, x, da);
                    }
                    POW | POW32 => {
                        out.op(SUB, x, b, one);
                        out.op(code, y, a, x);
                        out.op(MUL, z, y, b);
                        out.op(MUL, delta, z, da);
                    }
                    _ => unreachable!(),
                }
                out.patch(skip);
                if matches!(code, POW | POW32) {
                    let skip = out.branch(db);
                    out.op(LOG, x, a, 0);
                    out.op(code, y, a, b);
                    out.op(MUL, z, x, y);
                    out.op(MUL, term, z, db);
                    out.op(ADD, delta, delta, term);
                    out.patch(skip);
                }
                out.op(MOV, dd, delta, 0);
            }
            LANE_GET | LANE_SET => out.op(code, dd, execution_ir::lanes((a >> 8) + n, a & 255)?, b),
            LOAD | LITERAL | TID | SIZE | FLOOR | FINITE | IS_NAN | NOT | INT | SHORT | BYTE
            | USHORT | EQ | NE | LT | LE | GT | GE | I_ADD | I_SUB | I_MUL | I_DIV | I_MOD
            | I_AND | I_OR | I_XOR | I_SHL | I_SHR | U_CAST | U_TO_INT | U_AND | U_OR | U_XOR
            | U_SHL | U_SHR => out.op(MOV, dd, zero, 0),
            _ => return Err(format!("unsupported adjoint operation {code:?}")),
        }
        out.0.push(inst);
    }
    for pc in jumps {
        out.0[pc].dest = labels[out.0[pc].dest as usize];
    }
    for pc in exits {
        out.patch(pc);
    }
    for (slot, dst) in gradients {
        let tag = p.literals.len() as u32;
        p.literals.push(slot as f64 + 1.);
        out.op(LITERAL, x, tag, 0);
        out.op(EQ, flag, chosen, x);
        let skip = out.branch(flag);
        out.op(F_ATOMIC_ADD, total, dst, index);
        out.patch(skip);
    }
    out.op(ADD, pass, pass, one);
    out.op(LE, flag, pass, reads);
    let done = out.branch(flag);
    out.op(JUMP, start, 0, 0);
    out.patch(done);
    out.op(END, 0, 0, 0);
    let (code, registers) = execution_ir::allocate(&out.0, term + 1, p.literals.len(), &p.layouts)?;
    Ok(Product {
        launch: Launch::default(),
        arguments,
        rank,
        code,
        registers,
        literals: p.literals,
        extra,
        atomic_i32: vec![],
        consume: flags.keys().map(|&slot| slot as usize).collect(),
    })
}
