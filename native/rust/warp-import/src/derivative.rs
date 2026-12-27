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
}

pub struct Product {
    pub arguments: Vec<Argument>,
    pub rank: usize,
    pub code: Vec<u32>,
    pub registers: u32,
    pub literals: Vec<f64>,
    /// In binding order after the primal parameters and trailing extents.
    pub extra: Vec<Extra>,
}

#[derive(Clone, Copy)]
pub enum Extra {
    Seed(usize),
    Gradient(usize),
    LastWrite(usize),
}

pub fn product(
    path: &std::path::Path,
    source: &str,
    name: &str,
    precision: Option<&str>,
    roots: Option<&str>,
    active: &[(usize, String)],
) -> Result<Product> {
    let audit = audit_module(
        Some(path),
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
    let t = found
        .next()
        .ok_or("missing differentiable kernel")?
        .result?;
    if found.next().is_some() {
        return Err("expected an unambiguous differentiable kernel".into());
    }
    let p = t.primal.ok_or("unsupported differentiated kernel layout")?;
    if p.layouts.len() != t.arguments.len() + t.rank.saturating_sub(1) {
        return Err("unsupported differentiated arguments".into());
    }
    build(p, t.arguments, t.rank, active)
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
    for (i, arg) in arguments.iter().enumerate() {
        let slot = i as u32;
        if !arg.array {
            continue;
        }
        if !matches!(p.layouts[i].access, Access::Input | Access::Update) {
            return Err("integer atomics in an adjoint kernel".into());
        }
        p.layouts[i].access = Access::Input;
        if arg.writable && p.code.iter().any(|op| op.code == LOAD && op.left == slot) {
            return Err(format!(
                "cannot differentiate an in-place update of {}",
                arg.name
            ));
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
        if arg.writable {
            seeds.insert(slot, append(Extra::Seed(i), Access::Input));
            if p.code.iter().any(|op| op.code == STORE && op.left == slot) {
                stamps.insert(slot, append(Extra::LastWrite(i), Access::Update));
            }
        } else {
            gradients.insert(slot, append(Extra::Gradient(i), Access::Update));
        }
    }
    if gradients.is_empty() || seeds.is_empty() {
        return Err("an adjoint requires input gradients and output seeds".into());
    }
    let n = p.registers;
    let [zero, one, pass, reads, chosen, index, total, serial, x, y, z, flag, delta, term] =
        std::array::from_fn(|i| 2 * n + i as u32);
    let mut out = Builder::default();
    let literal = p.literals.len() as u32;
    p.literals.extend([0., 1.]);
    out.op(LITERAL, zero, literal, 0);
    out.op(LITERAL, one, literal + 1, 0);
    out.op(MOV, pass, zero, 0);
    let start = out.0.len() as u32;
    for register in [reads, chosen, index, total, serial] {
        out.op(MOV, register, zero, 0);
    }
    let mut labels = vec![];
    let mut jumps = vec![];
    let mut exits = vec![];
    for inst in p.code {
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
            BOUNDS => {
                out.0.push(inst);
                continue;
            }
            LOAD if gradients.contains_key(&a) => {
                out.op(ADD, reads, reads, one);
                out.op(EQ, dd, reads, pass);
                let skip = out.branch(dd);
                out.op(MOV, index, b, 0);
                let tag = p.literals.len() as u32;
                p.literals.push(a as f64 + 1.);
                out.op(LITERAL, chosen, tag, 0);
                out.patch(skip);
            }
            STORE | F_ATOMIC_ADD => {
                let Some(&seed) = seeds.get(&a) else { continue };
                if code == STORE {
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
            SQRT | LOG | EXP | SIN | COS | TANH | POW => {
                // Avoid undefined products for a constant subexpression.
                out.op(MOV, delta, zero, 0);
                let skip = out.branch(da);
                match code {
                    SQRT => {
                        out.op(SQRT, x, a, 0);
                        out.op(ADD, y, x, x);
                        out.op(DIV, delta, da, y);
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
                    POW => {
                        out.op(SUB, x, b, one);
                        out.op(POW, y, a, x);
                        out.op(MUL, z, y, b);
                        out.op(MUL, delta, z, da);
                    }
                    _ => unreachable!(),
                }
                out.patch(skip);
                if code == POW {
                    let skip = out.branch(db);
                    out.op(LOG, x, a, 0);
                    out.op(POW, y, a, b);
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
        arguments,
        rank,
        code,
        registers,
        literals: p.literals,
        extra,
    })
}
