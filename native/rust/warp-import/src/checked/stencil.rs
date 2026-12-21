// SPDX-License-Identifier: AGPL-3.0-only
//! Recover a pointwise stencil from a counted native loop. Collapse
//! disjoint batches to one invocation per element only for full coverage.
//! Require equal, disjoint storage. Writes and reads of writable arrays
//! must use the cursor. A neighbour read needs the matching lexical guard.
//! Every other pattern keeps the original transactional implementation.
use super::{Argument, Builder, Code, Instruction};
use std::collections::BTreeSet;
use std::fmt::Write;

#[derive(Clone, Copy, PartialEq)]
enum Term {
    Unknown,
    Literal(f64),
    Scalar(usize),
    Count,
    Worker,
    First(usize),
    Next(usize),
    Remaining(usize),
    Tail(usize),
    Limit(usize),
    Cursor,
    Before(Offset),
    After(Offset),
    Interior(Offset),
    Predicate(Gate),
    Real(u32),
}

#[derive(Clone, Copy, PartialEq)]
enum Offset {
    Constant(i32),
    Scalar(usize),
}
#[derive(Clone, Copy, PartialEq)]
enum Gate {
    Lower(Offset),
    Upper(Offset),
}

impl Offset {
    fn rust(self) -> String {
        match self {
            Self::Constant(k) => format!("{k}i32"),
            Self::Scalar(k) => format!("arg_{k}"),
        }
    }
}

impl Term {
    fn offset(self, args: &[Argument]) -> Option<Offset> {
        match self {
            Self::Literal(k) if k >= 0. && k <= i32::MAX as f64 && k == k.floor() => {
                Some(Offset::Constant(k as i32))
            }
            Self::Scalar(k) if args.get(k)?.ty == "i32" => Some(Offset::Scalar(k)),
            _ => None,
        }
    }
    fn batch(self) -> Option<usize> {
        if let Self::Literal(k) = self {
            if (1.0..=i32::MAX as f64).contains(&k) && k == k.floor() {
                return Some(k as usize);
            }
        }
        None
    }
    fn real(self, args: &[Argument]) -> Option<String> {
        Some(match self {
            Self::Literal(x) if x.is_finite() => format!("({x:?}f64)"),
            Self::Real(r) => format!("r{r}"),
            Self::Scalar(k) if args.get(k)?.ty == "f64" => format!("arg_{k}"),
            _ => return None,
        })
    }
    fn address(self, writable: bool, gate: Option<Gate>) -> Option<String> {
        Some(match self {
            Self::Cursor => "i".into(),
            Self::Before(k) if !writable && gate == Some(Gate::Lower(k)) => {
                format!("(i-{})", k.rust())
            }
            Self::After(k) if !writable && gate == Some(Gate::Upper(k)) => {
                format!("(i+{})", k.rust())
            }
            _ => return None,
        })
    }
}

// Prologue values are symbolic. Follow only a statically selected branch.
// All int32 products and the last partial batch are checked at launch.
fn prefix(
    b: &Builder,
    args: &[Argument],
    head: usize,
    terms: &mut [Term],
    lengths: &mut BTreeSet<usize>,
) -> Option<()> {
    use Code::*;
    use Term::*;
    let mut pc = 0;
    while pc < head {
        let Instruction {
            code,
            dest,
            left,
            right,
        } = b.instructions[pc];
        let x = terms.get(left as usize).copied().unwrap_or(Unknown);
        let y = terms.get(right as usize).copied().unwrap_or(Unknown);
        let key = left as usize;
        let value = match code {
            LITERAL => Literal(*b.constants.get(key)?),
            LOAD if !args.get(key)?.array && y == Literal(0.) => Scalar(key),
            SIZE if args.get(key)?.array && right == 0 => Count,
            TID => Worker,
            MOV => x,
            JUMP | BRANCH_ZERO => {
                if dest as usize <= pc || dest as usize > head {
                    return None;
                }
                pc = if code == JUMP || x == Literal(0.) {
                    dest as usize
                } else if x == Literal(1.) {
                    pc + 1
                } else {
                    return None;
                };
                continue;
            }
            I_MUL if x == Worker => First(y.batch()?),
            I_MUL if y == Worker => First(x.batch()?),
            I_SUB if x == Count => match y {
                First(n) => Remaining(n),
                _ => return None,
            },
            MIN => match (x, y) {
                (k, Remaining(n)) if k.batch()? == n => Tail(n),
                (Next(n), Count) => Limit(n),
                (Next(n), Scalar(k)) if args.get(k)?.ty == "i32" => {
                    lengths.insert(k);
                    Limit(n)
                }
                _ => return None,
            },
            I_ADD => match (x, y) {
                (First(n), Tail(m)) if n == m => Limit(n),
                (First(n), k) if k.batch()? == n => Next(n),
                _ => return None,
            },
            _ => return None,
        };
        *terms.get_mut(dest as usize)? = value;
        pc += 1;
    }
    Some(())
}

struct Body {
    code: String,
    declarations: BTreeSet<u32>,
    distances: BTreeSet<usize>,
    largest: i32,
}

impl Body {
    fn offset(&mut self, t: Term, args: &[Argument]) -> Option<Offset> {
        let step = t.offset(args)?;
        match step {
            Offset::Constant(k) => self.largest = self.largest.max(k),
            Offset::Scalar(k) => {
                self.distances.insert(k);
            }
        }
        Some(step)
    }
    fn emit(
        &mut self,
        b: &Builder,
        args: &[Argument],
        terms: &mut [Term],
        start: usize,
        end: usize,
    ) -> Option<()> {
        use Code::*;
        use Term::*;
        let mut gate = None;
        let mut exit = 0;
        for pc in start..end {
            if exit == pc {
                self.code.push_str("}\n");
                gate = None;
            }
            let Instruction {
                code,
                dest,
                left,
                right,
            } = b.instructions[pc];
            let key = left as usize;
            let x = terms.get(key).copied().unwrap_or(Unknown);
            let y = terms.get(right as usize).copied().unwrap_or(Unknown);
            let mut expression = None;
            let value = match code {
                LITERAL => Literal(*b.constants.get(key)?),
                I_SUB if x == Cursor => Before(self.offset(y, args)?),
                I_SUB if x == Count => Interior(self.offset(y, args)?),
                I_ADD if x == Cursor => After(self.offset(y, args)?),
                GT if x == Cursor && y == Literal(0.) => {
                    Predicate(Gate::Lower(Offset::Constant(1)))
                }
                GE if x == Cursor => Predicate(Gate::Lower(self.offset(y, args)?)),
                LT => match (x, y) {
                    (After(step), Count) | (Cursor, Interior(step)) => Predicate(Gate::Upper(step)),
                    _ => return None,
                },
                BRANCH_ZERO => {
                    if gate.is_some() || dest as usize <= pc || dest as usize > end {
                        return None;
                    }
                    let Predicate(test) = x else {
                        return None;
                    };
                    let condition = match test {
                        Gate::Lower(k) => format!("i>={}", k.rust()),
                        Gate::Upper(k) => format!("i<count-{}", k.rust()),
                    };
                    writeln!(self.code, "if {condition} {{").ok()?;
                    exit = dest as usize;
                    gate = Some(test);
                    continue;
                }
                BOUNDS | LOAD | STORE => {
                    let arg = args.get(key)?;
                    if !arg.array {
                        return None;
                    }
                    let address = if code == BOUNDS {
                        if right != 0 {
                            return None;
                        }
                        *terms.get(dest as usize)?
                    } else {
                        y
                    };
                    let at = address.address(arg.writable, gate)?;
                    if code == BOUNDS {
                        continue;
                    }
                    if code == STORE {
                        if !arg.writable {
                            return None;
                        }
                        let value = terms.get(dest as usize)?.real(args)?;
                        writeln!(self.code, "arg_{key}[{at} as usize]={value};").ok()?;
                        continue;
                    }
                    expression = Some(format!("arg_{key}[{at} as usize]"));
                    Real(dest)
                }
                MOV => {
                    expression = Some(x.real(args)?);
                    Real(dest)
                }
                ADD | SUB | MUL => {
                    let op = match code {
                        ADD => '+',
                        SUB => '-',
                        _ => '*',
                    };
                    expression = Some(format!("{} {op} {}", x.real(args)?, y.real(args)?));
                    Real(dest)
                }
                _ => return None,
            };
            if let Some(expr) = expression {
                self.declarations.insert(dest);
                writeln!(self.code, "r{dest}={expr};").ok()?;
            }
            *terms.get_mut(dest as usize)? = value;
        }
        if exit == end {
            self.code.push_str("}\n");
        }
        Some(())
    }
}

pub(super) fn render(b: &Builder, args: &[Argument], name: &str) -> Option<(String, String)> {
    use Code::*;
    use Term::*;
    if !b.restricted_pointers
        || b.rank != 1
        || b.host_flag
        || b.instructions.len() > 512
        || args.len() != b.storage.len()
    {
        return None;
    }
    let [prefix_and_body @ .., inc, back, done] = b.instructions.as_slice() else {
        return None;
    };
    if inc.code != I_ADD || inc.left != inc.dest || back.code != JUMP || done.code != END {
        return None;
    }
    let head = back.dest as usize;
    let test = b.instructions.get(head)?;
    let branch = b.instructions.get(head + 1)?;
    if test.code != LT
        || test.left != inc.dest
        || branch.code != BRANCH_ZERO
        || branch.left != test.dest
        || branch.dest as usize != b.instructions.len() - 1
        || head + 2 >= prefix_and_body.len()
    {
        return None;
    }
    let mut terms = vec![Unknown; b.next as usize];
    let mut lengths = BTreeSet::new();
    prefix(b, args, head, &mut terms, &mut lengths)?;
    let First(batch) = terms[test.left as usize] else {
        return None;
    };
    if terms[test.right as usize] != Limit(batch) || terms[inc.right as usize] != Literal(1.) {
        return None;
    }
    terms[test.left as usize] = Cursor;
    let mut body = Body {
        code: String::new(),
        declarations: BTreeSet::new(),
        distances: BTreeSet::new(),
        largest: 0,
    };
    body.emit(b, args, &mut terms, head + 2, prefix_and_body.len())?;
    if terms[inc.left as usize] != Cursor
        || terms[inc.right as usize] != Literal(1.)
        || terms[test.right as usize] != Limit(batch)
    {
        return None;
    }
    let mut signature = String::new();
    let mut bindings = String::new();
    let mut guard = String::new();
    let mut count = None;
    for (i, a) in args.iter().enumerate() {
        let id = &a.name;
        if a.array {
            if a.rank != 1 || a.width != 1 || a.ty != "f64" {
                return None;
            }
            let access = if a.writable {
                count = Some(format!("v_{id}.len()"));
                write!(guard, " && v_{id}.len()==count").ok()?;
                write!(bindings, ",v_{id}").ok()?;
                "mut "
            } else {
                write!(guard, " && matches!(v_{id},Some(buf) if buf.len()==count)").ok()?;
                write!(bindings, ",v_{id}.unwrap()").ok()?;
                ""
            };
            write!(signature, ",arg_{i}:&{access}[f64]").ok()?;
        } else {
            if !matches!(a.ty, "i32" | "f64") {
                return None;
            }
            write!(signature, ",arg_{i}:{}", a.ty).ok()?;
            write!(bindings, ",v_{id}").ok()?;
            if lengths.contains(&i) {
                write!(guard, " && v_{id}==count as i32").ok()?;
            }
            if body.distances.contains(&i) {
                write!(
                    guard,
                    " && v_{id}>=0 && v_{id} as usize<=i32::MAX as usize-count"
                )
                .ok()?;
            }
        }
    }
    let count = count?;
    let mut code = String::new();
    for d in &body.declarations {
        writeln!(code, "let mut r{d}=0f64;").ok()?;
    }
    code.push_str(&body.code);
    let largest = body.largest;
    let kernel = format!("__stencil_{name}");
    let source = format!(
        "#[gpu_execution::kernel]
    #[allow(unused_mut,unused_assignments,unused_variables,unused_parens,non_snake_case)]
    fn {kernel}(tid:usize,#[extent(0)] count:i32{signature}){{let i=tid as i32;{code}}}\n"
    );
    let launch = format!(
        "let count={count};
        if aliases.is_empty() && count>0 && count<=i32::MAX as usize-{largest}usize
            && n<=i32::MAX as usize/{batch} && n>=count.div_ceil({batch}) {guard} {{
            {kernel}(device,count{bindings})?;
            gpu_execution::checked::submitted_stencil();
            return Ok(());
        }}\n"
    );
    Some((source, launch))
}
