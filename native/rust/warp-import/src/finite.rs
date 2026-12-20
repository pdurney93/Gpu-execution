// SPDX-License-Identifier: AGPL-3.0-only
//! Ownership of small auxiliary output tables. Evaluate a restricted
//! integer function over a bounded worker domain, using the same function
//! selected by overload resolution. No user code runs during conversion.
use super::*;
use ast::{CmpOp, Operator};

pub(super) const DOMAIN: usize = 64;
type Table = [i32; DOMAIN];

#[derive(Default)]
struct Environment {
    values: HashMap<String, i32>,
}

impl Environment {
    fn integer(&self, e: &Expr) -> Option<i32> {
        if let Some(i) = symbols::integer(e) {
            return Some(i);
        }
        match e {
            Expr::Name(n) => self.values.get(n.id.as_str()).copied(),
            Expr::Call(call)
                if ident(&call.func) == Some("int")
                    && call.args.len() == 1
                    && call.keywords.is_empty() =>
            {
                self.integer(&call.args[0])
            }
            Expr::BinOp(bin) => {
                let a = self.integer(&bin.left)?;
                let b = self.integer(&bin.right)?;
                match bin.op {
                    Operator::Add => a.checked_add(b),
                    Operator::Sub => a.checked_sub(b),
                    Operator::Mult => a.checked_mul(b),
                    _ => None,
                }
            }
            _ => None,
        }
    }
    fn predicate(&self, e: &Expr) -> Option<bool> {
        match e {
            Expr::BoolOp(b) => {
                let all = b.op == ast::BoolOp::And;
                for v in &b.values {
                    if self.predicate(v)? != all {
                        return Some(!all);
                    }
                }
                Some(all)
            }
            Expr::Compare(c) if c.comparators.len() == 1 && c.ops.len() == 1 => {
                let a = self.integer(&c.left)?;
                let b = self.integer(&c.comparators[0])?;
                Some(match c.ops[0] {
                    CmpOp::Eq => a == b,
                    CmpOp::NotEq => a != b,
                    CmpOp::Lt => a < b,
                    CmpOp::LtE => a <= b,
                    CmpOp::Gt => a > b,
                    CmpOp::GtE => a >= b,
                    _ => return None,
                })
            }
            _ => None,
        }
    }
    fn assignments(&mut self, body: &[Stmt]) -> Option<()> {
        for stmt in body {
            match stmt {
                Stmt::Assign(a) if a.targets.len() == 1 => {
                    let name = ident(&a.targets[0])?;
                    let value = self.integer(&a.value)?;
                    self.values.insert(name.into(), value);
                }
                Stmt::If(branch) => {
                    let block = if self.predicate(&branch.test)? {
                        &branch.body
                    } else {
                        &branch.orelse
                    };
                    self.assignments(block)?;
                }
                _ => return None,
            }
        }
        Some(())
    }
}
fn evaluate(f: &ast::StmtFunctionDef) -> Option<Table> {
    let [arg] = f.args.args.as_slice() else {
        return None;
    };
    let (Stmt::Return(ret), body) = symbols::without_doc(&f.body).split_last()? else {
        return None;
    };
    let mut map = [0; DOMAIN];
    let mut env = Environment::default();
    for (index, slot) in map.iter_mut().enumerate() {
        env.values.clear();
        env.values.insert(arg.def.arg.to_string(), index as i32);
        env.assignments(body)?;
        *slot = env.integer(ret.value.as_deref()?)?;
    }
    Some(map)
}
#[derive(Default)]
pub(super) struct Analysis {
    functions: HashMap<usize, Table>,
    values: HashMap<String, Table>,
    guards: HashMap<String, String>,
    outputs: HashMap<String, Output>,
}
enum Output {
    Shift(usize),
    Auxiliary {
        domain: usize,
        owners: HashMap<usize, usize>,
    },
}
impl Analysis {
    pub fn observe(&mut self, call: &ast::ExprCall, f: &ast::StmtFunctionDef) {
        if let Some(map) = evaluate(f) {
            self.functions.insert(call.start().to_usize(), map);
        }
    }
    pub fn define(&mut self, key: &str, expr: &Expr, ty: Ty) {
        match expr {
            Expr::Call(call) if ty == "i32" => {
                if let Some(values) = self.functions.remove(&call.start().to_usize()) {
                    self.values.insert(key.into(), values);
                }
            }
            Expr::Compare(c)
                if ty == "bool"
                    && c.ops.as_slice() == [CmpOp::GtE]
                    && expression::zero(&c.comparators[0]) =>
            {
                if let Some(source) = ident(&c.left) {
                    if self.values.contains_key(source) {
                        self.guards.insert(key.into(), source.into());
                    }
                }
            }
            _ => {}
        }
    }
    pub fn assume(&self, e: &Expr, nonnegative: &mut HashSet<String>) {
        if let Some(id) = ident(e) {
            if let Some(name) = self.guards.get(id) {
                nonnegative.insert(name.clone());
            }
        }
    }
    pub fn pending(&self) -> bool {
        !self.outputs.is_empty()
    }
}
fn shifted(expr: &Expr) -> Option<(usize, &Expr)> {
    let Expr::BinOp(b) = expr else {
        return None;
    };
    if b.op != Operator::Add {
        return None;
    }
    let shift = usize::try_from(symbols::integer(&b.left)?).ok()?;
    Some((shift, &b.right))
}
impl Compiler<'_> {
    // Retain ordinary parallel code. The evaluator only supplies a proof
    // for the layout and never substitutes for the numeric kernel.
    pub(super) fn auxiliary_write(&mut self, name: &str, expr: &Expr) -> Result<bool> {
        if self.depth != 0
            || self.expanded
            || self.ordered
            || self.single
            || self.checked_single
            || self.tile_width.is_some()
        {
            return Ok(false);
        }
        let [worker] = self.indices.as_slice() else {
            return Ok(false);
        };
        let Some((base, term)) = shifted(expr) else {
            return Ok(false);
        };
        if ident(term) == Some(worker) {
            let entry = self
                .finite
                .outputs
                .entry(name.into())
                .or_insert(Output::Shift(base));
            if !matches!(entry,Output::Shift(previous) if *previous==base) {
                return Err("mixed output offsets cannot establish unique ownership".into());
            }
            return Ok(true);
        }
        let Expr::BinOp(scale) = term else {
            return Ok(false);
        };
        if scale.op != Operator::Mult || !(1..=DOMAIN).contains(&base) {
            return Ok(false);
        }
        let (Some(step), Some(key)) = (symbols::integer(&scale.left), ident(&scale.right)) else {
            return Ok(false);
        };
        let Some(slots) = self.finite.values.get(key) else {
            return Ok(false);
        };
        if step <= 0 || !self.bands.nonnegative.contains(key) {
            return Err("auxiliary slot needs a positive scale and nonnegative guard".into());
        }
        if !self.finite.outputs.contains_key(name) {
            self.finite.outputs.insert(
                name.into(),
                Output::Auxiliary {
                    domain: DOMAIN,
                    owners: HashMap::new(),
                },
            );
        }
        let Some(Output::Auxiliary { domain, owners }) = self.finite.outputs.get_mut(name) else {
            return Err("multiple output coordinate systems".into());
        };
        // The prefix is reserved for ordinary direct writes. No worker
        // can execute beyond that prefix, even when all slots are skipped.
        *domain = (*domain).min(base);
        for (i, &slot) in slots[..*domain].iter().enumerate() {
            if slot < 0 {
                continue;
            }
            let address = step
                .checked_mul(slot)
                .ok_or("auxiliary product overflows i32")?
                .checked_add(base as i32)
                .ok_or("auxiliary index overflows i32")? as usize;
            if let Some(previous) = owners.insert(address, i) {
                if previous != i {
                    return Err("auxiliary writes from different workers overlap".into());
                }
            }
        }
        Ok(true)
    }
    pub(super) fn output_check(&mut self, name: &str) -> Result<Option<String>> {
        let Some(policy) = self.finite.outputs.remove(name) else {
            return Ok(None);
        };
        if self.neighbours.contains(name)
            || self.slots.contains_key(name)
            || self.packed.contains_key(name)
            || self.segmented.contains_key(name)
            || self.partitions.contains_key(name)
            || self.tables.contains_key(name)
            || self.gathers.contains_key(name)
            || self.band_accesses.contains_key(name)
            || self.tile_width.is_some()
            || self.single
            || self.expanded
            || self.ordered
            || self.scatter.is_some()
            || !self.reductions.is_empty()
            || !self.line_check(name)?.is_empty()
        {
            return Err("incompatible access to a shifted output".into());
        }
        let check = match policy {
            Output::Shift(base) => {
                if self.direct.contains(name) {
                    return Err("cannot mix shifted and direct output writes".into());
                }
                format!("#[offset_span({base})] ")
            }
            Output::Auxiliary { domain, owners } => {
                let mut minimum = domain;
                for address in owners.keys() {
                    minimum = minimum.max(address + 1);
                }
                format!("#[worker_limit({domain})] #[minimum({minimum})] ")
            }
        };
        Ok(Some(format!("{check}#[covers(1)] ")))
    }
    pub(super) fn summary_column(&self, e: &Expr) -> Option<grid::Axis> {
        let [worker] = self.indices.as_slice() else {
            return None;
        };
        if self.depth != 0 || self.expanded {
            return None;
        }
        if ident(e) == Some(worker) {
            return Some(grid::Axis::Worker(0));
        }
        let (base, term) = shifted(e)?;
        let key = ident(term)?;
        if key == worker {
            return Some(grid::Axis::Shifted(base));
        }
        let slots = self.finite.values.get(key)?;
        if !self.bands.nonnegative.contains(key) {
            return None;
        }
        let mut width = 0;
        for &slot in slots {
            if slot >= 0 {
                let end = (base as i32).checked_add(slot)?;
                width = width.max(end as usize + 1);
            }
        }
        Some(grid::Axis::Small(width))
    }
}
