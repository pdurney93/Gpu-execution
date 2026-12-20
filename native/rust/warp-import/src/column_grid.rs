// SPDX-License-Identifier: AGPL-3.0-only
//! Prove a one-to-one map from a linear worker to (row, column).
//! Every store stays on this vertical line. Horizontal neighbours may
//! only be read from immutable arrays, under a proven boundary predicate.
use super::*;
use ast::{BoolOp, CmpOp, Operator};
use std::ops::Range;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Edge {
    axis: usize,
    delta: i8,
}
struct Scan {
    body: Range<usize>,
    axis: [String; 3],
    valid: Vec<(Edge, Range<usize>)>,
}
pub(super) struct Plan {
    layers: String,
    width: String,
    height: Option<String>,
    scans: Vec<Scan>,
    neighbours: HashSet<String>,
}
pub(super) fn assignment(stmt: &Stmt) -> Option<(&str, &Expr)> {
    let Stmt::Assign(a) = stmt else {
        return None;
    };
    let [target] = a.targets.as_slice() else {
        return None;
    };
    Some((ident(target)?, &a.value))
}
pub(super) fn binary(e: &Expr, op: Operator) -> Option<(&Expr, &Expr)> {
    let Expr::BinOp(b) = e else {
        return None;
    };
    if b.op != op {
        return None;
    }
    Some((&b.left, &b.right))
}
fn unit(e: &Expr) -> bool {
    symbols::integer(e) == Some(1)
}
fn coordinate(e: &Expr, axis: &str) -> Option<i8> {
    if ident(e) == Some(axis) {
        return Some(0);
    }
    let Expr::BinOp(b) = e else {
        return None;
    };
    if ident(&b.left) != Some(axis) || !unit(&b.right) {
        return None;
    }
    match b.op {
        Operator::Add => Some(1),
        Operator::Sub => Some(-1),
        _ => None,
    }
}
pub(super) fn split<'a>(stmt: &'a Stmt, tid: &str, op: Operator) -> Option<(&'a str, &'a str)> {
    let (target, expr) = assignment(stmt)?;
    let (left, right) = binary(expr, op)?;
    if ident(left) != Some(tid) {
        return None;
    }
    Some((target, ident(right)?))
}
fn region(block: &[Stmt]) -> Option<Range<usize>> {
    Some(block.first()?.start().to_usize()..block.last()?.end().to_usize())
}
fn reverse<'a>(body: &'a [Stmt], levels: &str, index: &str) -> Option<&'a str> {
    let (key, value) = assignment(body.first()?)?;
    let (a, b) = binary(value, Operator::Sub)?;
    let (n, one) = binary(a, Operator::Sub)?;
    if ident(n) != Some(levels)
        || !unit(one)
        || ident(b) != Some(index)
        || !flow::Effects::of(body).stable(key)
    {
        return None;
    }
    Some(key)
}
fn typed_zero(e: &Expr) -> bool {
    let Expr::Call(call) = e else {
        return false;
    };
    matches!(warp(&call.func), Some("float64" | "float32"))
        && call.keywords.is_empty()
        && matches!(call.args.as_slice(),[value] if symbols::decimal(value)==Some(0.))
}
// If the edge arm unconditionally zeros a coefficient, the immediately
// following positive test proves that this edge was not taken.
fn positive_after<'a>(test: &ast::StmtIf, next: Option<&'a Stmt>) -> Option<&'a [Stmt]> {
    let [store] = test.body.as_slice() else {
        return None;
    };
    let (flag, value) = assignment(store)?;
    if !typed_zero(value) || !test.orelse.is_empty() {
        return None;
    }
    let Stmt::If(branch) = next? else {
        return None;
    };
    let Expr::Compare(c) = branch.test.as_ref() else {
        return None;
    };
    if c.ops.as_slice() != [CmpOp::Gt]
        || ident(&c.left) != Some(flag)
        || !matches!(c.comparators.as_slice(),[zero] if typed_zero(zero))
    {
        return None;
    }
    Some(&branch.body)
}
impl Plan {
    pub(super) fn detect(c: &Compiler<'_>, body: &[Stmt]) -> Option<Self> {
        let [tid] = c.indices.as_slice() else {
            return None;
        };
        let [first, second, rest @ ..] = body else {
            return None;
        };
        if c.ordered
            || c.single
            || c.expanded
            || c.fusing
            || c.scatter.is_some()
            || c.depth != 0
            || c.ranks.is_empty()
            || !c.vectors.is_empty()
            || !c.structures.is_empty()
            || !c.effects.stable(tid)
        {
            return None;
        }
        for rank in c.ranks.values() {
            if *rank != 3 {
                return None;
            }
        }
        let (x, cols) = split(first, tid, Operator::Mod)?;
        let (y, width) = split(second, tid, Operator::FloorDiv)?;
        if cols != width
            || !c.scalar_names.contains_key(cols)
            || !c.effects.stable(x)
            || !c.effects.stable(y)
        {
            return None;
        }
        let mut plan = Self {
            layers: String::new(),
            width: cols.into(),
            height: None,
            scans: vec![],
            neighbours: HashSet::new(),
        };
        for stmt in rest {
            let Stmt::For(f) = stmt else {
                continue;
            };
            let Expr::Call(r) = f.iter.as_ref() else {
                return None;
            };
            if ident(&r.func) != Some("range") || !r.keywords.is_empty() {
                return None;
            }
            let [limit] = r.args.as_slice() else {
                return None;
            };
            let levels = ident(limit)?;
            if !c.scalar_names.contains_key(levels)
                || !plan.layers.is_empty() && plan.layers != levels
            {
                return None;
            }
            plan.layers = levels.into();
            let index = ident(&f.target)?;
            if flow::Effects::of(&f.body).modifies(index) {
                return None;
            }
            let z = reverse(&f.body, levels, index).unwrap_or(index);
            let mut scan = Scan {
                body: region(&f.body)?,
                axis: [z.into(), y.into(), x.into()],
                valid: vec![],
            };
            plan.prove(c, &mut scan, &f.body);
            plan.scans.push(scan);
        }
        if plan.scans.is_empty() {
            return None;
        }
        Some(plan)
    }
    fn outside(&mut self, c: &Compiler<'_>, scan: &Scan, e: &Expr) -> Option<Edge> {
        let Expr::Compare(test) = e else {
            return None;
        };
        let [op] = test.ops.as_slice() else {
            return None;
        };
        let [right] = test.comparators.as_slice() else {
            return None;
        };
        for (axis, key) in scan.axis.iter().enumerate() {
            let Some(delta) = coordinate(&test.left, key) else {
                continue;
            };
            if (delta == 0 && *op == CmpOp::Eq || delta == -1 && *op == CmpOp::Lt)
                && expression::zero(right)
            {
                return Some(Edge { axis, delta: -1 });
            }
            if delta != 1 || *op != CmpOp::GtE {
                return None;
            }
            let upper = ident(right)?;
            if !c.scalar_names.contains_key(upper) {
                return None;
            }
            let expected = match axis {
                0 => self.layers.as_str(),
                1 => self.height.get_or_insert(upper.to_string()).as_str(),
                _ => self.width.as_str(),
            };
            if upper == expected {
                return Some(Edge { axis, delta });
            }
        }
        None
    }
    fn prove(&mut self, c: &Compiler<'_>, scan: &mut Scan, stmts: &[Stmt]) {
        for (i, stmt) in stmts.iter().enumerate() {
            let Stmt::If(test) = stmt else {
                continue;
            };
            let (guard, rest) = match test.test.as_ref() {
                Expr::BoolOp(b) if b.op == BoolOp::Or && b.values.len() > 1 => {
                    (&b.values[0], &b.values[1..])
                }
                e => (e, &[][..]),
            };
            if let Some(edge) = self.outside(c, scan, guard) {
                // The importer emits a real short-circuit for boolean OR.
                for e in rest {
                    scan.valid
                        .push((edge, e.start().to_usize()..e.end().to_usize()));
                }
                if let Some(block) = region(&test.orelse) {
                    scan.valid.push((edge, block));
                }
                if let Some(block) = positive_after(test, stmts.get(i + 1)).and_then(region) {
                    scan.valid.push((edge, block));
                }
            }
            self.prove(c, scan, &test.body);
            self.prove(c, scan, &test.orelse);
        }
    }
    pub(super) fn check(
        &mut self,
        name: &str,
        sub: &ast::ExprSubscript,
        write: bool,
    ) -> Result<()> {
        let at = sub.start().to_usize();
        let mut current = None;
        for scan in &self.scans {
            if scan.body.contains(&at) {
                current = Some(scan);
                break;
            }
        }
        let scan = current.ok_or("column access outside a proven layer range")?;
        let indices = items(&sub.slice);
        if indices.len() != 3 {
            return Err("column grid requires three indices".into());
        }
        for (axis, e) in indices.iter().enumerate() {
            let delta = coordinate(e, &scan.axis[axis]).ok_or("unknown column grid coordinate")?;
            if delta == 0 {
                continue;
            }
            if write {
                return Err("a column store must address the worker's current cell".into());
            }
            let edge = Edge { axis, delta };
            let mut protected = false;
            for (which, region) in &scan.valid {
                if edge == *which && region.contains(&at) {
                    protected = true;
                    break;
                }
            }
            if !protected {
                return Err("column neighbour read lacks a boundary guard".into());
            }
            if axis != 0 {
                self.neighbours.insert(name.to_owned());
            }
        }
        Ok(())
    }
    pub(super) fn declaration(&self, arg: &mut Argument) -> Result<String> {
        let id = &arg.name;
        if arg.writable && self.neighbours.contains(id) {
            return Err("horizontal neighbour of a mutable column".into());
        }
        let extra = match &self.height {
            Some(y) => format!(",v_{y}"),
            None => String::new(),
        };
        let mutable = if arg.writable { "mut " } else { "" };
        arg.layout = Layout::Shaped { rank: 3 };
        Ok(format!(
            "#[column_grid(v_{},v_{}{extra})] v_{id}:&{mutable}[{}]",
            self.layers, self.width, arg.ty
        ))
    }
}
