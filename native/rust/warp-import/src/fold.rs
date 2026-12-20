// SPDX-License-Identifier: AGPL-3.0-only
//! Group equal destination rows without a per-cell contribution matrix.
//! Accept one exact data flow: a fixed-width accumulator, a direct row
//! store at full span, or per-component guarded sums into the same row.
use super::*;
use ast::{CmpOp, Operator};

#[derive(Debug)]
pub(super) struct Fold {
    pub span: String,
    pub width: String,
    pub destination: String,
    pub columns: usize,
    total: String,
}
fn lane(expr: &Expr, index: &str) -> Option<String> {
    let Expr::Subscript(s) = expr else {
        return None;
    };
    if ident(&s.slice) != Some(index) {
        return None;
    }
    Some(ident(&s.value)?.into())
}
fn zero(expr: &Expr) -> bool {
    matches!(expr,Expr::Call(c) if warp(&c.func)==Some("float64") && c.keywords.is_empty()
        && matches!(c.args.as_slice(),[v] if symbols::decimal(v)==Some(0.)))
}
impl Compiler<'_> {
    fn fold_plan(&self, body: &[Stmt], f: &ast::StmtFor) -> Option<Fold> {
        let [thread] = self.indices.as_slice() else {
            return None;
        };
        let Expr::Call(range) = f.iter.as_ref() else {
            return None;
        };
        let [count] = range.args.as_slice() else {
            return None;
        };
        let columns = self.constant_index(count)?;
        let index = ident(&f.target)?;
        if ident(&range.func) != Some("range")
            || !range.keywords.is_empty()
            || !(2..=16).contains(&columns)
            || !f.orelse.is_empty()
            || self.locals.contains_key(index)
        {
            return None;
        }
        let [Stmt::If(branch)] = f.body.as_slice() else {
            return None;
        };
        let Expr::Compare(test) = branch.test.as_ref() else {
            return None;
        };
        if test.ops.as_slice() != [CmpOp::Eq] {
            return None;
        }
        let span = ident(&test.left)?;
        let width = ident(&test.comparators[0])?;
        for arg in [span, width] {
            if !self.params.contains(arg) || self.locals.get(arg) != Some(&"i32") {
                return None;
            }
        }
        let [Stmt::Assign(direct)] = branch.body.as_slice() else {
            return None;
        };
        let [Expr::Subscript(out)] = direct.targets.as_slice() else {
            return None;
        };
        let [row, col] = items(&out.slice) else {
            return None;
        };
        let destination = self.reference(&out.value)?;
        if ident(row) != Some(thread)
            || ident(col) != Some(index)
            || self.ranks.get(&destination) != Some(&2)
            || self.arrays.get(&destination) != Some(&"f64")
        {
            return None;
        }
        let total = lane(&direct.value, index)?;
        let [Stmt::If(other)] = branch.orelse.as_slice() else {
            return None;
        };
        let Expr::Compare(condition) = other.test.as_ref() else {
            return None;
        };
        if !other.orelse.is_empty()
            || condition.ops.as_slice() != [CmpOp::NotEq]
            || lane(&condition.left, index)? != total
            || !zero(&condition.comparators[0])
        {
            return None;
        }
        let [Stmt::Expr(statement)] = other.body.as_slice() else {
            return None;
        };
        let Expr::Call(call) = statement.value.as_ref() else {
            return None;
        };
        let [dest, Expr::BinOp(div), column, expr] = call.args.as_slice() else {
            return None;
        };
        if warp(&call.func) != Some("atomic_add")
            || !call.keywords.is_empty()
            || self.reference(dest)? != destination
            || lane(expr, index)? != total
            || ident(column) != Some(index)
            || div.op != Operator::FloorDiv
            || ident(&div.right) != Some(width)
        {
            return None;
        }
        let start = ident(&div.left)?;
        let Some(Stmt::Assign(base)) = body.first() else {
            return None;
        };
        let Expr::BinOp(mul) = &*base.value else {
            return None;
        };
        if base.targets.len() != 1
            || ident(&base.targets[0]) != Some(start)
            || !self.effects.stable(start)
            || mul.op != Operator::Mult
            || ident(&mul.left) != Some(thread)
            || ident(&mul.right) != Some(span)
        {
            return None;
        }
        Some(Fold {
            span: span.into(),
            width: width.into(),
            destination,
            columns,
            total,
        })
    }

    pub(super) fn fold_groups(&mut self, stmts: &[Stmt]) -> Result<Option<String>> {
        let [body @ .., Stmt::For(f)] = stmts else {
            return Ok(None);
        };
        if self.ordered || self.expanded || self.checked_single {
            return Ok(None);
        }
        let Some(plan) = self.fold_plan(body, f) else {
            return Ok(None);
        };
        if flow::Effects::of(body).exits {
            return Err("early return bypasses a grouped reduction".into());
        }
        let work = self.statements(body)?;
        let Fold {
            span,
            width,
            destination,
            columns,
            total,
        } = &plan;
        if self.indexed.contains(destination)
            || self.uniform.contains(destination)
            || self.slots.contains_key(destination)
            || self.writes.contains(destination)
            || !self.reductions.is_empty()
            || self.products.get(total) != Some(columns)
            || self.single
            || !self.has_partition_span(span)
        {
            return Err("expected independent partials and separate grouped output".into());
        }
        for id in &self.writes.all {
            if !self.partitions.contains_key(id) {
                return Err("grouped side effects need disjoint partitions".into());
            }
        }
        self.axes.insert((destination.clone(), 1));
        self.writes.insert(destination.clone());
        let mut init = String::new();
        let mut step = String::new();
        let mut store = String::new();
        for k in 0..*columns {
            let value = values::lane_name(total, k);
            if self.locals.get(&value) != Some(&"f64") {
                return Err("expected initialized FP64 channels".into());
            }
            let acc = format!("group_sum_{k}");
            let at = format!("v_{destination}[(group_row+{k}i32) as usize]");
            init.push_str(&format!(
                "let mut {acc}=0f64;if v_{span}!=v_{width} {{{acc}={at};}}\n"
            ));
            step.push_str(&format!("if v_{span}==v_{width} {{{acc}=v_{value};}}else if v_{value}!=0f64 {{{acc}+=v_{value};}}\n"));
            store.push_str(&format!("{at}={acc};\n"));
        }
        let tid = &self.indices[0];
        let code = format!(
            "let group_row=(tid_0 as i32)*size_{destination}_1;
            let group_count=v_{width}/v_{span};
            let group_first=(tid_0 as i32)*group_count;
            let group_len=i32::min(group_count,len_0-group_first);
            {init}
            for group_lane in 0i32..group_len {{
                let v_{tid}=group_first+group_lane;
                let tid_0=v_{tid} as usize;
                {work}{step}
            }}
            {store}"
        );
        self.grouped = Some(plan);
        Ok(Some(code))
    }
}
