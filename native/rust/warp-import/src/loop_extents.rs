// SPDX-License-Identifier: AGPL-3.0-only
//! A strided loop may visit many elements per worker. Infer the *logical*
//! length from immutable launch inputs, including nested structure fields.
//! A nullable binding requires every access to share a proven uniform gate.
use super::*;

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Extent(String, Option<String>);
#[derive(Clone, PartialEq, Eq)]
pub(super) struct Requirement {
    extent: Extent,
    guard: Option<String>,
}
impl Requirement {
    pub(super) fn attribute(&self, arg: &mut Argument) -> String {
        let active = match &self.guard {
            Some(test) => {
                arg.layout = Layout::Optional;
                test.as_str()
            }
            None => {
                arg.layout = Layout::Shaped { rank: 1 };
                "true"
            }
        };
        let left = &self.extent.0;
        let right = match &self.extent.1 {
            Some(input) => format!("v_{input}"),
            None => "1i32".into(),
        };
        format!("#[loop_input({active},v_{left},{right})] ")
    }
}
impl Compiler<'_> {
    // Keep host-side launch requirements tied to immutable parameters.
    // An explicitly typed zero is exactly representable in both precisions.
    fn positive_scalar(&self, c: &ast::ExprCompare) -> Option<String> {
        if self.depth != 0 || c.ops.as_slice() != [ast::CmpOp::Gt] {
            return None;
        }
        let id = ident(&c.left)?;
        if !self.params.contains(id) || self.effects.modifies(id) {
            return None;
        }
        let [Expr::Call(zero)] = c.comparators.as_slice() else {
            return None;
        };
        let [value] = zero.args.as_slice() else {
            return None;
        };
        if !zero.keywords.is_empty() || symbols::decimal(value) != Some(0.0) {
            return None;
        }
        let ty = match (self.locals.get(id), warp(&zero.func)) {
            (Some(&"f64"), Some("float64")) => "f64",
            (Some(&"f32"), Some("float32")) => "f32",
            _ => return None,
        };
        Some(format!("v_{id}>0{ty}"))
    }
    pub(super) fn uniform_test(&self, test: &Expr) -> Option<String> {
        // Boolean launch parameters use an i32 at the Rust ABI. The
        // kernel and the argument check must use the same truth test.
        if let Some(id) = ident(test) {
            if self.depth == 0
                && self.params.contains(id)
                && self.locals.get(id) == Some(&"bool")
                && !self.effects.modifies(id)
            {
                return Some(format!("v_{id}!=0i32"));
            }
        }
        // A condition on a rank-one leading extent is fixed for this
        // dispatch. Retain the source binding so a sibling input guarded
        // by the same condition is required exactly when its branch runs.
        if let Some(grid::Axis::Dimension(key, 1, 0)) = self.grid_extent(test) {
            return Some(format!("!v_{key}.is_empty()"));
        }
        if let Expr::Compare(c) = test {
            if let Some(guard) = self.positive_scalar(c) {
                return Some(guard);
            }
            if let Some(grid::Axis::Dimension(key, 1, 0)) = self.grid_extent(&c.left) {
                if c.comparators.len() == 1 && expression::zero(&c.comparators[0]) {
                    match c.ops.as_slice() {
                        [ast::CmpOp::Gt | ast::CmpOp::NotEq] => {
                            return Some(format!("!v_{key}.is_empty()"))
                        }
                        [ast::CmpOp::Eq] => return Some(format!("v_{key}.is_empty()")),
                        _ => {}
                    }
                }
            }
        }
        let Expr::BoolOp(b) = test else {
            return self.scalar_test(test);
        };
        let mut parts = vec![];
        for v in &b.values {
            let part = self.uniform_test(v)?;
            parts.push(format!("({part})"));
        }
        let join = if b.op == ast::BoolOp::And {
            " && "
        } else {
            " || "
        };
        Some(parts.join(join))
    }
    fn factor(&self, e: &Expr) -> Option<String> {
        if let Some(key) = ident(e) {
            if self.effects.modifies(key) {
                return None;
            }
            return self.scalar_names.get(key).cloned();
        }
        if !matches!(e, Expr::Attribute(_)) {
            return None;
        }
        let name = self.reference(e)?;
        if self.locals.get(&name) == Some(&"i32") {
            Some(name)
        } else {
            None
        }
    }
    fn extent(&self, e: &Expr) -> Option<Extent> {
        if let Some(key) = ident(e) {
            if let Some(area) = self.extent_vars.get(key) {
                return Some(area.clone());
            }
        }
        if let Expr::BinOp(op) = e {
            if op.op != ast::Operator::Mult {
                return None;
            }
            return Some(Extent(
                self.factor(&op.left)?,
                Some(self.factor(&op.right)?),
            ));
        }
        Some(Extent(self.factor(e)?, None))
    }
    pub(super) fn observe_extent(&mut self, dst: &Expr, value: &Expr) {
        let Some(key) = ident(dst) else { return };
        if self.effects.stable(key) && !self.params.contains(key) {
            if let Some(area) = self.extent(value) {
                self.extent_vars.insert(key.into(), area);
            }
        }
    }
    pub(super) fn enter_extent(
        &mut self,
        index: &str,
        bounds: &[Expr],
        upper: &Expr,
        body: &[Stmt],
    ) {
        if self.indices.len() != 1 || flow::Effects::of(body).modifies(index) {
            return;
        }
        if bounds.len() == 2 {
            let start = &bounds[0];
            if !is_tid(start)
                && ident(start) != Some(&self.indices[0])
                && self.constant_index(start).is_none()
            {
                return;
            }
        }
        if let Some(area) = self.extent(upper) {
            self.loop_ranges.insert(index.into(), area);
        }
    }
    pub(super) fn observe_loop_read(&mut self, key: &str, index: &Expr) {
        let bound = match ident(index) {
            Some(i) => self.loop_ranges.get(i),
            None => None,
        };
        let current = match bound {
            Some(extent) => Some(Requirement {
                extent: extent.clone(),
                guard: self.branch.clone(),
            }),
            None => None,
        };
        let prior = self.loop_reads.entry(key.into()).or_insert(current.clone());
        if *prior != current {
            *prior = None;
        }
    }
}
