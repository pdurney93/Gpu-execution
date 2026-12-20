// SPDX-License-Identifier: AGPL-3.0-only
//! Small indexed histograms. Only lower a computed bin when every return
//! path of a unique helper proves a small nonnegative integral lane. The
//! reduction wrapper validates the entire interval before dispatch.
use super::*;

#[derive(Default)]
struct Definitions<'a> {
    bindings: HashMap<&'a str, Vec<&'a Expr>>,
    invalid: HashSet<&'a str>,
    exits: Vec<&'a Expr>,
}

impl<'a> Definitions<'a> {
    fn collect(&mut self, body: &'a [Stmt]) -> Option<()> {
        for stmt in body {
            match stmt {
                Stmt::If(test) => {
                    self.collect(&test.body)?;
                    self.collect(&test.orelse)?;
                }
                Stmt::Assign(set) if set.targets.len() == 1 => {
                    if let Some(key) = ident(&set.targets[0]) {
                        self.bindings.entry(key).or_default().push(&set.value);
                    } else if !matches!(set.targets[0], Expr::Subscript(_)) {
                        return None;
                    }
                }
                Stmt::AugAssign(set) => {
                    if let Some(key) = ident(&set.target) {
                        self.invalid.insert(key);
                    } else if !matches!(set.target.as_ref(), Expr::Subscript(_)) {
                        return None;
                    }
                }
                Stmt::Return(ret) => self.exits.push(ret.value.as_deref()?),
                _ => return None,
            }
        }
        Some(())
    }
    fn bound(&self, expr: &Expr, budget: &mut usize) -> Option<usize> {
        *budget = budget.checked_sub(1)?;
        if let Some(id) = ident(expr) {
            if self.invalid.contains(id) {
                return None;
            }
            let mut upper = 0;
            for definition in self.bindings.get(id)? {
                upper = upper.max(self.bound(definition, budget)?);
            }
            return Some(upper);
        }
        let mut literal = expr;
        if let Expr::Call(call) = expr {
            if !matches!(warp(&call.func), Some("float32" | "float64" | "int32"))
                || call.args.len() != 1
                || !call.keywords.is_empty()
            {
                return None;
            }
            literal = &call.args[0];
        }
        let n = match symbols::decimal(literal) {
            Some(value) => value,
            None => f64::from(symbols::integer(literal)?),
        };
        if n.fract() == 0.0 && (0.0..=7.0).contains(&n) {
            Some(n as usize)
        } else {
            None
        }
    }
    fn lane(&self, component: usize) -> Option<usize> {
        if self.exits.is_empty() {
            return None;
        }
        let mut upper = 0;
        let mut budget = 128;
        for exit in &self.exits {
            let Expr::Call(constructor) = exit else {
                return None;
            };
            let (width, _) = vector(warp(&constructor.func)?)?;
            if component >= width || !constructor.keywords.is_empty() {
                return None;
            }
            let field = if constructor.args.len() == 1 {
                0
            } else {
                component
            };
            upper = upper.max(self.bound(constructor.args.get(field)?, &mut budget)?);
        }
        Some(upper)
    }
}

impl Compiler<'_> {
    pub(super) fn bin_range(&self, index: &Expr) -> Option<(usize, usize)> {
        if self.loop_depth != 0 {
            return None;
        }
        let (base, offset) = match index {
            Expr::BinOp(b) if b.op == ast::Operator::Add => (
                usize::try_from(symbols::integer(&b.left)?).ok()?,
                b.right.as_ref(),
            ),
            _ => (0, index),
        };
        let Expr::Call(cast) = offset else {
            return None;
        };
        if ident(&cast.func) != Some("int") && warp(&cast.func) != Some("int32") {
            return None;
        }
        let [Expr::Subscript(field)] = cast.args.as_slice() else {
            return None;
        };
        let component = usize::try_from(symbols::integer(&field.slice)?).ok()?;
        let source = self.products_from.get(ident(&field.value)?)?;
        if self.module().imported.contains_key(source) {
            return None;
        }
        let [helper] = self.module().helpers.get(source.as_str())?.as_slice() else {
            return None;
        };
        let mut analysis = Definitions::default();
        for arg in &helper.args.args {
            analysis.invalid.insert(arg.def.arg.as_str());
        }
        analysis.collect(symbols::without_doc(&helper.body))?;
        let last = base.checked_add(analysis.lane(component)?)?;
        if last > i32::MAX as usize {
            return None;
        }
        Some((base, last))
    }
}
