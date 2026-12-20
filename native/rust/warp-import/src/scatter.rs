// SPDX-License-Identifier: AGPL-3.0-only
//! Coalesce colliding invocations by the first coordinate of every
//! atomic write. The inverse map may be shared only for the same immutable
//! map and selector. Preserve the original per-destination arithmetic order.
use super::*;

#[derive(Clone, PartialEq, Eq)]
struct Key {
    rows: String,
    selector: Option<String>,
}
#[derive(Default)]
pub(super) struct Plan {
    key: Option<Key>,
    primary: Option<String>,
    targets: HashMap<String, usize>,
    columns: HashMap<String, String>,
    unit_counter: bool,
    negative_guard: Option<String>,
}

impl Plan {
    pub fn fresh(&self) -> Self {
        Self::default()
    }
    pub fn with_guard(stmts: &[Stmt]) -> Self {
        let mut plan = Self::default();
        // Only discard negative rows if there is a dominating, unconditional
        // entry rejection and no side effects before it.
        if let [Stmt::Assign(a), Stmt::If(test), ..] = stmts {
            if let ([name], Expr::Subscript(load), Expr::Compare(c)) =
                (a.targets.as_slice(), a.value.as_ref(), test.test.as_ref())
            {
                if c.ops.as_slice() == [ast::CmpOp::Lt]
                    && symbols::integer(&c.comparators[0]) == Some(0)
                    && ident(name).is_some()
                    && ident(&c.left) == ident(name)
                    && test.orelse.is_empty()
                    && matches!(test.body.as_slice(),[Stmt::Return(r)] if r.value.is_none())
                    && matches!(load.slice.as_ref(), Expr::Name(_))
                {
                    if let Some(id) = ident(name) {
                        plan.negative_guard = Some(id.into());
                    }
                }
            }
        }
        plan
    }

    pub fn signature(&self, arg: &Argument) -> Result<String> {
        let name = &arg.name;
        let ty = arg.ty;
        let primary = self
            .primary
            .as_ref()
            .ok_or("grouped scatter requires a primary vector")?;
        if let Some(reference) = self.columns.get(name) {
            return Ok(format!(
                "#[group_columns(v_{primary},v_{reference})] v_{name}:&mut [{ty}]"
            ));
        }
        let key = self.key.as_ref().ok_or("missing scatter row key")?;
        let selector = if let Some(index) = &key.selector {
            format!("Some(v_{index})")
        } else {
            "None".into()
        };
        let signed = self.negative_guard.is_some();
        if name != primary {
            return Err("expected the primary scatter target".into());
        }
        Ok(format!(
            "#[group_rows(v_{},{selector},{signed},{})] v_{name}:&mut [{ty}]",
            key.rows, self.unit_counter
        ))
    }

    pub fn validate(&self, compiler: &Compiler<'_>, f: &ast::StmtFunctionDef) -> Result<()> {
        let key = self.key.as_ref().ok_or("missing scatter ownership")?;
        let writes = &compiler.writes;
        if writes.contains(&key.rows)
            || matches!(&key.selector,Some(id) if writes.contains(id))
            || compiler.indices.len() != 1
            || compiler.expanded
            || compiler.single
            || !compiler.reductions.is_empty()
            || compiler.tile_width.is_some()
            || compiler.append_plan.is_some()
            || compiler.ordered_checked
        {
            return Err("grouped scatter requires an immutable one-dimensional mapping".into());
        }
        if let Some(guard) = &self.negative_guard {
            if key.selector.is_some() || compiler.row_aliases.get(guard) != Some(&key.rows) {
                return Err("negative guard must test the exact scatter row".into());
            }
        }
        let uses = compaction::uses(&f.body);
        for (id, count) in &self.targets {
            if uses.get(id) != Some(count) || (self.unit_counter && *count != 1) {
                return Err("scatter destination must be used only for its group update".into());
            }
        }
        Ok(())
    }
}

impl Compiler<'_> {
    fn scatter_key(&self, expr: &Expr) -> Option<Key> {
        if let Some(rows) = self.row_source(expr) {
            return Some(Key {
                rows,
                selector: None,
            });
        }
        let Expr::Subscript(s) = expr else {
            return None;
        };
        let rows = ident(&s.value)?.to_owned();
        if self.arrays.get(&rows) != Some(&"i32")
            || self.ranks.get(&rows) != Some(&1)
            || self.vectors.contains_key(&rows)
        {
            return None;
        }
        let selector = self.row_source(&s.slice)?;
        Some(Key {
            rows,
            selector: Some(selector),
        })
    }
    pub fn group_update(
        &mut self,
        call: &ast::ExprCall,
        output: &str,
        coords: &[Expr],
        ty: Ty,
    ) -> Result<()> {
        let Some(row) = coords.first() else {
            return Err("expected a scatter row".into());
        };
        let key = self
            .scatter_key(row)
            .ok_or("expected a stable scatter row")?;
        if self.depth != 0 || ident(&call.args[0]) != Some(output) {
            return Err("grouped scatter requires a direct output argument".into());
        }
        let column = if let [_, col] = coords {
            Some(
                self.bands
                    .scatter_column(col)
                    .ok_or("unproven scatter column")?,
            )
        } else if coords.len() == 1 {
            None
        } else {
            return Err("unsupported scatter rank".into());
        };
        let plan = self.scatter.as_mut().ok_or("missing scatter plan")?;
        if matches!(&plan.key,Some(previous) if previous!=&key) {
            return Err("different scatter group maps".into());
        }
        plan.key = Some(key);
        if ty == "i32"
            && coords.len() == 1
            && warp(&call.func) == Some("atomic_add")
            && symbols::integer(call.args.last().unwrap()) == Some(1)
            && self.loop_depth == 0
            && !plan.unit_counter
        {
            plan.unit_counter = true;
        } else if !matches!(ty, "f32" | "f64") {
            return Err("unsupported group operation".into());
        }
        if let Some(reference) = column {
            if matches!(plan.columns.get(output),Some(previous) if previous!=&reference) {
                return Err("different scatter column bounds".into());
            }
            plan.columns.insert(output.into(), reference);
        } else {
            if matches!(&plan.primary,Some(id) if id!=output) {
                return Err("multiple scatter vectors".into());
            }
            plan.primary = Some(output.into());
        }
        *plan.targets.entry(output.into()).or_default() += 1;
        Ok(())
    }
}
