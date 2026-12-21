// SPDX-License-Identifier: AGPL-3.0-only
//! A single unit reservation consumed immediately by a record store can
//! be replaced with a stable scan. No other use of the ticket, counter or
//! payload array is allowed, except for immutable array shape queries.
use super::*;
use ast::Visitor;

#[derive(Debug)]
pub(super) struct Append {
    pub counter: String,
    pub records: String,
    ticket: String,
    width: usize,
    ty: Ty,
}

#[derive(Default)]
struct Uses {
    names: HashMap<String, usize>,
    include_shapes: bool,
}
impl Visitor for Uses {
    fn visit_expr_name(&mut self, e: ast::ExprName) {
        *self.names.entry(e.id.to_string()).or_default() += 1;
    }
    fn visit_expr_attribute(&mut self, e: ast::ExprAttribute) {
        if self.include_shapes || e.attr.as_str() != "shape" {
            self.generic_visit_expr_attribute(e);
        }
    }
    fn visit_keyword(&mut self, k: ast::Keyword) {
        self.visit_expr(k.value);
    }
}

pub(super) fn uses(body: &[Stmt]) -> HashMap<String, usize> {
    count_uses(body, false)
}
fn count_uses(body: &[Stmt], include_shapes: bool) -> HashMap<String, usize> {
    let mut uses = Uses {
        include_shapes,
        ..Default::default()
    };
    for s in body {
        uses.visit_stmt(s.clone());
    }
    uses.names
}

impl Append {
    pub fn owns(&self, id: &str) -> bool {
        id == self.counter || id == self.records
    }

    pub fn validate(&self, f: &ast::StmtFunctionDef) -> Result<()> {
        self.exclusive(&uses(&f.body))
    }
    fn exclusive(&self, uses: &HashMap<String, usize>) -> Result<()> {
        let same = self.counter == self.records;
        let n = if same { 2 } else { 1 };
        if uses.get(&self.ticket) != Some(&2)
            || uses.get(&self.counter) != Some(&n)
            || uses.get(&self.records) != Some(&n)
        {
            return Err("append requires exclusive counter, output and reservation ticket".into());
        }
        Ok(())
    }

    pub fn signature(&self, signature: &mut Vec<String>) {
        signature.push("v___gpu_flags:&mut[i32]".into());
        signature.push(format!("v___gpu_payload:&mut[{}]", self.ty));
    }

    pub(super) fn commit(&self, indices: bool) -> String {
        let (count, out, width) = (&self.counter, &self.records, self.width);
        let header = usize::from(count == out);
        let compact = if indices {
            format!("flags.compact_indices(v_{out},at)?")
        } else {
            format!("flags.compact_records(&payload,v_{out},at,{width})?")
        };
        format!(
            "    if v_{count}.is_empty(){{
        flags.compact_indices(&mut device.scratch_empty(0)?,0)?;
    }} else {{
        let base=v_{count}.read_count()?;
        if base<0 {{return Err(\"negative initial append count\".into());}}
        let at=base.checked_add({header}).ok_or(\"append header overflow\")?;
        let end={compact};
        if end!=at {{v_{count}.write_count(end-{header})?;}}
    }}
"
        )
    }

    pub fn wrapper(&self, name: &str, args: &[Argument]) -> String {
        let (parameters, _) = wrapper_args(args);
        let mut inputs = String::new();
        let mut stage = String::new();
        let mut publish = String::new();
        for a in args {
            let id = &a.name;
            if a.writable && !self.owns(id) {
                stage.push_str(&format!("v_{id}.check(device,0,false,\"{id}\")?;let mut pending_{id}=v_{id}.scratch_copy()?;\n"));
                inputs.push_str(&format!(",&mut pending_{id}"));
                publish.push_str(&format!(
                    "v_{id}.copy_from(&pending_{id},0,0,pending_{id}.len())?;\n"
                ));
            } else {
                inputs.push_str(&format!(",v_{id}"));
            }
        }
        let (width, ty) = (self.width, self.ty);
        let commit = self.commit(false);
        format!(
            "#[allow(non_snake_case,clippy::too_many_arguments)]
pub fn {name}(device:&gpu_execution::Device,dim:usize{parameters})->gpu_execution::Result<()> {{
    let n=gpu_execution::launch_size(&[dim])?;
    let size=n.checked_mul({width}).ok_or(\"append payload overflow\")?;
    if size>i32::MAX as usize {{return Err(\"append payload index overflow\".into());}}
    {stage}
    let mut flags=device.scratch(n,0i32)?;
    let mut payload=device.scratch_empty::<{ty}>(size)?;
    __select_{name}(device,dim{inputs},&mut flags,&mut payload)?;
    {commit}
    {publish}Ok(())
}}
"
        )
    }
}

impl Compiler<'_> {
    pub(super) fn select_record(
        &mut self,
        stmt: &Stmt,
        next: Option<&Stmt>,
    ) -> Result<Option<String>> {
        if self.depth != 0 || self.loop_depth != 0 || self.ordered || self.checked_single {
            return Ok(None);
        }
        let Some((plan, store, _)) = self.reservation(stmt, next) else {
            return Ok(None);
        };
        if self.append_plan.is_some() {
            return Err("multiple reservations per invocation".into());
        }
        let (ty, width) = (plan.ty, plan.width);
        let mut writes = String::new();
        if width == 1 {
            let (value, t) = self.expr(&store.value)?;
            if t != ty {
                return Err("append payload type mismatch".into());
            }
            writes.push_str(&format!("v___gpu_payload[tid_0]={value};"));
        } else {
            let (bindings, types) = self.bind_product(&store.value, width)?;
            writes.push_str(&bindings);
            for (i, t) in types.into_iter().enumerate() {
                if t != ty {
                    return Err("append payload type mismatch".into());
                }
                writes.push_str(&format!(
                    "v___gpu_payload[tid_0*{width}usize+{i}usize]=__gpu_tuple_{i};"
                ));
            }
        }
        self.writes.insert(plan.counter.clone());
        self.writes.insert(plan.records.clone());
        self.append_plan = Some(plan);
        Ok(Some(format!("{{{writes}v___gpu_flags[tid_0]=1i32;}}")))
    }

    fn reservation<'a>(
        &self,
        stmt: &'a Stmt,
        next: Option<&'a Stmt>,
    ) -> Option<(Append, &'a ast::StmtAssign, &'a Expr)> {
        let (Stmt::Assign(reserve), Some(Stmt::Assign(store))) = (stmt, next) else {
            return None;
        };
        let ([lhs], Expr::Call(call), [Expr::Subscript(dest)]) = (
            reserve.targets.as_slice(),
            reserve.value.as_ref(),
            store.targets.as_slice(),
        ) else {
            return None;
        };
        let (Some(slot), [count, index, delta], Some(out)) =
            (ident(lhs), call.args.as_slice(), ident(&dest.value))
        else {
            return None;
        };
        let counter = ident(count)?;
        if warp(&call.func) != Some("atomic_add")
            || !call.keywords.is_empty()
            || symbols::integer(delta) != Some(1)
            || symbols::integer(index) != Some(0)
            || self.ranks.get(counter) != Some(&1)
            || self.arrays.get(counter) != Some(&"i32")
            || self.vectors.contains_key(counter)
            || self.ranks.get(out) != Some(&1)
            || self.locals.contains_key(slot)
            || self.params.contains(slot)
            || self.constants.contains_key(slot)
        {
            return None;
        }
        let inline = counter == out;
        match dest.slice.as_ref() {
            Expr::BinOp(b)
                if inline
                    && b.op == ast::Operator::Add
                    && ((ident(&b.left) == Some(slot)
                        && symbols::integer(&b.right) == Some(1))
                        || (ident(&b.right) == Some(slot)
                            && symbols::integer(&b.left) == Some(1))) => {}
            e if !inline && ident(e) == Some(slot) => {}
            _ => return None,
        }
        Some((
            Append {
                counter: counter.into(),
                records: out.into(),
                ticket: slot.into(),
                width: self.vectors.get(out).copied().unwrap_or(1),
                ty: self.arrays[out],
            },
            store,
            delta,
        ))
    }

    /// One exclusive in-band append of the unmodified worker index. Checked
    /// lowering can use the original binding slot for private selection flags.
    /// No observation of the original length is allowed on this path.
    pub(super) fn index_selection(
        &self,
        f: &ast::StmtFunctionDef,
    ) -> Option<(ast::StmtFunctionDef, Append)> {
        let [tid] = self.indices.as_slice() else {
            return None;
        };
        if !self.effects.stable(tid) {
            return None;
        }
        let mut selected = f.clone();
        let plan = self.select_index(&mut selected.body, tid)?;
        plan.exclusive(&count_uses(&f.body, true)).ok()?;
        Some((selected, plan))
    }

    fn select_index(&self, body: &mut Vec<Stmt>, tid: &str) -> Option<Append> {
        for i in 0..body.len() {
            // Descend through branches only. A loop could reserve more than
            // one slot per worker, which cannot be represented by a flag.
            if let Stmt::If(branch) = &mut body[i] {
                if let Some(plan) = self
                    .select_index(&mut branch.body, tid)
                    .or_else(|| self.select_index(&mut branch.orelse, tid))
                {
                    return Some(plan);
                }
            }
            let Some((plan, store, one)) = self.reservation(&body[i], body.get(i + 1)) else {
                continue;
            };
            if plan.counter != plan.records || ident(&store.value) != Some(tid) {
                return None;
            }
            // Replace the pair with flags[tid] = 1. Reuse only the proven
            // constant and the original identifier, never source text.
            let mut flag = store.clone();
            let [Expr::Subscript(dest)] = flag.targets.as_mut_slice() else {
                return None;
            };
            dest.slice = std::mem::replace(&mut flag.value, Box::new(one.clone()));
            body[i] = Stmt::Assign(flag);
            body.remove(i + 1);
            return Some(plan);
        }
        None
    }
}
