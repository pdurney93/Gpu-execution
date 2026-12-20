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
struct Uses(HashMap<String, usize>);
impl Visitor for Uses {
    fn visit_expr_name(&mut self, e: ast::ExprName) {
        *self.0.entry(e.id.to_string()).or_default() += 1;
    }
    fn visit_expr_attribute(&mut self, e: ast::ExprAttribute) {
        if e.attr.as_str() != "shape" {
            self.generic_visit_expr_attribute(e);
        }
    }
    fn visit_keyword(&mut self, k: ast::Keyword) {
        self.visit_expr(k.value);
    }
}

pub(super) fn uses(body: &[Stmt]) -> HashMap<String, usize> {
    let mut uses = Uses::default();
    for s in body {
        uses.visit_stmt(s.clone());
    }
    uses.0
}

impl Append {
    pub fn owns(&self, id: &str) -> bool {
        id == self.counter || id == self.records
    }

    pub fn validate(&self, f: &ast::StmtFunctionDef) -> Result<()> {
        let uses = uses(&f.body);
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
        let (count, out, width, ty) = (&self.counter, &self.records, self.width, self.ty);
        let header = usize::from(count == out);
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
    if v_{count}.is_empty(){{
        flags.compact_indices(&mut device.scratch_empty(0)?,0)?;
    }} else {{
        let base=v_{count}.read_count()?;
        if base<0 {{return Err(\"negative initial append count\".into());}}
        let at=base.checked_add({header}).ok_or(\"append header overflow\")?;
        let end=flags.compact_records(&payload,v_{out},at,{width})?;
        if end!=at {{v_{count}.write_count(end-{header})?;}}
    }}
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
        let (Stmt::Assign(reserve), Some(Stmt::Assign(store))) = (stmt, next) else {
            return Ok(None);
        };
        let ([lhs], Expr::Call(call), [Expr::Subscript(dest)]) = (
            reserve.targets.as_slice(),
            reserve.value.as_ref(),
            store.targets.as_slice(),
        ) else {
            return Ok(None);
        };
        let (Some(slot), [count, index, delta], Some(out)) =
            (ident(lhs), call.args.as_slice(), ident(&dest.value))
        else {
            return Ok(None);
        };
        let Some(counter) = ident(count) else {
            return Ok(None);
        };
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
            return Ok(None);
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
            _ => return Ok(None),
        }
        if self.append_plan.is_some() {
            return Err("multiple reservations per invocation".into());
        }
        let ty = self.arrays[out];
        let width = self.vectors.get(out).copied().unwrap_or(1);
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
        self.append_plan = Some(Append {
            counter: counter.into(),
            records: out.into(),
            ticket: slot.into(),
            width,
            ty,
        });
        self.writes.insert(counter.into());
        self.writes.insert(out.into());
        Ok(Some(format!("{{{writes}v___gpu_flags[tid_0]=1i32;}}")))
    }
}
