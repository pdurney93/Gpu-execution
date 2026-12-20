// SPDX-License-Identifier: AGPL-3.0-only
//! Consecutive workers reduce to a disjoint output row. One physical
//! invocation owns each row, with no inter-workgroup communication.
//! Logical returns and scalar locals are scoped to one input item.
use super::*;
use ast::{CmpOp, Operator};
use column_grid::{assignment, binary, split};
use std::collections::BTreeSet;

struct Volume {
    extent: [String; 3],
    axis: [String; 3],
    start: usize,
}
impl Volume {
    // Recognise the inverse of a row-major flattened offset. In
    // particular, no array address is assumed valid merely because its
    // rank agrees with the number of subscript expressions.
    fn prove(c: &Compiler<'_>, tid: &str, body: &[Stmt]) -> Option<Self> {
        let [size, Stmt::If(guard), col, row, layer, rest @ ..] = body else {
            return None;
        };
        let (n, product) = assignment(size)?;
        let (plane, depth) = binary(product, Operator::Mult)?;
        let (width, height) = binary(plane, Operator::Mult)?;
        let (nx, ny, nz) = (ident(width)?, ident(height)?, ident(depth)?);
        for name in [nx, ny, nz] {
            if !c.scalar_names.contains_key(name) {
                return None;
            }
        }
        let Expr::Compare(test) = guard.test.as_ref() else {
            return None;
        };
        if !guard.orelse.is_empty()
            || !matches!(guard.body.as_slice(),[Stmt::Return(r)] if r.value.is_none())
            || ident(&test.left) != Some(tid)
            || test.ops.as_slice() != [CmpOp::GtE]
            || !matches!(test.comparators.as_slice(),[rhs] if ident(rhs)==Some(n))
        {
            return None;
        }
        let (x, stride) = split(col, tid, Operator::Mod)?;
        let (y, y_index) = assignment(row)?;
        let (quotient, y_stride) = binary(y_index, Operator::Mod)?;
        let (worker, x_stride) = binary(quotient, Operator::FloorDiv)?;
        let (z, z_index) = assignment(layer)?;
        let (thread, area) = binary(z_index, Operator::FloorDiv)?;
        let (a, b) = binary(area, Operator::Mult)?;
        if stride != nx
            || ident(worker) != Some(tid)
            || ident(x_stride) != Some(nx)
            || ident(y_stride) != Some(ny)
            || ident(thread) != Some(tid)
            || ident(a) != Some(nx)
            || ident(b) != Some(ny)
        {
            return None;
        }
        for name in [n, x, y, z] {
            if !c.effects.stable(name) {
                return None;
            }
        }
        Some(Self {
            extent: [nz.into(), ny.into(), nx.into()],
            axis: [z.into(), y.into(), x.into()],
            start: rest.first()?.start().to_usize(),
        })
    }
}

fn width<'a>(call: &'a ast::ExprCall, tid: &str) -> Option<&'a str> {
    let [_, index, _] = call.args.as_slice() else {
        return None;
    };
    if !call.keywords.is_empty() || !matches!(warp(&call.func), Some("atomic_add" | "atomic_sub")) {
        return None;
    }
    let (worker, span) = binary(index, Operator::FloorDiv)?;
    if ident(worker) != Some(tid) && !is_tid(worker) {
        return None;
    }
    ident(span)
}

fn find<'a>(stmts: &'a [Stmt], tid: &str) -> Option<&'a str> {
    for stmt in stmts {
        match stmt {
            Stmt::If(branch) => {
                if let Some(w) = find(&branch.body, tid) {
                    return Some(w);
                }
                if let Some(w) = find(&branch.orelse, tid) {
                    return Some(w);
                }
            }
            Stmt::Expr(e) => {
                if let Expr::Call(call) = e.value.as_ref() {
                    if let Some(w) = width(call, tid) {
                        return Some(w);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

pub(super) struct Plan {
    tid: String,
    span: String,
    volume: Option<Volume>,
    outputs: BTreeSet<String>,
}
impl Plan {
    pub(super) fn detect(c: &Compiler<'_>, body: &[Stmt]) -> Option<Self> {
        let [tid] = c.indices.as_slice() else {
            return None;
        };
        if c.depth != 0
            || c.single
            || c.expanded
            || c.fusing
            || c.ordered
            || c.scatter.is_some()
            || !c.vectors.is_empty()
            || !c.structures.is_empty()
            || (tid != "__gpu_inline" && !c.effects.stable(tid))
        {
            return None;
        }
        let span = find(body, tid)?;
        if !c.scalar_names.contains_key(span) {
            return None;
        }
        let mut volume = None;
        for rank in c.ranks.values() {
            if *rank == 3 && volume.is_none() {
                volume = Some(Volume::prove(c, tid, body)?);
            }
            if *rank != 1 && *rank != 3 {
                return None;
            }
        }
        Some(Self {
            tid: tid.clone(),
            span: span.into(),
            volume,
            outputs: BTreeSet::new(),
        })
    }
    pub(super) fn load(&self, sub: &ast::ExprSubscript, rank: usize) -> Result<()> {
        if rank == 1 && (ident(&sub.slice) == Some(&self.tid) || is_tid(&sub.slice)) {
            return Ok(());
        }
        let Some(v) = &self.volume else {
            return Err("partial reductions require an aligned input".into());
        };
        let axes = items(&sub.slice);
        if rank != 3 || sub.start().to_usize() < v.start || axes.len() != 3 {
            return Err("partial reduction volume access outside its domain".into());
        }
        for (e, axis) in axes.iter().zip(&v.axis) {
            if ident(e) != Some(axis) {
                return Err("partial reduction uses an unproven volume coordinate".into());
            }
        }
        Ok(())
    }
    pub(super) fn accumulate(
        &mut self,
        call: &ast::ExprCall,
        id: &str,
        ty: Ty,
        value: String,
    ) -> Result<String> {
        if width(call, &self.tid) != Some(&self.span) || !matches!(ty, "f32" | "f64") {
            return Err(
                "partial sums need a shared immutable width and floating-point destinations".into(),
            );
        }
        self.outputs.insert(id.into());
        let operation = if warp(&call.func) == Some("atomic_sub") {
            "-="
        } else {
            "+="
        };
        Ok(format!("__gpu_partial_{id} {operation} {value};"))
    }
    pub(super) fn validate(&self, c: &Compiler<'_>) -> Result<()> {
        if self.outputs.is_empty()
            || self.outputs.len() != c.writes.all.len()
            || c.tile_width.is_some()
            || c.single
            || c.append_plan.is_some()
            || c.grouped.is_some()
            || c.combine.is_some()
            || !c.reductions.is_empty()
            || c.row.is_some()
        {
            return Err("cannot combine partial sums and other output mappings".into());
        }
        for name in &self.outputs {
            if !c.writes.contains(name) || c.indexed.contains(name) || c.lengths.contains(name) {
                return Err("cannot read a partial reduction destination".into());
            }
        }
        Ok(())
    }
    pub(super) fn declaration(&self, arg: &mut Argument) -> Option<String> {
        let id = &arg.name;
        let ty = arg.ty;
        if !arg.array {
            if id == &self.span {
                return Some(format!("#[tile_tail] v_{id}:i32"));
            }
            return None;
        }
        if arg.writable {
            arg.layout = Layout::Shaped { rank: 1 };
            return Some(format!("v_{id}:&mut [{ty}]"));
        }
        if arg.rank == 3 {
            let [z, y, x] = &self.volume.as_ref()?.extent;
            arg.layout = Layout::Shaped { rank: 3 };
            return Some(format!("#[volume(v_{z},v_{y},v_{x})] v_{id}:&[{ty}]"));
        }
        None
    }
    pub(super) fn kernel(&self, body: &str) -> String {
        let span = &self.span;
        let mut pre = String::new();
        let mut post = String::new();
        for key in &self.outputs {
            pre.push_str(&format!("let mut __gpu_partial_{key}=v_{key}[tid_0];\n"));
            post.push_str(&format!("v_{key}[tid_0]=__gpu_partial_{key};\n"));
        }
        format!(
            "{pre}
            let __gpu_base=(tid_0 as i32)*v_{span};
            let __gpu_count=i32::min(v_{span},len_0-__gpu_base);
            for __gpu_i in 0i32..__gpu_count {{
                let tid_0=(__gpu_base+__gpu_i) as usize;
                {body}
            }}
            {post}"
        )
    }
}
