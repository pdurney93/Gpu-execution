// SPDX-License-Identifier: AGPL-3.0-only
//! Control kernels that have no thread identity may traverse small,
//! device-resident tables with data-dependent bounds. Validate each
//! coordinate before flattening, and stage updates until all checks pass.
use super::*;
use ast::Visitor;

#[derive(Default)]
struct ThreadUse(bool);
impl Visitor for ThreadUse {
    fn visit_expr_call(&mut self, node: ast::ExprCall) {
        if warp(&node.func) == Some("tid") {
            self.0 = true;
        }
        self.generic_visit_expr_call(node);
    }
}
pub(super) fn candidate(f: &ast::StmtFunctionDef) -> bool {
    let mut used = ThreadUse::default();
    for stmt in &f.body {
        used.visit_stmt(stmt.clone());
    }
    !used.0
}

impl Compiler<'_> {
    pub(super) fn serial_offset(
        &mut self,
        name: &str,
        index: &Expr,
        write: bool,
    ) -> Result<String> {
        let coords = items(index);
        let rank = self.ranks[name];
        if coords.len() != rank {
            return Err("expected one coordinate per array dimension".into());
        }
        if write {
            self.writes.insert(name.into());
        }
        let mut code = String::from("{");
        let mut offset = String::new();
        for (axis, idx) in coords.iter().enumerate() {
            let (value, t) = self.expr(idx)?;
            if t != "i32" {
                return Err("expected an int32 coordinate".into());
            }
            let size = if rank == 1 {
                self.lengths.insert(name.into());
                let width = self.vectors.get(name).copied().unwrap_or(1);
                format!("(length_{name}/{width}i32)")
            } else {
                self.axes.insert((name.into(), axis));
                format!("size_{name}_{axis}")
            };
            let at = format!("coord_{axis}");
            code.push_str(&format!("let {at}={value}; if {at}<0i32 || {at}>={size} {{v___gpu_error[0usize]=1i32; return;}}"));
            offset = if axis == 0 {
                at
            } else {
                format!("({offset}*{size}+{at})")
            };
        }
        Ok(format!("{code}{offset}}}"))
    }

    pub(super) fn serial_wrapper(&self, name: &str, inner: &str, args: &[Argument]) -> String {
        let (parameters, _) = wrapper_args(args);
        let mut stage = String::new();
        let mut publish = String::new();
        let mut call = String::new();
        for arg in args {
            let id = &arg.name;
            if arg.writable {
                let rank = self.ranks[id];
                stage.push_str(&format!(
                    "let mut stage_{id}=device.scratch_empty(v_{id}.len())?;
                    stage_{id}.reshape(v_{id}.dimensions({rank},&[dim])?)?;
                    stage_{id}.copy_from(v_{id},0,0,v_{id}.len())?;\n"
                ));
                call.push_str(&format!(",&mut stage_{id}"));
                publish.push_str(&format!(
                    "v_{id}.copy_from(&stage_{id},0,0,stage_{id}.len())?;\n"
                ));
            } else {
                call.push_str(&format!(",v_{id}"));
            }
        }
        format!(
            "#[allow(non_snake_case,clippy::too_many_arguments)]
pub fn {name}(device:&gpu_execution::Device,dim:usize{parameters})->gpu_execution::Result<()> {{
    if dim!=1 {{return Err(\"control kernel requires a single invocation\".into());}}
    {stage}
    let mut error=device.scratch(1,0i32)?;
    {inner}(device,dim{call},&mut error)?;
    if error.read()?[0]!=0 {{return Err(\"control kernel index out of bounds\".into());}}
    {publish}
    Ok(())
}}
"
        )
    }
}
