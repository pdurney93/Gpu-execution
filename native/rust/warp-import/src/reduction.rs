// SPDX-License-Identifier: AGPL-3.0-only
//! Translate a scalar reduction into independent contributions followed by
//! a fixed binary tree. General atomic scatter and return values are excluded.
use super::*;

impl Compiler<'_> {
    pub(super) fn atomic(&mut self, e: &Expr) -> Result<String> {
        let Expr::Call(c) = e else {
            return Err("expected a reduction call".into());
        };
        let op = match warp(&c.func) {
            Some("atomic_add") => "Sum",
            Some("atomic_or") => "BitOr",
            Some("atomic_max") => "Max",
            Some("atomic_min") => "Min",
            _ => {
                return Err(format!(
                    "unsupported statement call {}",
                    warp(&c.func).unwrap_or("helper")
                ))
            }
        };
        let [arr, index, value] = c.args.as_slice() else {
            return Err("expected three atomic arguments".into());
        };
        let key = self.reference(arr).ok_or("expected reduction array")?;
        let id = key.as_str();
        if self.ranks.get(id) != Some(&1)
            || !c.keywords.is_empty()
            || !matches!(index,Expr::Constant(c) if matches!(&c.value,Constant::Int(i) if i.to_string()=="0"))
        {
            return Err("only reduction into slot zero of a scalar array is supported".into());
        }
        let (rhs, ty) = self.expr(value)?;
        if op == "BitOr" && !matches!(ty, "i32" | "u32") {
            return Err("atomic_or requires an integer array".into());
        }
        if self.arrays[id] != ty {
            return Err("atomic operand type mismatch".into());
        }
        if self
            .reductions
            .insert(id.into(), op)
            .is_some_and(|prior| prior != op)
        {
            return Err("a reduction target requires one operation".into());
        }
        self.writes.insert(id.into());
        let mut index = "tid_0".to_owned();
        for axis in 1..self.indices.len() {
            index = format!("({index} * (len_{axis} as usize) + tid_{axis})");
        }
        let dst = format!("v_{id}[{index}]");
        Ok(match op {
            "Sum" => format!("{dst} += {rhs};"),
            "BitOr" => format!("{dst} = {dst} | {rhs};"),
            "Min" => format!("{dst} = {dst}.min({rhs});"),
            _ => format!("{dst} = {dst}.max({rhs});"),
        })
    }

    pub(super) fn reduction_wrapper(
        &self,
        name: &str,
        rank: usize,
        arguments: &[Argument],
    ) -> String {
        let (shape, size) = if rank == 1 {
            ("usize".to_owned(), "&[dim]")
        } else {
            (format!("[usize;{rank}]"), "&dim")
        };
        let mut parameters = String::new();
        let mut check = String::new();
        let mut setup = String::new();
        let mut args = String::new();
        let mut finish = String::new();
        for arg in arguments {
            let (id, ty) = (&arg.name, arg.ty);
            let parameter = if arg.array {
                let mutable = if arg.writable { "mut " } else { "" };
                format!("&{mutable}gpu_execution::Buffer<{ty}>")
            } else {
                ty.to_owned()
            };
            parameters.push_str(&format!(",v_{id}:{parameter}"));
            if let Some(&op) = self.reductions.get(id) {
                let init = match (op, ty) {
                    ("Sum" | "BitOr", _) => format!("0{ty}"),
                    ("Max", "f64" | "f32") => format!("{ty}::NEG_INFINITY"),
                    ("Min", "f64" | "f32") => format!("{ty}::INFINITY"),
                    ("Max", _) => format!("{ty}::MIN"),
                    _ => format!("{ty}::MAX"),
                };
                check.push_str(&format!("v_{id}.check(device,1,true,\"{id}\")?;\n"));
                setup.push_str(&format!("let mut tmp_{id}=device.scratch(n,{init})?;\n"));
                args.push_str(&format!(", &mut tmp_{id}"));
                finish.push_str(&format!(
                    "tmp_{id}.reduce_into(v_{id},gpu_execution::reduction::Reduce::{op})?;\n"
                ));
            } else {
                args.push_str(&format!(", v_{id}"));
            }
        }
        if let Some(lanes) = &self.tile_width {
            check.push_str(&format!("if v_{lanes}<=0 || !n.is_multiple_of(v_{lanes} as usize){{return Err(\"launch must contain complete logical tiles\".into());}}\nlet dim=n/(v_{lanes} as usize);\n"));
        }
        format!("#[allow(non_snake_case,clippy::too_many_arguments)]\npub fn {name}(device:&gpu_execution::Device,dim:{shape}{parameters})->gpu_execution::Result<()> {{\nlet n=gpu_execution::launch_size({size})?;\n{check}{setup}__map_{name}(device,dim{args})?;\n{finish}Ok(())\n}}\n")
    }
}
