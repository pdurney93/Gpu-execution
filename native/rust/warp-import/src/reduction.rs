// SPDX-License-Identifier: AGPL-3.0-only
//! Translate a scalar reduction into independent contributions followed by
//! a coalesced tree. Each static slot has one channel. Arbitrary atomic
//! scatter and atomic return values are rejected.
use super::*;

fn neutral(op: &str, ty: Ty) -> String {
    match (op, ty) {
        ("Sum" | "BitOr", _) => format!("0{ty}"),
        ("Max", "f64" | "f32") => format!("{ty}::NEG_INFINITY"),
        ("Min", "f64" | "f32") => format!("{ty}::INFINITY"),
        ("Max", _) => format!("{ty}::MIN"),
        _ => format!("{ty}::MAX"),
    }
}

impl Compiler<'_> {
    fn contribution(&self, key: &str, slot: usize) -> String {
        let mut index = "tid_0".to_owned();
        for axis in 1..self.indices.len() {
            index = format!("({index} * (len_{axis} as usize) + tid_{axis})");
        }
        format!("v___gpu_acc_{slot}_{key}[{index}]")
    }
    pub(super) fn initialize_channels(&self, arguments: &[Argument]) -> String {
        let mut code = String::new();
        for arg in arguments {
            if let Some(channels) = self.reductions.get(&arg.name) {
                for (&slot, &op) in channels {
                    let dst = self.contribution(&arg.name, slot);
                    let initial = neutral(op, arg.ty);
                    code.push_str(&format!("{dst}={initial};\n"));
                }
            }
        }
        code
    }
    pub(super) fn atomic(&mut self, e: &Expr) -> Result<String> {
        let Expr::Call(c) = e else {
            return Err("expected a reduction call".into());
        };
        let op = match warp(&c.func) {
            Some("atomic_add" | "atomic_sub") => "Sum",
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
        if self.ranks.get(id) != Some(&1) || !c.keywords.is_empty() || self.vectors.contains_key(id)
        {
            return Err("expected one-dimensional scalar reduction array".into());
        }
        let slot = match index {
            Expr::Constant(v) => {
                let Constant::Int(i) = &v.value else {
                    return Err("expected integer slot".into());
                };
                i.to_string().parse::<i32>().ok()
            }
            Expr::Name(name) if self.literal_args.contains_key(name.id.as_str()) => {
                Some(self.literal_args[name.id.as_str()] as i32)
            }
            Expr::Name(name) if !self.locals.contains_key(name.id.as_str()) => {
                self.constants.get(name.id.as_str()).copied()
            }
            _ => None,
        };
        let (first, last, bin) = if let Some(n) = slot {
            if n < 0 {
                return Err("negative reduction index".into());
            }
            (n as usize, n as usize, None)
        } else if let Some((first, last)) = self.bin_range(index) {
            let (code, t) = self.expr(index)?;
            if t != "i32" {
                return Err("expected integer bin index".into());
            }
            (first, last, Some(code))
        } else {
            return Err(
                "atomic destination must have a constant index or a proven small range".into(),
            );
        };
        let (mut rhs, ty) = self.expr(value)?;
        if ty == "u8" {
            return Err("byte atomics require a wider counter".into());
        }
        if warp(&c.func) == Some("atomic_sub") {
            if ty == "u32" {
                return Err("unsigned atomic_sub is unsupported".into());
            }
            rhs = format!("(-{rhs})");
        }
        if op == "BitOr" && !matches!(ty, "i32" | "i64" | "u32") {
            return Err("atomic_or requires an integer array".into());
        }
        if self.arrays[id] != ty {
            return Err("atomic operand type mismatch".into());
        }
        // A previous ordinary scalar write has already constrained the
        // launch to one invocation. Preserve intra-thread read-after-write
        // order, including when a later call observes the updated slot.
        let direct = self.single && !self.reductions.contains_key(id);
        self.writes.insert(id.into());
        let mut code = String::new();
        if let Some(index) = &bin {
            code.push_str(&format!("{{let __gpu_bin={index};\n"));
        }
        for slot in first..=last {
            self.require_slot(id, slot);
            let address = (id.to_string(), slot);
            if !self.stable_addition(&address, c, value) {
                self.unstable.insert(address);
            }
            let dst = if direct {
                self.slots.entry(id.into()).or_default().insert(slot);
                self.constant_writes.insert(id.into());
                format!("v_{id}[{slot}usize]")
            } else {
                let channels = self.reductions.entry(id.into()).or_default();
                if let Some(prior) = channels.insert(slot, op) {
                    if prior != op {
                        return Err("an atomic slot requires a single associative operation".into());
                    }
                }
                self.contribution(id, slot)
            };
            let update = match op {
                "Sum" => format!("{dst} += {rhs};"),
                "BitOr" => format!("{dst} = {dst} | {rhs};"),
                "Min" => format!("{dst} = {dst}.min({rhs});"),
                _ => format!("{dst} = {dst}.max({rhs});"),
            };
            if bin.is_some() {
                code.push_str(&format!("if __gpu_bin=={slot}i32 {{{update}}}\n"));
            } else {
                code.push_str(&update);
            }
        }
        if bin.is_some() {
            code.push('}');
        }
        Ok(code)
    }

    // A uniform integer switch can disable an entire group of optional
    // reductions. Compile that path separately so the caller does not
    // allocate unused maps, require absent slots, or dispatch empty folds.
    pub(super) fn scalar_test(&self, test: &Expr) -> Option<String> {
        let Expr::Compare(c) = test else { return None };
        let name = self.scalar_names.get(ident(&c.left)?)?;
        let op = match c.ops.as_slice() {
            [ast::CmpOp::Lt] => "<",
            [ast::CmpOp::GtE] => ">=",
            [ast::CmpOp::Eq] => "==",
            [ast::CmpOp::NotEq] => "!=",
            _ => return None,
        };
        let k = symbols::integer(&c.comparators[0])?;
        Some(format!("v_{name}{op}{k}i32"))
    }
    pub(super) fn without_reduction(
        &self,
        f: &ast::StmtFunctionDef,
        args: &[Argument],
    ) -> Option<(String, Translation)> {
        let predicate = self.bypass.as_ref()?;
        if self.tile_width.is_some() || self.single {
            return None;
        }
        let mut fast = Compiler {
            symbols: self.symbols,
            lines: self.lines,
            alias: self.alias,
            constants: self.constants.clone(),
            single_precision: self.single_precision,
            exclude: Some(predicate.clone()),
            ..Default::default()
        };
        let variant = fast.translate(f).ok()?;
        if variant.arguments.len() != args.len()
            || variant.rank != self.indices.len()
            || fast.single
        {
            return None;
        }
        for (a, b) in args.iter().zip(&variant.arguments) {
            if a.name != b.name || a.ty != b.ty || a.array != b.array || (!a.writable && b.writable)
            {
                return None;
            }
        }
        Some((predicate.clone(), variant))
    }
    pub(super) fn reduction_wrapper(
        &self,
        name: &str,
        rank: usize,
        arguments: &[Argument],
        shortcut: &str,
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
            if let Some(channels) = self.reductions.get(id) {
                if self.slots.contains_key(id) || self.lengths.contains(id) {
                    args.push_str(&format!(", v_{id}"));
                }
                let required = self.required_lengths.get(id).copied().unwrap_or(1);
                check.push_str(&format!(
                    "v_{id}.check(device,{required},false,\"{id}\")?;\n"
                ));
                for (&slot, &op) in channels {
                    setup.push_str(&format!(
                        "let mut tmp_{slot}_{id}=device.scratch_empty::<{ty}>(n)?;\n"
                    ));
                    args.push_str(&format!(", &mut tmp_{slot}_{id}"));
                    let fold=format!("tmp_{slot}_{id}.reduce_at(v_{id},{slot},gpu_execution::reduction::Reduce::{op})?;\n");
                    if slot >= required {
                        finish.push_str(&format!("if v_{id}.len()>{slot} {{{fold}}}\n"));
                    } else {
                        finish.push_str(&fold);
                    }
                }
            } else {
                args.push_str(&format!(", v_{id}"));
            }
        }
        if let Some(lanes) = &self.tile_width {
            check.push_str(&format!("if v_{lanes}<=0 || !n.is_multiple_of(v_{lanes} as usize){{return Err(\"launch must contain complete logical tiles\".into());}}\nlet dim=n/(v_{lanes} as usize);\n"));
        }
        format!("#[allow(non_snake_case,clippy::too_many_arguments)]\npub fn {name}(device:&gpu_execution::Device,dim:{shape}{parameters})->gpu_execution::Result<()> {{\nlet n=gpu_execution::launch_size({size})?;\n{shortcut}{check}{setup}__map_{name}(device,dim{args})?;\n{finish}Ok(())\n}}\n")
    }
}
