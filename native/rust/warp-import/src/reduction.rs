// SPDX-License-Identifier: AGPL-3.0-only
//! Fuse the map with the first level of a coalesced reduction tree.
//! Each static output slot has an independent accumulator. The item order
//! in each partial matches the original 32-way device reduction.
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

fn declare(local: &str, op: &str, ty: Ty) -> String {
    let mut init = format!("let mut {local}=0{ty};\n");
    // A path constant used as a binding initializer is a host value in
    // CubeCL. Assign it into a typed runtime variable instead.
    if matches!(op, "Max" | "Min") {
        init.push_str(&format!("{local}={};\n", neutral(op, ty)));
    }
    init
}

impl Compiler<'_> {
    fn contribution(&self, key: &str, slot: usize) -> String {
        if self.fusing {
            return format!("__gpu_value_{slot}_{key}");
        }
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
                    if self.fusing {
                        code.push_str(&declare(&dst, op, arg.ty));
                    } else {
                        code.push_str(&format!("{dst}={};\n", neutral(op, arg.ty)));
                    }
                }
            }
        }
        code
    }
    pub(super) fn fused_body(&self, arguments: &[Argument], map: &str) -> String {
        // The physical launch is shortened only after validating the original
        // extents. Recover the physical lane in the same row-major layout and
        // rebind all coordinates for each logical invocation.
        let mut lane = "tid_0".to_string();
        let mut n = "(len_0 as usize)".to_string();
        let mut coordinates = String::new();
        for axis in 1..self.indices.len() {
            lane = format!("({lane}*(len_{axis} as usize)+tid_{axis})");
            n = format!("({n}*(len_{axis} as usize))");
        }
        let mut item = "__gpu_position".to_string();
        for axis in (1..self.indices.len()).rev() {
            coordinates.push_str(&format!("let tid_{axis}={item}%(len_{axis} as usize);\n"));
            item = format!("({item}/(len_{axis} as usize))");
        }
        coordinates.push_str(&format!("let tid_0={item};\n"));
        let mut locals = String::new();
        let mut combine = String::new();
        let mut store = String::new();
        for arg in arguments {
            let key = &arg.name;
            let Some(channels) = self.reductions.get(key) else {
                continue;
            };
            for (&slot, &op) in channels {
                let total = format!("__gpu_sum_{slot}_{key}");
                let val = self.contribution(key, slot);
                locals.push_str(&declare(&total, op, arg.ty));
                let update = match op {
                    "Min" => format!("{total}={total}.min({val})"),
                    "Max" => format!("{total}={total}.max({val})"),
                    "BitOr" => format!("{total}|={val}"),
                    _ => format!("{total}+={val}"),
                };
                combine.push_str(&format!(
                    "if __gpu_step==0u32{{{total}={val};}}else{{{update};}}\n"
                ));
                store.push_str(&format!("v___gpu_acc_{slot}_{key}[__gpu_lane]={total};\n"));
            }
        }
        format!(
            "let __gpu_lane={lane};let __gpu_items={n};
            let __gpu_stride=(__gpu_items-1usize)/32usize+1usize;
            {locals}
            for __gpu_step in 0u32..32u32{{
                let __gpu_position=__gpu_lane+(__gpu_step as usize)*__gpu_stride;
                if __gpu_position<__gpu_items{{
                    {coordinates}
                    {map}
                    {combine}
                }}
            }}
            {store}"
        )
    }
    pub(super) fn atomic(&mut self, e: &Expr) -> Result<String> {
        let Expr::Call(c) = e else {
            return Err("expected a reduction call".into());
        };
        if self.ordered || self.scatter.is_some() {
            let (operation, _) = self.ordered_atomic(c)?;
            return Ok(format!("{{let __gpu_prior={operation};}}"));
        }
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
        if self.segments.is_some() {
            let (rhs, ty) = self.expr(value)?;
            if self.arrays[id] != ty {
                return Err("partial sum operand type mismatch".into());
            }
            self.writes.insert(id.into());
            return self.segments.as_mut().unwrap().accumulate(c, id, ty, rhs);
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
        if matches!(ty, "u8" | "u16" | "i16") {
            return Err("8-bit and 16-bit atomics require a wider counter".into());
        }
        if warp(&c.func) == Some("atomic_sub") {
            if ty == "u32" {
                return Err("unsigned atomic_sub is unsupported".into());
            }
            rhs = format!("(-{rhs})");
        }
        if op == "BitOr" && !matches!(ty, "i32" | "i64" | "u64" | "u32") {
            return Err("atomic_or requires an integer array".into());
        }
        if self.arrays[id] != ty {
            return Err("atomic operand type mismatch".into());
        }
        // A previous ordinary scalar write has already constrained the
        // launch to one invocation. Preserve intra-thread read-after-write
        // order, including when a later call observes the updated slot.
        let direct = self.single && !self.reductions.contains_key(id);
        // A tree adds the old value last, even when a single worker
        // issues two updates. Let the checked packet path replay FP32
        // sums against the original destination in worker order.
        if !direct && op == "Sum" && ty == "f32" {
            return Err("FP32 atomic sums require ordered updates or WARP_CHECKED=1".into());
        }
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
                "BitOr" => format!("{dst} |= {rhs};"),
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
        let field;
        let name = if let Some(id) = ident(&c.left) {
            if self.effects.modifies(id) {
                return None;
            }
            self.scalar_names.get(id)?
        } else {
            field = self.reference(&c.left)?;
            if self.locals.get(&field) != Some(&"i32")
                || !matches!(c.left.as_ref(), Expr::Attribute(_))
            {
                return None;
            }
            &field
        };
        let op = match c.ops.as_slice() {
            [ast::CmpOp::Lt] => "<",
            [ast::CmpOp::LtE] => "<=",
            [ast::CmpOp::Gt] => ">",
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
            allow_checked: self.allow_checked,
            fixed_generic: self.fixed_generic,
            sums: self.sums,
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
        let partials = if self.fusing { "n.div_ceil(32)" } else { "n" };
        let mut parameters = String::new();
        let mut check = String::new();
        let mut setup = String::new();
        let mut args = String::new();
        let mut finish = String::new();
        let mut pending = [None, None];
        for arg in arguments {
            let (id, ty) = (&arg.name, arg.ty);
            parameters.push_str(&arg.parameter());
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
                        "let mut tmp_{slot}_{id}=device.scratch_empty::<{ty}>({partials})?;\n"
                    ));
                    args.push_str(&format!(", &mut tmp_{slot}_{id}"));
                    // Only pair mandatory, independently bound scalar
                    // sums. Keep optional channels and multi-slot outputs
                    // on their existing per-slot paths.
                    if self.sums == SumOrder::Tree
                        && channels.len() == 1
                        && slot == 0
                        && required > 0
                        && op == "Sum"
                        && matches!(ty, "f32" | "f64")
                    {
                        let first = &mut pending[usize::from(ty == "f64")];
                        if let Some(prior) = first.take() {
                            finish.push_str(&format!(
                                "tmp_0_{prior}.sum_pair(&tmp_0_{id},v_{prior},v_{id})?;\n"
                            ));
                        } else {
                            *first = Some(id);
                        }
                        continue;
                    }
                    let fold = if self.sums == SumOrder::Input
                        && op == "Sum"
                        && matches!(ty, "f32" | "f64")
                    {
                        format!("tmp_{slot}_{id}.sum_in_order_at(v_{id},{slot})?;\n")
                    } else {
                        format!("tmp_{slot}_{id}.reduce_at(v_{id},{slot},gpu_execution::reduction::Reduce::{op})?;\n")
                    };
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
        for id in pending.into_iter().flatten() {
            finish.push_str(&format!(
                "tmp_0_{id}.reduce_at(v_{id},0,gpu_execution::reduction::Reduce::Sum)?;\n"
            ));
        }
        format!("#[allow(non_snake_case,clippy::too_many_arguments)]\npub fn {name}(device:&gpu_execution::Device,dim:{shape}{parameters})->gpu_execution::Result<()> {{\nlet n=gpu_execution::launch_size({size})?;\n{shortcut}{check}{setup}__map_{name}(device,dim{args})?;\n{finish}Ok(())\n}}\n")
    }
}
