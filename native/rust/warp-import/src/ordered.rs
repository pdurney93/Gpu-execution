// SPDX-License-Identifier: AGPL-3.0-only
//! Explicit ordered execution for atomics that need the old value or
//! collide at runtime-computed indices. No inter-workgroup spinlocks.
use super::*;

impl Compiler<'_> {
    pub(super) fn ordered_atomic(&mut self, c: &ast::ExprCall) -> Result<(String, Ty)> {
        if self.pure || !c.keywords.is_empty() {
            return Err("ordered atomics require a procedure".into());
        }
        let [array, indices @ .., input] = c.args.as_slice() else {
            return Err("expected atomic indices and an operand".into());
        };
        let dst = self.reference(array).ok_or("expected atomic destination")?;
        if self.ranks.get(&dst) != Some(&indices.len())
            || self.vectors.contains_key(&dst)
            || !(1..=3).contains(&indices.len())
        {
            return Err("expected one atomic index per scalar array dimension".into());
        }
        let mut coords = String::new();
        let mut offset = String::new();
        let mut bounds = Vec::new();
        for (axis, idx) in indices.iter().enumerate() {
            let (i, t) = self.expr(idx)?;
            if t != "i32" {
                return Err("expected int32 atomic index".into());
            }
            coords.push_str(&format!("let coord_{axis}={i};"));
            let size = if indices.len() == 1 {
                format!("length_{dst}")
            } else {
                self.axes.insert((dst.clone(), axis));
                format!("size_{dst}_{axis}")
            };
            bounds.push(format!("(coord_{axis}>=0i32 && coord_{axis}<{size})"));
            if axis == 0 {
                offset = "coord_0".into();
            } else {
                offset = format!("({offset}*{size}+coord_{axis})");
            }
        }
        let (x, ty) = self.expr(input)?;
        if ty != self.arrays[&dst] || matches!(ty, "u8" | "u16" | "i16") {
            return Err("invalid ordered atomic operands".into());
        }
        let update = match warp(&c.func) {
            // Make each rounded result observable before a later update
            // to the same row, even with relaxed device arithmetic.
            Some("atomic_add" | "atomic_sub") if ty == "f32" => {
                let sign = if warp(&c.func) == Some("atomic_add") { "+" } else { "-" };
                format!("{{let mut sum=prior{sign}inc;if sum.is_nan(){{sum=f32::NAN;}} sum}}")
            }
            Some("atomic_add") => "prior+inc".into(),
            Some("atomic_sub") if ty != "u32" => "prior-inc".into(),
            Some("atomic_min") => format!("{ty}::min(prior,inc)"),
            Some("atomic_max") => format!("{ty}::max(prior,inc)"),
            Some("atomic_or") if matches!(ty, "i32" | "u32" | "i64") => "prior|inc".into(),
            _ => return Err("unsupported ordered atomic".into()),
        };
        self.ordered_targets.insert(dst.clone());
        self.writes.insert(dst.clone());
        // Capture both arguments once before updating the slot. Returning
        // the old value also implements integer prefix reservations.
        let commit =
            format!("let prior=v_{dst}[location as usize]; v_{dst}[location as usize]={update};");
        let fixed = if indices.len() == 1 {
            self.constant_index(&indices[0])
        } else {
            None
        };
        let body = if self.scatter.is_some() {
            self.group_update(c, &dst, indices, ty)?;
            format!("let location={offset};{commit}prior")
        } else if let Some(slot) = fixed {
            self.require_slot(&dst, slot);
            format!("let location={offset};{commit}prior")
        } else {
            if indices.len() == 1 {
                self.lengths.insert(dst.clone());
            }
            self.ordered_checked = true;
            let valid = bounds.join(" && ");
            // Check individual coordinates before flattening so that a
            // bad column cannot alias the next row or overflow the offset.
            format!("let mut result=0{ty};if {valid}{{let location={offset};{commit}result=prior;}}else{{v___gpu_error[0usize]=1i32;}} result")
        };
        Ok((format!("{{{coords}let inc={x};{body}}}"), ty))
    }

    pub(super) fn ordered_wrapper(&self, name: &str, inner: &str, args: &[Argument]) -> String {
        let (parameters, inputs) = wrapper_args(args);
        format!("#[allow(non_snake_case,clippy::too_many_arguments)]
pub fn {name}(device:&gpu_execution::Device,dim:usize{parameters})->gpu_execution::Result<()> {{
    let mut error=device.scratch(1,0i32)?;
    {inner}(device,dim{inputs},&mut error)?;
    if error.read()?[0]!=0{{return Err(\"ordered atomic index out of bounds, discard partial outputs\".into());}}
    Ok(())
}}
")
    }
}

// Only a unit increment of a fixed integer slot produces an unambiguous
// consecutive reservation. Recognize the immediate consumer by its data
// dependency. A general computed scatter still uses the normal rejection.
impl Compiler<'_> {
    pub(super) fn append(
        &mut self,
        prev: Option<&Stmt>,
        store: &ast::StmtAssign,
    ) -> Result<Option<String>> {
        let (Some(Stmt::Assign(reserve)), [Expr::Subscript(dest)]) =
            (prev, store.targets.as_slice())
        else {
            return Ok(None);
        };
        let ([name], Expr::Call(call)) = (reserve.targets.as_slice(), reserve.value.as_ref())
        else {
            return Ok(None);
        };
        let (Some(slot), [counter, index, delta]) = (ident(name), call.args.as_slice()) else {
            return Ok(None);
        };
        if warp(&call.func) != Some("atomic_add")
            || symbols::integer(delta) != Some(1)
            || self.constant_index(index) != Some(0)
            || self.locals.get(slot) != Some(&"i32")
        {
            return Ok(None);
        }
        let Some(output) = self.reference(&dest.value) else {
            return Ok(None);
        };
        let same = self.reference(counter).as_ref() == Some(&output);
        let offset = match dest.slice.as_ref() {
            Expr::BinOp(b)
                if same
                    && b.op == ast::Operator::Add
                    && ((ident(&b.left) == Some(slot)
                        && symbols::integer(&b.right) == Some(1))
                        || (ident(&b.right) == Some(slot)
                            && symbols::integer(&b.left) == Some(1))) =>
            {
                1
            }
            other if !same && ident(other) == Some(slot) => 0,
            _ => return Ok(None),
        };
        if self.ranks.get(&output) != Some(&1) {
            return Ok(None);
        }
        let ty = self.arrays[&output];
        let width = self.vectors.get(&output).copied().unwrap_or(1);
        let writes = if width == 1 {
            let (val, t) = self.expr(&store.value)?;
            if t != ty {
                return Err("append type mismatch".into());
            }
            format!("v_{output}[at as usize]={val};")
        } else {
            let (bindings, types) = self.bind_product(&store.value, width)?;
            let mut text = bindings;
            for (j, t) in types.into_iter().enumerate() {
                if t != ty {
                    return Err("append vector type mismatch".into());
                }
                text.push_str(&format!(
                    "v_{output}[(at+{j}i32) as usize]=__gpu_tuple_{j};\n"
                ));
            }
            text
        };
        self.ordered_checked = true;
        self.ordered_targets.insert(output.clone());
        self.writes.insert(output.clone());
        self.lengths.insert(output.clone());
        Ok(Some(format!("if v_{slot}>=0i32 && v_{slot}<length_{output}/{width}i32-{offset}i32{{let at=(v_{slot}+{offset}i32)*{width}i32;{writes}}}else{{v___gpu_error[0usize]=2i32;}}")))
    }
}
