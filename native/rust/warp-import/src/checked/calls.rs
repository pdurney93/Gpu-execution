// SPDX-License-Identifier: AGPL-3.0-only
//! Statically bind calls to the defining module and exact parameter types.
//! Value parameters are copied, while array and struct-array references
//! keep the original storage identity.
use super::*;
fn accepts(input: &Value<'_>, annotation: &Expr, module: &Symbols<'_>, alias: Option<Ty>) -> bool {
    match input {
        Value::Number(n) => {
            if let Some(key) = qualified(annotation) {
                if let Some(&(rows, cols, ty)) = module.local_shapes.get(&key) {
                    return n.shape == Shape { rows, cols, ty };
                }
            }
            if warp(annotation) == Some("mat33d") {
                return n.shape
                    == Shape {
                        ty: "f64",
                        rows: 3,
                        cols: 3,
                    };
            }
            if let Some(key) = ident(annotation) {
                if let Some((count, kind)) = module.constructors.get(key) {
                    return n.shape == Shape::vector(kind, *count as u32);
                }
            }
            let Ok(ty) = dtype(annotation, alias, &module.types) else {
                return false;
            };
            if let Some((count, kind)) = vector(ty) {
                n.shape == Shape::vector(kind, count as u32)
            } else {
                n.shape == Shape::scalar(ty)
            }
        }
        Value::Array(a) => {
            let Ok((ty, rank, width)) = record_parameter(annotation, alias, module) else {
                return false;
            };
            rank == a.rank as usize && width == a.width as usize && (ty == "generic" || a.ty == ty)
        }
        Value::Row(class, _) | Value::Object(class, _) => {
            let Some(key) = qualified(annotation) else {
                return false;
            };
            matches!(module.structure(&key),Some((expected,_)) if std::ptr::eq(*class,expected))
        }
        _ => false,
    }
}
impl Builder {
    fn helper<'a>(
        &mut self,
        s: &mut Frame<'a>,
        name: &str,
        call: &ast::ExprCall,
    ) -> Result<Value<'a>> {
        if self.depth >= 16 {
            return Err("recursive or excessive checked call depth".into());
        }
        let wrapped = s.module.wrapped.get(name).copied();
        let (module, integers, id) = if let Some((slot, _)) = wrapped {
            let (m, constants) = s.module.dependencies[slot].as_ref();
            (m, constants.clone(), name)
        } else if let Some((i, key)) = s.module.imported.get(name) {
            let (m, constants) = s.module.dependencies[*i].as_ref();
            (m, constants.clone(), key.as_str())
        } else {
            (s.module, s.integers.clone(), name)
        };
        let one;
        let candidates: &[_] = if let Some((_, f)) = wrapped {
            one = [f];
            &one
        } else {
            module.helpers.get(id).ok_or("unresolved helper")?
        };
        let mut inputs = vec![];
        for arg in &call.args {
            inputs.push(self.expr(s, arg)?);
        }
        for key in &call.keywords {
            inputs.push(self.expr(s, &key.value)?);
        }
        let mut found = None;
        'candidates: for &f in candidates {
            if !matches!(f.decorator_list.as_slice(),[x] if warp(x)==Some("func"))
                && wrapped.is_none()
                && intrinsics::declaration(f).is_none()
            {
                continue;
            }
            let Ok(positions) = symbols::helper_positions(f, call) else {
                continue;
            };
            let mut child = Frame::new(module, integers.clone(), &f.body);
            let mut values = vec![];
            for (arg, position) in f.args.args.iter().zip(positions) {
                let Some(annotation) = arg.def.annotation.as_deref() else {
                    continue 'candidates;
                };
                let value = match position {
                    Some(i) => inputs[i].clone(),
                    None => {
                        let Some(default) = arg.default.as_deref() else {
                            continue 'candidates;
                        };
                        if !symbols::literal_default(default) {
                            continue 'candidates;
                        }
                        self.expr(&mut child, default)?
                    }
                };
                if !accepts(&value, annotation, module, self.alias) {
                    continue 'candidates;
                }
                values.push(value);
            }
            if found.is_some() {
                return Err(format!("ambiguous checked overload {name}"));
            }
            found = Some((f, child, values));
        }
        let Some((f, mut child, values)) = found else {
            return Err(symbols::mismatch(name, candidates, call));
        };
        if let Some(declaration) = intrinsics::declaration(f) {
            if f.returns.is_none() {
                self.native_loop(f, declaration, &values)?;
                return Ok(Value::Void);
            }
            use intrinsics::Forward;
            let (op, _) = intrinsics::classify(f, declaration, self.alias, &module.types)?;
            let number = match op {
                Forward::Reserve { paired } => {
                    let at = if paired {
                        self.unary(Code::NOT, values[1].number()?.scalar()?, "i32")
                    } else {
                        self.int(0)
                    };
                    self.reserve_one(values[0].array()?, &[at])?
                }
                Forward::Bool(true) if s.span_helper => {
                    // The final hidden scalar selects the original host batch
                    // or one item per device worker. Keep the loop, branches,
                    // bounds checks and per-worker ownership unchanged.
                    self.host_flag = true;
                    let slot = (self.storage.len() + self.rank - 1) as u32;
                    let zero = self.int(0);
                    let host = self.scalar("bool");
                    self.emit(Code::LOAD, host.base, slot, zero.base);
                    host
                }
                Forward::Bool(x) => self.literal("bool", f64::from(x)),
                Forward::Integer(x) => self.int(x),
                Forward::Copy(i) => values[i].number()?.scalar()?,
                Forward::Sum(i, j) => {
                    self.calc(Code::ADD, values[i].number()?, values[j].number()?)?
                }
            };
            return Ok(Value::Number(number));
        }
        child.span_helper = s.span.is_some_and(|span| std::ptr::eq(span, call));
        if self.share && !child.span_helper {
            return match self.shared_call(s, child, f, values) {
                Err(e) => Err(format!("{name} -> {e}")),
                Ok(value) => Ok(value),
            };
        }
        for (arg, v) in f.args.args.iter().zip(values) {
            let key = arg.def.arg.as_str();
            // Read-only values can share registers. Caller mutations are
            // sequenced after the return and never affect the callee.
            let v = if child.effects.modifies(key) {
                self.duplicate(&v, false)?
            } else {
                v
            };
            child.local(key, v);
        }
        self.depth += 1;
        let result = self.body(&mut child, &f.body);
        self.depth -= 1;
        match result {
            Err(e) => Err(format!("{name} -> {e}")),
            Ok(v) => Ok(v),
        }
    }
    fn zero(&mut self, shape: Shape) -> Number {
        let out = self.alloc(shape);
        let zero = self.literal(shape.ty, 0.);
        for i in 0..shape.len() {
            self.emit(Code::MOV, out.base + i, zero.base, 0);
        }
        out
    }
    fn object<'a>(
        &mut self,
        class: &'a ast::StmtClassDef,
        module: &'a Symbols<'a>,
    ) -> Result<Value<'a>> {
        let mut fields = BTreeMap::new();
        for stmt in symbols::without_doc(&class.body) {
            let Stmt::AnnAssign(field) = stmt else {
                return Err("unsupported local record definition".into());
            };
            if field.value.is_some() {
                return Err("unsupported record default".into());
            }
            let key = ident(&field.target).ok_or("invalid record member")?;
            if let Some(name) = ident(&field.annotation) {
                if let Some(&(count, ty)) = module.constructors.get(name) {
                    fields.insert(
                        key.into(),
                        Value::Number(self.zero(Shape::vector(ty, count as u32))),
                    );
                    continue;
                }
            }
            let (ty, rank) = parameter(&field.annotation, self.alias, &module.types)?;
            if !matches!(
                ty,
                "f64" | "f32" | "i32" | "u8" | "u16" | "i16" | "u32" | "bool" | "i64" | "u64"
            ) && vector(ty).is_none()
            {
                return Err("unsupported local record field".into());
            }
            let shape = match vector(ty) {
                Some((n, t)) => Shape::vector(t, n as u32),
                None => Shape::scalar(ty),
            };
            if rank == 0 {
                fields.insert(key.into(), Value::Number(self.zero(shape)));
            } else {
                fields.insert(key.into(), Value::Unbound(shape, rank as u32));
            }
        }
        Ok(Value::Object(class, fields))
    }
    fn constructor(&mut self, s: &mut Frame<'_>, shape: Shape, args: &[Expr]) -> Result<Number> {
        if args.is_empty() {
            return Ok(self.zero(shape));
        }
        if args.len() != 1 && args.len() != shape.len() as usize {
            return Err("constructor arity mismatch".into());
        }
        let mut values = vec![];
        for e in args {
            if matches!(shape.ty, "i64" | "u64") {
                // Python represents a negative literal as unary minus. Read
                // its magnitude before the default int32 expression path.
                let (neg, magnitude) = match e {
                    Expr::UnaryOp(u) if u.op == ast::UnaryOp::USub => (true, &*u.operand),
                    _ => (false, e),
                };
                if let Expr::Constant(ast::ExprConstant { value: ast::Constant::Int(n), .. }) = magnitude {
                    let bits = n.to_string().parse::<u64>().map_err(|_| "integer exceeds 64 bits")?;
                    if shape.ty == "i64" && bits > i64::MAX as u64 + u64::from(neg) {
                        return Err("integer exceeds signed 64 bits".into());
                    }
                    let word = if neg { bits.wrapping_neg() } else { bits };
                    values.push(self.literal(shape.ty, f64::from_bits(word)));
                    continue;
                }
            }
            // Explicit double conversion preserves the host expression's
            // binary64 value, just like a direct floating literal.
            if shape.ty == "f64" {
                if let Expr::Call(inner) = e {
                    if warp(&inner.func) == Some("static") && inner.keywords.is_empty()
                        && inner.args.len() == 1 && !s.defined.contains("wp")
                        && !s.effects.rebinds("wp")
                    {
                        if let Some(x) = symbols::static_float(
                            &inner.args[0], &s.integers, &s.module.constants,
                            |name| s.defined.contains(name) || s.effects.rebinds(name),
                        ) {
                            values.push(self.literal("f64", x));
                            continue;
                        }
                    }
                }
            }
            let arg = if let ("f64", Some(x)) = (
                shape.ty,
                s.module.double_literal(e, |root| {
                    s.defined.contains(root) || s.effects.rebinds(root)
                }),
            ) {
                self.literal("f64", x)
            } else {
                self.expr(s, e)?.number()?
            };
            if shape.len() > 1 && shape.ty != "bool" && arg.shape.ty == "bool" {
                return Err("numeric components require an explicit cast from bool".into());
            }
            if args.len() == 1 && arg.shape.len() > 1 {
                if shape.cols != 1 || shape.rows != arg.shape.rows || arg.shape.cols != 1 {
                    return Err("vector copy requires matching lengths".into());
                }
                let out = self.alloc(shape);
                for i in 0..shape.len() {
                    let v = self.cast(shape.ty, arg.component(i))?;
                    self.copy(out.component(i), v)?;
                }
                return Ok(out);
            }
            values.push(self.cast(shape.ty, arg)?);
        }
        if shape.len() == 1 {
            return Ok(values[0]);
        }
        let out = self.alloc(shape);
        for i in 0..shape.len() {
            self.copy(out.component(i), values[i as usize % values.len()])?;
        }
        Ok(out)
    }
    fn identity(&mut self, s: &Frame<'_>, call: &ast::ExprCall) -> Result<Number> {
        let mut n = None;
        let mut ty = None;
        for k in &call.keywords {
            match k.arg.as_deref() {
                Some("n") => n = symbols::integer(&k.value),
                Some("dtype") => ty = Some(dtype(&k.value, self.alias, &s.module.types)?),
                _ => return Err("unsupported identity option".into()),
            }
        }
        if !call.args.is_empty() || call.keywords.len() != 2 || n != Some(3) || ty != Some("f64") {
            return Err("expected a double 3x3 identity".into());
        }
        let v = self.zero(Shape {
            ty: "f64",
            rows: 3,
            cols: 3,
        });
        let one = self.literal("f64", 1.);
        for i in [0, 4, 8] {
            self.copy(v.component(i), one)?;
        }
        Ok(v)
    }
    pub(super) fn call<'a>(&mut self, s: &mut Frame<'a>, c: &ast::ExprCall) -> Result<Value<'a>> {
        if let Some(sample) = crate::expression::type_sample(c) {
            if s.defined.contains("type")
                || s.effects.rebinds("type")
                || s.module.has_helper("type")
            {
                return Err("shadowed type query".into());
            }
            let a = self.expr(s, &sample.value)?.array()?;
            if a.width != 1 || items(&sample.slice).len() != a.rank as usize {
                return Err("type query must select one scalar array element".into());
            }
            return Ok(Value::Number(self.constructor(
                s,
                Shape::scalar(a.ty),
                &c.args,
            )?));
        }
        if let Expr::Attribute(attr) = c.func.as_ref() {
            if attr.attr.as_str() == "dtype" && c.keywords.is_empty() {
                if let Some(id) = ident(&attr.value) {
                    if let Some(Value::Array(a)) = s.locals.get(id) {
                        if a.width == 1 && s.defined.contains(id) {
                            return Ok(Value::Number(self.constructor(s, Shape::scalar(a.ty), &c.args)?));
                        }
                    }
                }
            }
        }
        let name = qualified(&c.func).ok_or("dynamic callee")?;
        let root = name.split('.').next().ok_or("empty callee")?;
        if s.defined.contains(root) || s.effects.rebinds(root) {
            return Err(format!("shadowed callee {name}"));
        }
        if s.module.has_helper(&name) || s.module.wrapped.contains_key(&name) {
            return self.helper(s, &name, c);
        }
        if warp(&c.func) == Some("identity") {
            return Ok(Value::Number(self.identity(s, c)?));
        }
        if !c.keywords.is_empty() && !matches!(warp(&c.func), Some("tile_load" | "tile_store")) {
            return Err(format!("unsupported keyword argument to {name}"));
        }
        if warp(&c.func) == Some("static") {
            let [arg] = c.args.as_slice() else {
                return Err("wp.static requires one literal or module integer".into());
            };
            if !s.defined.contains("WP_FLOAT") && !s.effects.rebinds("WP_FLOAT") {
                if let Some(flag) = symbols::precision_test(arg, self.alias, &s.module.types) {
                    return Ok(Value::Number(self.literal("bool", f64::from(flag))));
                }
            }
            if let Some(value) = symbols::integer(arg) {
                return Ok(Value::Number(self.int(value)));
            }
            if let Some(key) = qualified(arg) {
                let root = key.split('.').next().ok_or("invalid constant")?;
                if !s.defined.contains(root) && !s.effects.rebinds(root) {
                    if let Some(&value) = s.integers.get(&key) {
                        return Ok(Value::Number(self.int(value)));
                    }
                }
            }
            return Err("wp.static requires a compile-time integer".into());
        }
        if let Some((class, m)) = s.module.structure(&name) {
            if !c.args.is_empty() {
                return Err("expected an empty record constructor".into());
            }
            return self.object(class, m);
        }
        let shape = if let Some(&(rows, cols, ty)) = s.module.local_shapes.get(&name) {
            Some(Shape { rows, cols, ty })
        } else if let Some(&(n, ty)) = s.module.constructors.get(&name) {
            Some(Shape::vector(ty, n as u32))
        } else if warp(&c.func) == Some("mat33d") {
            Some(Shape {
                ty: "f64",
                rows: 3,
                cols: 3,
            })
        } else if let Ok(t) = dtype(&c.func, self.alias, &s.module.types) {
            if let Some((n, ty)) = vector(t) {
                Some(Shape::vector(ty, n as u32))
            } else {
                Some(Shape::scalar(t))
            }
        } else {
            None
        };
        if let Some(shape) = shape {
            return Ok(Value::Number(self.constructor(s, shape, &c.args)?));
        }
        let op = if matches!(name.as_str(), "min" | "max" | "abs") {
            Some(name.as_str())
        } else {
            warp(&c.func)
        };
        let Some(op) = op else {
            return Err(format!("unresolved call {name}"));
        };
        if op == "cast" {
            let [expr, target] = c.args.as_slice() else {
                return Err("wp.cast expects a value and target type".into());
            };
            let ty = dtype(target, self.alias, &s.module.types)?;
            let v = self.expr(s, expr)?.number()?.scalar()?;
            if !matches!(ty, "f64" | "i64" | "u64")
                || !matches!(v.shape.ty, "f64" | "i64" | "u64")
            {
                return Err("checked wp.cast requires two 64-bit scalar types".into());
            }
            return Ok(Value::Number(self.unary(Code::MOV, v, ty)));
        }
        if op == "eig3" || op == "transpose" {
            let [matrix] = c.args.as_slice() else {
                return Err("expected one matrix".into());
            };
            let matrix = self.expr(s, matrix)?.number()?;
            return self.matrix(op, matrix);
        }
        if op == "lower_bound" {
            let [array, target] = c.args.as_slice() else {
                return Err("wp.lower_bound expects an array and scalar value".into());
            };
            let array = self.expr(s, array)?.array()?;
            let target = self.expr(s, target)?.number()?;
            if array.rank != 1 || array.width != 1 || array.ty != target.shape.ty {
                return Err(
                    "wp.lower_bound expects a matching one-dimensional scalar array".into(),
                );
            }
            return self.lower_bound(array, target).map(Value::Number);
        }
        if op == "mesh_eval_position" {
            let [mesh, face, u, v] = c.args.as_slice() else {
                return Err(
                    "wp.mesh_eval_position expects a mesh handle, face, and two coordinates".into(),
                );
            };
            let mesh = self.expr(s, mesh)?.number()?.scalar()?;
            if !matches!(mesh.shape.ty, "u64" | "i64") {
                return Err("wp.mesh_eval_position expects a 64-bit mesh handle".into());
            }
            let face = self.expr(s, face)?.number()?.index()?;
            let u = self.expr(s, u)?.number()?.scalar()?;
            let v = self.expr(s, v)?.number()?.scalar()?;
            if !matches!(u.shape.ty, "f32" | "f64") || u.shape.ty != v.shape.ty {
                return Err(
                    "wp.mesh_eval_position expects matching float barycentric coordinates".into(),
                );
            }
            let input = self.alloc(Shape::vector("f64", 2));
            let mesh = self.resource(mesh);
            let face = self.cast("f64", face)?;
            self.copy(input.component(0), mesh)?;
            self.copy(input.component(1), face)?;
            let out = self.alloc(Shape::vector("f32", 3));
            let u = self.cast("f32", u)?;
            let v = self.cast("f32", v)?;
            self.copy(out.component(0), u)?;
            self.copy(out.component(1), v)?;
            self.emit(
                Code::MESH_EVAL_POSITION,
                execution_ir::lanes(out.base, 3)?,
                execution_ir::lanes(input.base, 2)?,
                0,
            );
            return Ok(Value::Number(out));
        }
        if op == "mesh_query_point_sign_normal" {
            let [mesh, point, max_dist] = c.args.as_slice() else {
                return Err(
                    "wp.mesh_query_point_sign_normal expects a handle, point, and distance".into(),
                );
            };
            let mesh = self.expr(s, mesh)?.number()?.scalar()?;
            let point = self.expr(s, point)?.number()?;
            let max_dist = self.expr(s, max_dist)?.number()?.scalar()?;
            if !matches!(mesh.shape.ty, "u64" | "i64")
                || point.shape.rows != 3
                || point.shape.cols != 1
                || !matches!(point.shape.ty, "f32" | "f64")
                || point.shape.ty != max_dist.shape.ty
            {
                return Err("invalid mesh point query arguments".into());
            }
            let input = self.alloc(Shape::vector("f64", 5));
            let mesh = self.resource(mesh);
            self.copy(input.component(0), mesh)?;
            for component in 0..3 {
                let value = self.cast("f64", point.component(component))?;
                self.copy(input.component(component + 1), value)?;
            }
            let max_dist = self.cast("f64", max_dist)?;
            self.copy(input.component(4), max_dist)?;
            let out = self.alloc(Shape::vector("f32", 5));
            self.emit(
                Code::MESH_QUERY_POINT,
                execution_ir::lanes(out.base, 5)?,
                execution_ir::lanes(input.base, 5)?,
                0,
            );
            let result = self.cast("bool", out.component(0))?;
            let sign = out.component(1);
            let face = self.cast("i32", out.component(2))?;
            let u = out.component(3);
            let v = out.component(4);
            return Ok(Value::Native(BTreeMap::from([
                ("result".into(), Value::Number(result)),
                ("sign".into(), Value::Number(sign)),
                ("face".into(), Value::Number(face)),
                ("u".into(), Value::Number(u)),
                ("v".into(), Value::Number(v)),
            ])));
        }
        if op == "mesh_query_ray" {
            let [mesh, origin, direction, max_t] = c.args.as_slice() else {
                return Err(
                    "wp.mesh_query_ray expects a handle, origin, direction, and max distance"
                        .into(),
                );
            };
            let mesh = self.expr(s, mesh)?.number()?.scalar()?;
            let origin = self.expr(s, origin)?.number()?;
            let direction = self.expr(s, direction)?.number()?;
            let max_t = self.expr(s, max_t)?.number()?.scalar()?;
            if !matches!(mesh.shape.ty, "u64" | "i64")
                || origin.shape.rows != 3
                || direction.shape != origin.shape
                || !matches!(origin.shape.ty, "f32" | "f64")
                || origin.shape.ty != max_t.shape.ty
            {
                return Err("invalid mesh ray query arguments".into());
            }
            let input = self.alloc(Shape::vector("f64", 8));
            let mesh = self.resource(mesh);
            self.copy(input.component(0), mesh)?;
            for component in 0..3 {
                let a = self.cast("f64", origin.component(component))?;
                let b = self.cast("f64", direction.component(component))?;
                self.copy(input.component(component + 1), a)?;
                self.copy(input.component(component + 4), b)?;
            }
            let max_t = self.cast("f64", max_t)?;
            self.copy(input.component(7), max_t)?;
            let out = self.alloc(Shape::vector("f32", 9));
            self.emit(
                Code::MESH_QUERY_RAY,
                execution_ir::lanes(out.base, 9)?,
                execution_ir::lanes(input.base, 8)?,
                0,
            );
            let result = self.cast("bool", out.component(0))?;
            let normal = Number {
                shape: Shape::vector("f32", 3),
                base: out.base + 6,
                known: None,
            };
            return Ok(Value::Native(BTreeMap::from([
                ("result".into(), Value::Number(result)),
                ("sign".into(), Value::Number(out.component(1))),
                (
                    "face".into(),
                    Value::Number(self.cast("i32", out.component(2))?),
                ),
                ("t".into(), Value::Number(out.component(3))),
                ("u".into(), Value::Number(out.component(4))),
                ("v".into(), Value::Number(out.component(5))),
                ("normal".into(), Value::Number(normal)),
            ])));
        }
        if op == "volume_world_to_index" {
            let [volume, point] = c.args.as_slice() else {
                return Err("wp.volume_world_to_index expects a volume handle and point".into());
            };
            let volume = self.expr(s, volume)?.number()?.scalar()?;
            let point = self.expr(s, point)?.number()?;
            if !matches!(volume.shape.ty, "u64" | "i64")
                || point.shape.rows != 3
                || point.shape.cols != 1
                || !matches!(point.shape.ty, "f32" | "f64")
            {
                return Err("invalid volume world-to-index arguments".into());
            }
            let input = self.alloc(Shape::vector("f64", 4));
            let volume = self.resource(volume);
            self.copy(input.component(0), volume)?;
            for component in 0..3 {
                let value = self.cast("f64", point.component(component))?;
                self.copy(input.component(component + 1), value)?;
            }
            let out = self.alloc(Shape::vector("f32", 3));
            self.emit(
                Code::VOLUME_WORLD_TO_INDEX,
                execution_ir::lanes(out.base, 3)?,
                execution_ir::lanes(input.base, 4)?,
                0,
            );
            return Ok(Value::Number(out));
        }
        if op == "volume_sample_grad_f" {
            let [volume, point, mode, gradient] = c.args.as_slice() else {
                return Err(
                    "wp.volume_sample_grad_f expects a volume, point, mode, and gradient output"
                        .into(),
                );
            };
            let volume = self.expr(s, volume)?.number()?.scalar()?;
            let point = self.expr(s, point)?.number()?;
            let mode = match qualified(mode).as_deref() {
                Some("wp.Volume.LINEAR") => self.int(1),
                Some("wp.Volume.CLOSEST") => self.int(0),
                _ => self.expr(s, mode)?.number()?.index()?,
            };
            let target = ident(gradient).ok_or("volume gradient output must be a local vector")?;
            let Some(Value::Number(target)) = s.locals.get(target).cloned() else {
                return Err("volume gradient output must be a local vector".into());
            };
            if !matches!(volume.shape.ty, "u64" | "i64")
                || point.shape.rows != 3
                || point.shape.cols != 1
                || point.shape.ty != "f32"
                || target.shape != Shape::vector("f32", 3)
            {
                return Err("invalid volume sample gradient arguments".into());
            }
            let input = self.alloc(Shape::vector("f64", 5));
            let volume = self.resource(volume);
            self.copy(input.component(0), volume)?;
            for component in 0..3 {
                let value = self.cast("f64", point.component(component))?;
                self.copy(input.component(component + 1), value)?;
            }
            let mode = self.cast("f64", mode)?;
            self.copy(input.component(4), mode)?;
            let out = self.alloc(Shape::vector("f32", 4));
            self.emit(
                Code::VOLUME_SAMPLE_GRAD_F,
                execution_ir::lanes(out.base, 4)?,
                execution_ir::lanes(input.base, 5)?,
                0,
            );
            let sample = out.component(0);
            let gradient = Number {
                shape: Shape::vector("f32", 3),
                base: out.base + 1,
                known: None,
            };
            self.copy(target, gradient)?;
            return Ok(Value::Number(sample));
        }
        if op == "intersect_tri_tri" {
            if c.args.len() != 6 {
                return Err("wp.intersect_tri_tri expects six triangle vertices".into());
            }
            let input = self.alloc(Shape::vector("f32", 18));
            for (vertex, arg) in c.args.iter().enumerate() {
                let value = self.expr(s, arg)?.number()?;
                if value.shape != Shape::vector("f32", 3) {
                    return Err("wp.intersect_tri_tri expects six vec3f vertices".into());
                }
                for component in 0..3 {
                    self.copy(
                        input.component((vertex * 3 + component) as u32),
                        value.component(component as u32),
                    )?;
                }
            }
            let out = self.scalar("i32");
            self.emit(
                Code::INTERSECT_TRI_TRI,
                out.base,
                execution_ir::lanes(input.base, 18)?,
                0,
            );
            return Ok(Value::Number(out));
        }
        if op == "mesh_query_aabb" {
            let [mesh, lower, upper] = c.args.as_slice() else {
                return Err("wp.mesh_query_aabb expects a mesh handle and two bounds".into());
            };
            let mesh = self.expr(s, mesh)?.number()?.scalar()?;
            let lower = self.expr(s, lower)?.number()?;
            let upper = self.expr(s, upper)?.number()?;
            if !matches!(mesh.shape.ty, "u64" | "i64")
                || lower.shape != Shape::vector("f32", 3)
                || upper.shape != lower.shape
            {
                return Err("invalid mesh AABB query arguments".into());
            }
            let input = self.alloc(Shape::vector("f64", 7));
            let mesh = self.resource(mesh);
            self.copy(input.component(0), mesh)?;
            for component in 0..3 {
                let lo = self.cast("f64", lower.component(component))?;
                let hi = self.cast("f64", upper.component(component))?;
                self.copy(input.component(component + 1), lo)?;
                self.copy(input.component(component + 4), hi)?;
            }
            let state = self.scalar("u64");
            self.emit(
                Code::MESH_AABB_QUERY_NEW,
                state.base,
                execution_ir::lanes(input.base, 7)?,
                0,
            );
            return Ok(Value::MeshAabbQuery(state));
        }
        if op == "hash_grid_point_id" {
            let [grid, sorted_index] = c.args.as_slice() else {
                return Err("wp.hash_grid_point_id expects a grid handle and sorted index".into());
            };
            let grid = self.expr(s, grid)?.number()?.scalar()?;
            if !matches!(grid.shape.ty, "u64" | "i64") {
                return Err("wp.hash_grid_point_id expects a 64-bit grid handle".into());
            }
            let grid = self.resource(grid);
            let sorted_index = self.expr(s, sorted_index)?.number()?.index()?;
            let out = self.scalar("i32");
            self.emit(
                Code::HASH_GRID_POINT_ID,
                out.base,
                grid.base,
                sorted_index.base,
            );
            return Ok(Value::Number(out));
        }
        if op == "hash_grid_query" {
            if !(c.args.len() == 3 || c.args.len() == 4) {
                return Err(
                    "wp.hash_grid_query expects a handle, position, radius, and optional group"
                        .into(),
                );
            }
            if c.args.len() == 4 {
                return Err(
                    "grouped hash-grid queries are not supported by the checked CPU ABI".into(),
                );
            }
            let grid = self.expr(s, &c.args[0])?.number()?.scalar()?;
            if !matches!(grid.shape.ty, "u64" | "i64") {
                return Err("wp.hash_grid_query expects a 64-bit grid handle".into());
            }
            let point = self.expr(s, &c.args[1])?.number()?;
            if point.shape.rows != 3
                || point.shape.cols != 1
                || !matches!(point.shape.ty, "f32" | "f64")
            {
                return Err("wp.hash_grid_query expects a three-component float position".into());
            }
            let radius = self.expr(s, &c.args[2])?.number()?.scalar()?;
            if !matches!(radius.shape.ty, "f32" | "f64") || point.shape.ty != radius.shape.ty {
                return Err("wp.hash_grid_query expects a matching float radius".into());
            }
            let packed = self.alloc(Shape::vector("f64", 5));
            let grid = self.resource(grid);
            self.copy(packed.component(0), grid)?;
            for component in 0..3 {
                let value = self.cast("f64", point.component(component))?;
                self.copy(packed.component(component + 1), value)?;
            }
            let radius = self.cast("f64", radius)?;
            self.copy(packed.component(4), radius)?;
            let state = self.scalar("u64");
            self.emit(
                Code::HASH_GRID_QUERY_NEW,
                state.base,
                execution_ir::lanes(packed.base, 5)?,
                0,
            );
            return Ok(Value::GridQuery(state));
        }
        if op == "atomic_cas" {
            let [array, index, expected, replacement] = c.args.as_slice() else {
                return Err(
                    "checked atomic_cas expects an array, index, compare value, and replacement"
                        .into(),
                );
            };
            let array = self.expr(s, array)?.array()?;
            let index = self.expr(s, index)?.number()?.index()?;
            let expected = self.expr(s, expected)?.number()?;
            let replacement = self.expr(s, replacement)?.number()?;
            if index.known != Some(0) {
                return self
                    .atomic_cas_indexed(array, index, expected, replacement)
                    .map(Value::Number);
            }
            return self
                .atomic_cas(array, index, expected, replacement)
                .map(Value::Number);
        }
        if op == "atomic_exch" {
            let [array, index, value] = c.args.as_slice() else {
                return Err("checked atomic_exch expects an array, index, and replacement".into());
            };
            let array = self.expr(s, array)?.array()?;
            let index = self.expr(s, index)?.number()?.index()?;
            let value = self.expr(s, value)?.number()?;
            return self.atomic_exchange(array, index, value).map(Value::Number);
        }
        if op == "printf" {
            let [Expr::Constant(fmt), arg] = c.args.as_slice() else {
                return Err("expected printf(literal, int32)".into());
            };
            let Constant::Str(text) = &fmt.value else {
                return Err("expected literal printf format".into());
            };
            if !c.keywords.is_empty() || text.len() > 256 || text.contains('\0')
                || !text.contains("%d") || text.matches('%').count() != 1
            {
                return Err("printf supports one %d and at most 256 UTF-8 bytes".into());
            }
            let number = self.expr(s, arg)?.number()?;
            if number.shape != Shape::scalar("i32") {
                return Err("printf %d expects int32".into());
            }
            let offset = self.constants.len() as u32;
            self.constants.extend(text.bytes().map(f64::from));
            self.emit(Code::PRINT_I32, number.base, offset, text.len() as u32);
            return Ok(Value::Void);
        }
        if op == "rand_init" {
            if !c.keywords.is_empty() || !(1..=2).contains(&c.args.len()) {
                return Err("checked rand_init expects a seed and optional offset".into());
            }
            let seed = self.expr(s, &c.args[0])?.number()?.index()?;
            let state = self.scalar("u32");
            if c.args.len() == 2 {
                let offset = self.expr(s, &c.args[1])?.number()?.index()?;
                self.emit(Code::RNG_INIT, state.base, seed.base, offset.base);
            } else {
                self.emit(Code::RNG_INIT_ONE, state.base, seed.base, 0);
            }
            return Ok(Value::Number(state));
        }
        if op == "randf" {
            let [expr] = c.args.as_slice() else {
                return Err("checked randf expects one mutable random state".into());
            };
            if !c.keywords.is_empty() || ident(expr).is_none() {
                return Err("checked randf expects a named random state".into());
            }
            let state = self.expr(s, expr)?.number()?;
            if state.shape != Shape::scalar("u32") {
                return Err("checked randf state must be uint32".into());
            }
            let value = self.scalar("f32");
            self.emit(Code::RNG_STEP, state.base, 0, value.base);
            return Ok(Value::Number(value));
        }
        if op == "tile_load" {
            let [array] = c.args.as_slice() else {
                return Err("checked tile_load expects one array".into());
            };
            let shape = c
                .keywords
                .iter()
                .find(|k| k.arg.as_deref() == Some("shape"))
                .map(|k| items(&k.value))
                .ok_or("checked tile_load needs a literal shape")?;
            let offsets = c
                .keywords
                .iter()
                .find(|k| k.arg.as_deref() == Some("offset"))
                .map(|k| items(&k.value))
                .ok_or("checked tile_load needs an offset")?;
            let [rows, cols] = shape else {
                return Err("checked tile_load needs a two-dimensional shape".into());
            };
            if offsets.len() != 2 {
                return Err("checked tile_load needs a two-dimensional offset".into());
            }
            let integer = |expr: &Expr| {
                symbols::integer(expr)
                    .or_else(|| qualified(expr).and_then(|key| s.integers.get(&key).copied()))
            };
            let rows = integer(rows)
                .filter(|n| (1..=512).contains(n))
                .ok_or("unsupported checked tile shape")? as u32;
            let cols = integer(cols)
                .filter(|n| (1..=512).contains(n))
                .ok_or("unsupported checked tile shape")? as u32;
            if rows * cols > 512 {
                return Err("checked tile exceeds the static element limit".into());
            }
            let array = self.expr(s, array)?.array()?;
            if array.rank != 2 {
                return Err("checked tile_load requires a rank-two array".into());
            }
            let bases = [
                self.expr(s, &offsets[0])?.number()?.index()?,
                self.expr(s, &offsets[1])?.number()?.index()?,
            ];
            let mut values = Vec::with_capacity((rows * cols) as usize);
            for row in 0..rows {
                for col in 0..cols {
                    let row = self.int(row as i32);
                    let col = self.int(col as i32);
                    let r = self.calc(Code::I_ADD, bases[0], row)?;
                    let c = self.calc(Code::I_ADD, bases[1], col)?;
                    let at = self.offset(array, &[r, c])?;
                    values.push(self.load(array, at)?);
                }
            }
            return Ok(Value::Tile(Tile { rows, cols, values }));
        }
        if op == "tile_transpose" {
            let [tile] = c.args.as_slice() else {
                return Err("checked tile_transpose expects one tile".into());
            };
            let Value::Tile(tile) = self.expr(s, tile)? else {
                return Err("checked tile_transpose expects a tile".into());
            };
            let mut values = Vec::with_capacity(tile.values.len());
            for row in 0..tile.cols {
                for col in 0..tile.rows {
                    values.push(tile.values[(col * tile.cols + row) as usize]);
                }
            }
            return Ok(Value::Tile(Tile {
                rows: tile.cols,
                cols: tile.rows,
                values,
            }));
        }
        if matches!(op, "tile_fft" | "tile_ifft") {
            let [expr] = c.args.as_slice() else {
                return Err("checked tile FFT expects one tile".into());
            };
            let key = ident(expr).ok_or("checked tile FFT requires a named tile")?;
            let Value::Tile(tile) = self.expr(s, expr)? else {
                return Err("checked tile FFT expects a tile".into());
            };
            let n = tile.cols as usize;
            if !n.is_power_of_two()
                || tile
                    .values
                    .iter()
                    .any(|v| v.shape != Shape::vector("f32", 2))
            {
                return Err("checked tile FFT requires a power-of-two vec2f row length".into());
            }
            let bits = n.trailing_zeros();
            let mut values = Vec::with_capacity(tile.values.len());
            for row in tile.values.chunks_exact(n) {
                for i in 0..n {
                    let source = if n == 1 { 0 } else { i.reverse_bits() >> (usize::BITS - bits) };
                    values.push(row[source]);
                }
            }
            let direction = if op == "tile_ifft" { 1.0 } else { -1.0 };
            let mut length = 2;
            while length <= n {
                let half = length / 2;
                let mut next = vec![values[0]; values.len()];
                for start in (0..values.len()).step_by(length) {
                    for j in 0..half {
                        let even = values[start + j];
                        let odd = values[start + j + half];
                        let angle = direction * std::f64::consts::TAU * j as f64 / length as f64;
                        let real = self.literal("f32", angle.cos());
                        let imag = self.literal("f32", angle.sin());
                        let rr = self.calc(Code::MUL, odd.component(0), real)?;
                        let ii = self.calc(Code::MUL, odd.component(1), imag)?;
                        let ri = self.calc(Code::MUL, odd.component(0), imag)?;
                        let ir = self.calc(Code::MUL, odd.component(1), real)?;
                        let tr = self.calc(Code::SUB, rr, ii)?;
                        let ti = self.calc(Code::ADD, ri, ir)?;
                        let ur = self.calc(Code::ADD, even.component(0), tr)?;
                        let ui = self.calc(Code::ADD, even.component(1), ti)?;
                        let lr = self.calc(Code::SUB, even.component(0), tr)?;
                        let li = self.calc(Code::SUB, even.component(1), ti)?;
                        let upper = self.alloc(Shape::vector("f32", 2));
                        let lower = self.alloc(Shape::vector("f32", 2));
                        self.copy(upper.component(0), ur)?;
                        self.copy(upper.component(1), ui)?;
                        self.copy(lower.component(0), lr)?;
                        self.copy(lower.component(1), li)?;
                        next[start + j] = upper;
                        next[start + j + half] = lower;
                    }
                }
                values = next;
                length *= 2;
            }
            s.locals.insert(
                key.to_owned(),
                Value::Tile(Tile {
                    rows: tile.rows,
                    cols: tile.cols,
                    values,
                }),
            );
            return Ok(Value::Void);
        }
        if op == "tile_store" {
            let [array, tile] = c.args.as_slice() else {
                return Err("checked tile_store expects an array and tile".into());
            };
            let array = self.expr(s, array)?.array()?;
            if self.group.as_ref().is_some_and(|g| g.call == Some(c.range)) && self.depth == 0 {
                return self.reduce(s, c, array, tile);
            }
            let Value::Tile(tile) = self.expr(s, tile)? else {
                return Err("checked tile_store expects a tile".into());
            };
            let offsets = c
                .keywords
                .iter()
                .find(|k| k.arg.as_deref() == Some("offset"))
                .map(|k| items(&k.value))
                .ok_or("checked tile_store needs an offset")?;
            if array.rank != 2 || offsets.len() != 2 {
                return Err("checked tile_store expects rank-two storage and offset".into());
            }
            let bases = [
                self.expr(s, &offsets[0])?.number()?.index()?,
                self.expr(s, &offsets[1])?.number()?.index()?,
            ];
            for row in 0..tile.rows {
                for col in 0..tile.cols {
                    let row_offset = self.int(row as i32);
                    let col_offset = self.int(col as i32);
                    let r = self.calc(Code::I_ADD, bases[0], row_offset)?;
                    let c = self.calc(Code::I_ADD, bases[1], col_offset)?;
                    let at = self.offset(array, &[r, c])?;
                    self.store(array, at, tile.values[(row * tile.cols + col) as usize])?;
                }
            }
            return Ok(Value::Void);
        }
        if op == "tile_atomic_add" {
            let [array, sum] = c.args.as_slice() else {
                return Err("checked tile atomic add expects an output and scalar tile sum".into());
            };
            let sum = self.expr(s, sum)?.number()?;
            if !self.tile_sums.remove(&sum.base) {
                return Err("checked tile atomic add expects a scalar wp.tile_sum result".into());
            }
            if sum.shape.len() != 1 {
                return Err("checked tile atomic add expects a scalar wp.tile_sum result".into());
            }
            let output = self.expr(s, array)?.array()?;
            if output.rank != 1 {
                return Err("checked tile atomic add expects a one-dimensional output".into());
            }
            let zero = self.int(0);
            self.atomic(Code::F_ATOMIC_ADD, output, &[zero], sum)?;
            return Ok(Value::Void);
        }
        let mut args = vec![];
        for arg in &c.args {
            args.push(self.expr(s, arg)?);
        }
        if matches!(op, "atomic_add" | "atomic_sub" | "atomic_max" | "atomic_or" | "atomic_min") && args.len() >= 3
        {
            let output = args[0].array()?;
            let mut indices = vec![];
            for v in &args[1..args.len() - 1] {
                indices.push(v.number()?.index()?);
            }
            if op == "atomic_add"
                && output.ty == "i32"
                && c.args.last().and_then(crate::symbols::integer) == Some(1)
                && args.last().unwrap().number()?.shape == Shape::scalar("i32")
            {
                return self.reserve_one(output, &indices).map(Value::Number);
            }
            if op == "atomic_add"
                && output.ty == "i32"
                && args.last().unwrap().number()?.known == Some(0)
            {
                return self.atomic_load(output, &indices).map(Value::Number);
            }
            if op == "atomic_min" && output.ty == "i32" {
                let value = args.last().unwrap().number()?;
                return self
                    .atomic_min_value(output, &indices, value)
                    .map(Value::Number);
            }
            let code = match (output.ty, op) {
                ("f64" | "f32", "atomic_add" | "atomic_sub") => Code::F_ATOMIC_ADD,
                ("f64" | "f32", "atomic_max") => Code::F_ATOMIC_MAX,
                ("f64" | "f32", "atomic_min") => Code::F_ATOMIC_MIN,
                ("i64", "atomic_max") => Code::W_ATOMIC_MAX,
                ("i64" | "u64", "atomic_add") => Code::W_ATOMIC_ADD,
                ("i32", "atomic_add") => Code::I_ATOMIC_ADD,
                ("i32" | "u32", "atomic_or") => Code::I_ATOMIC_OR,
                ("i32", "atomic_max") => Code::I_ATOMIC_MAX,
                _ => return Err(format!("unsupported checked {} {op}", output.ty)),
            };
            let value = args.last().unwrap().number()?;
            let value = if op == "atomic_sub" {
                let value = value.scalar()?;
                self.unary(Code::NEG, value, value.shape.ty)
            } else {
                value
            };
            self.atomic(code, output, &indices, value)?;
            return Ok(Value::Void);
        }
        if op == "where" {
            if let [Value::Number(flag), Value::Array(a), Value::Array(b)] = args.as_slice() {
                if flag.shape != Shape::scalar("bool")
                    || (a.ty, a.rank, a.width) != (b.ty, b.rank, b.width)
                {
                    return Err("wp.where needs a boolean and matching array types".into());
                }
                let captured = self.scalar("bool");
                self.copy(captured, *flag)?;
                return Ok(Value::Selected(captured, *a, *b));
            }
        }
        let mut values = vec![];
        for v in args {
            values.push(v.number()?);
        }
        let result = self.builtin(op, &values)?;
        Ok(Value::Number(result))
    }
    fn builtin(&mut self, op: &str, args: &[Number]) -> Result<Number> {
        match (op, args) {
            ("transform_point", [transform, point])
                if transform.shape == Shape::vector("f32", 7)
                    && point.shape == Shape::vector("f32", 3) =>
            {
                let q = self.alloc(Shape::vector("f32", 3));
                for i in 0..3 {
                    self.copy(q.component(i), transform.component(i + 3))?;
                }
                let first = self.vector_op("cross", q, *point)?;
                let w = transform.component(6);
                let inner = self.alloc(point.shape);
                for i in 0..3 {
                    let scaled = self.calc(Code::MUL, point.component(i), w)?;
                    let value = self.calc(Code::ADD, first.component(i), scaled)?;
                    self.copy(inner.component(i), value)?;
                }
                let second = self.vector_op("cross", q, inner)?;
                let two = self.literal("f32", 2.0);
                let output = self.alloc(point.shape);
                for i in 0..3 {
                    let doubled = self.calc(Code::MUL, two, second.component(i))?;
                    let rotated = self.calc(Code::ADD, point.component(i), doubled)?;
                    let translated = self.calc(Code::ADD, transform.component(i), rotated)?;
                    self.copy(output.component(i), translated)?;
                }
                Ok(output)
            }
            ("tile", [x]) if x.shape.len() == 1 => {
                self.tile_inputs.insert(x.base);
                Ok(*x)
            }
            ("tile_sum", [x]) if self.tile_inputs.remove(&x.base) => {
                self.tile_sums.insert(x.base);
                Ok(*x)
            }
            ("length", [x]) => {
                let square = self.vector_op("dot", *x, *x)?;
                Ok(self.unary(Code::SQRT, square, x.shape.ty))
            }
            ("normalize", [x])
                if x.shape.cols == 1 && x.shape.rows > 1 && matches!(x.shape.ty, "f32" | "f64") =>
            {
                let square = self.vector_op("dot", *x, *x)?;
                let length = self.unary(Code::SQRT, square, x.shape.ty);
                let output = self.zero(x.shape);
                let zero = self.literal(x.shape.ty, 0.0);
                let valid = self.calc(Code::GT, length, zero)?;
                let skip = self.jump(Code::BRANCH_ZERO, valid.base);
                for i in 0..x.shape.len() {
                    let component = self.calc(Code::DIV, x.component(i), length)?;
                    self.copy(output.component(i), component)?;
                }
                self.patch(skip);
                Ok(output)
            }
            ("length_sq", [x]) => self.vector_op("dot", *x, *x),
            ("dot" | "outer" | "cross", [x, y]) => self.vector_op(op, *x, *y),
            ("cw_mul" | "cw_div", [x, y])
                if x.shape == y.shape && matches!(x.shape.ty, "f64" | "f32") =>
            {
                let dst = self.alloc(x.shape);
                let code = if op == "cw_mul" { Code::MUL } else { Code::DIV };
                for i in 0..x.shape.len() {
                    let v = self.calc(code, x.component(i), y.component(i))?;
                    self.copy(dst.component(i), v)?;
                }
                Ok(dst)
            }
            ("lerp", [a, b, t])
                if a.shape == b.shape
                    && matches!(a.shape.ty, "f32" | "f64")
                    && t.shape == Shape::scalar(a.shape.ty) =>
            {
                let one = self.literal(a.shape.ty, 1.0);
                let complement = self.calc(Code::SUB, one, *t)?;
                let left = self.binary(ast::Operator::Mult, *a, complement)?;
                let right = self.binary(ast::Operator::Mult, *b, *t)?;
                self.binary(ast::Operator::Add, left, right)
            }
            ("where", [cond, yes, no]) if cond.shape == Shape::scalar("bool") => {
                let result = self.alloc(yes.shape);
                let skip = self.jump(Code::BRANCH_ZERO, cond.base);
                self.copy(result, *yes)?;
                let exit = self.jump(Code::JUMP, 0);
                self.patch(skip);
                self.copy(result, *no)?;
                self.patch(exit);
                Ok(result)
            }
            ("clamp", [x, lo, hi]) if x.shape.ty != "bool" => {
                let v = self.calc(Code::MAX, *x, *lo)?;
                self.calc(Code::MIN, v, *hi)
            }
            ("max", [x, y]) => self.calc(Code::MAX, *x, *y),
            ("min", [x, y]) => self.calc(Code::MIN, *x, *y),
            ("pow", [x, y]) if x.shape.ty == "f32" => self.calc(Code::POW32, *x, *y),
            ("pow", [x, y]) if x.shape.ty == "f64" => self.calc(Code::POW, *x, *y),
            ("cos", [x]) if matches!(x.shape.ty, "f32" | "f64") => {
                Ok(self.unary(Code::COS, x.scalar()?, x.shape.ty))
            }
            ("sin", [x]) if matches!(x.shape.ty, "f32" | "f64") => {
                Ok(self.unary(Code::SIN, *x, x.shape.ty))
            }
            ("exp", [x]) if matches!(x.shape.ty, "f32" | "f64") => {
                Ok(self.unary(Code::EXP, *x, x.shape.ty))
            }
            ("isfinite" | "isnan" | "isinf", [x]) if matches!(x.shape.ty, "f32" | "f64") => {
                let classify = |this: &mut Self, lane| -> Result<Number> {
                    Ok(match op {
                        "isfinite" => this.unary(Code::FINITE, lane, "bool"),
                        "isnan" => this.unary(Code::IS_NAN, lane, "bool"),
                        _ => {
                            let finite = this.unary(Code::FINITE, lane, "bool");
                            let nan = this.unary(Code::IS_NAN, lane, "bool");
                            let other = this.calc(Code::I_OR, finite, nan)?;
                            this.unary(Code::NOT, other, "bool")
                        }
                    })
                };
                let combine = if op == "isfinite" {
                    Code::I_AND
                } else {
                    Code::I_OR
                };
                let mut result = classify(self, x.component(0))?;
                for i in 1..x.shape.len() {
                    let flag = classify(self, x.component(i))?;
                    result = self.calc(combine, result, flag)?;
                }
                Ok(result)
            }
            ("abs", [x]) if x.shape == Shape::scalar("i32") => {
                // Warp keeps INT_MIN. Bypass ABS for that one input so
                // even the intermediate value stays representable.
                let min = self.int(i32::MIN);
                let regular = self.calc(Code::NE, *x, min)?;
                let out = self.scalar("i32");
                self.copy(out, min)?;
                let end = self.jump(Code::BRANCH_ZERO, regular.base);
                self.emit(Code::ABS, out.base, x.base, 0);
                self.patch(end);
                Ok(out)
            }
            ("sign", [x]) if x.shape.len() == 1 && matches!(x.shape.ty, "i32" | "f32" | "f64") => {
                let zero = self.literal(x.shape.ty, 0.);
                let neg = self.calc(Code::LT, *x, zero)?;
                let one = self.literal(x.shape.ty, 1.);
                let minus = self.literal(x.shape.ty, -1.);
                self.builtin("where", &[neg, minus, one])
            }
            (_, [x]) if matches!(x.shape.ty, "f64" | "f32") => {
                let code = match op {
                    "abs" => Code::ABS,
                    "sqrt" => Code::SQRT,
                    "atan" => Code::ATAN,
                    "tan" => Code::TAN,
                    "tanh" => Code::TANH,
                    "cbrt" => Code::CBRT,
                    "floor" => Code::FLOOR,
                    "log" => Code::LOG,
                    "log2" => Code::LOG2,
                    "acos" => Code::ACOS,
                    _ => return Err(format!("unsupported checked operation wp.{op}")),
                };
                Ok(self.unary(code, x.scalar()?, x.shape.ty))
            }
            _ => Err(format!("unsupported checked operation wp.{op}")),
        }
    }
    fn lower_bound(&mut self, array: Array, target: Number) -> Result<Number> {
        let low = self.int(0);
        let high = self.size(array, 0)?;
        let two = self.int(2);
        let one = self.int(1);
        let head = self.instructions.len() as u32;
        let active = self.compare(ast::CmpOp::Lt, low, high)?;
        let exit = self.jump(Code::BRANCH_ZERO, active.base);
        let distance = self.calc(Code::I_SUB, high, low)?;
        let half = self.calc(Code::I_DIV, distance, two)?;
        let middle = self.calc(Code::I_ADD, low, half)?;
        let value = self.load_index(array, middle)?;
        let left = self.compare(ast::CmpOp::Lt, value, target)?;
        let upper = self.jump(Code::BRANCH_ZERO, left.base);
        let next = self.calc(Code::I_ADD, middle, one)?;
        self.copy(low, next)?;
        let lower = self.jump(Code::JUMP, 0);
        self.patch(upper);
        self.copy(high, middle)?;
        self.patch(lower);
        self.emit(Code::JUMP, head, 0, 0);
        self.patch(exit);
        Ok(low)
    }
}
