// SPDX-License-Identifier: AGPL-3.0-only
//! Resolve module-local declarations statically. A helper body is lowered
//! into the same typed expression language as its caller. No Python eval.
use super::*;
pub(super) type Aliases = HashMap<String, (Ty, usize)>;
pub(super) type Scope<'a> = std::rc::Rc<(Symbols<'a>, HashMap<String, i32>)>;
#[derive(Clone, Default)]
pub(super) struct Symbols<'a> {
    pub origin: Option<std::path::PathBuf>,
    pub registrations: HashMap<String, registrations::Registration<'a>>,
    pub types: Aliases,
    pub constructors: HashMap<String, (usize, Ty)>,
    pub local_shapes: HashMap<String, (u32, u32, Ty)>,
    pub kernels: HashMap<&'a str, &'a ast::StmtFunctionDef>,
    pub wrapped: HashMap<String, (usize, &'a ast::StmtFunctionDef)>,
    pub imported: HashMap<String, (usize, String)>,
    pub dependencies: Vec<Scope<'a>>,
    pub helpers: HashMap<&'a str, Vec<&'a ast::StmtFunctionDef>>,
    pub structs: HashMap<&'a str, &'a ast::StmtClassDef>,
    pub constants: HashMap<String, FloatConstant>,
}

#[derive(Clone, Copy)]
pub(super) enum FloatConstant {
    // Warp expressions default to fp32. A direct explicit cast of a
    // Python literal can instead take the original binary64 value.
    Literal(f64),
    Typed(f64, Ty),
}
impl FloatConstant {
    pub(super) fn render(self) -> (String, Ty) {
        let (value, ty) = self.operand();
        let text = if value == f64::INFINITY {
            format!("{ty}::INFINITY")
        } else {
            format!("({value:?}{ty})")
        };
        (text, ty)
    }

    pub(super) fn operand(self) -> (f64, Ty) {
        match self {
            Self::Literal(x) => (x, "f32"),
            Self::Typed(x, t) => (x, t),
        }
    }
}
impl Symbols<'_> {
    pub(super) fn double_literal(
        &self,
        expr: &Expr,
        shadows: impl FnOnce(&str) -> bool,
    ) -> Option<f64> {
        if let Some(x) = decimal(expr) {
            return Some(x);
        }
        let key = qualified(expr)?;
        if shadows(key.split('.').next()?) {
            return None;
        }
        match self.constants.get(&key)? {
            FloatConstant::Literal(x) => Some(*x),
            FloatConstant::Typed(..) => None,
        }
    }
}

// Resolve names before binding typed operands. Report only formal names
// and counts, never the supplied expressions, source lines or values.
pub(super) fn helper_positions(
    f: &ast::StmtFunctionDef,
    call: &ast::ExprCall,
) -> Result<Vec<Option<usize>>> {
    if !f.args.posonlyargs.is_empty()
        || !f.args.kwonlyargs.is_empty()
        || f.args.kwarg.is_some()
        || f.args.vararg.is_some()
    {
        return Err("expected fixed positional or named helper arguments".into());
    }
    let formals = &f.args.args;
    if call.args.len() > formals.len() {
        return Err(format!(
            "expected at most {} positional arguments, received {}",
            formals.len(),
            call.args.len()
        ));
    }
    let mut positions = vec![None; formals.len()];
    for (i, slot) in positions.iter_mut().take(call.args.len()).enumerate() {
        *slot = Some(i);
    }
    for (i, key) in call.keywords.iter().enumerate() {
        let name = key.arg.as_ref().ok_or("keyword expansion is unsupported")?;
        let Some(index) = formals.iter().position(|f| &f.def.arg == name) else {
            return Err("unexpected helper keyword".into());
        };
        if positions[index].replace(call.args.len() + i).is_some() {
            return Err(format!("duplicate argument {}", formals[index].def.arg));
        }
    }
    for (arg, position) in formals.iter().zip(&positions) {
        if position.is_none() && arg.default.is_none() {
            return Err(format!(
                "missing required argument {} (received {} arguments)",
                arg.def.arg,
                call.args.len() + call.keywords.len()
            ));
        }
    }
    Ok(positions)
}
pub(super) fn mismatch(
    name: &str,
    functions: &[&ast::StmtFunctionDef],
    call: &ast::ExprCall,
) -> String {
    let mut reason = format!("no matching typed overload of {name}");
    if let [f] = functions {
        if let Err(detail) = helper_positions(f, call) {
            reason.push_str(": ");
            reason.push_str(&detail);
        }
    }
    reason
}

fn value(e: &Expr) -> &Expr {
    if let Expr::Call(c) = e {
        if warp(&c.func) == Some("constant") && c.args.len() == 1 && c.keywords.is_empty() {
            return &c.args[0];
        }
    }
    e
}
pub(super) fn integer(e: &Expr) -> Option<i32> {
    match e {
        Expr::Constant(a) => {
            if let Constant::Int(i) = &a.value {
                i.to_string().parse().ok()
            } else {
                None
            }
        }
        Expr::UnaryOp(a) if a.op == ast::UnaryOp::USub => {
            // Python parses a leading minus separately. Apply it before
            // the range check, since abs(i32::MIN) is outside i32.
            if let Expr::Constant(literal) = a.operand.as_ref() {
                if let Constant::Int(i) = &literal.value {
                    return format!("-{i}").parse().ok();
                }
            }
            integer(&a.operand)?.checked_neg()
        }
        _ => None,
    }
}
// Fold only exact, already declared module integers. Do not evaluate
// calls, apply device division rules to Python or wrap a wide host value.
fn module_integer(e: &Expr, integers: &HashMap<String, i32>) -> Option<i32> {
    match e {
        Expr::Name(n) => integers.get(n.id.as_str()).copied(),
        Expr::BinOp(b) => {
            let x = module_integer(&b.left, integers)?;
            let y = module_integer(&b.right, integers)?;
            match b.op {
                ast::Operator::Add => x.checked_add(y),
                ast::Operator::Sub => x.checked_sub(y),
                ast::Operator::Mult => x.checked_mul(y),
                ast::Operator::FloorDiv => {
                    let quotient = x.checked_div(y)?;
                    if x % y != 0 && (x < 0) != (y < 0) {
                        quotient.checked_sub(1)
                    } else {
                        Some(quotient)
                    }
                }
                ast::Operator::BitOr => Some(x | y),
                ast::Operator::BitAnd => Some(x & y),
                _ => None,
            }
        }
        _ => integer(e),
    }
}
// Only compare declared floating types. In particular, never infer a
// precision from an arbitrary truthy host object or an unresolved alias.
pub(super) fn precision_test(e: &Expr, alias: Option<Ty>, types: &Aliases) -> Option<bool> {
    let Expr::Compare(c) = e else { return None };
    let ([op], [right]) = (c.ops.as_slice(), c.comparators.as_slice()) else {
        return None;
    };
    // Python's builtin float is not identical to wp.float32, even though
    // the two map to the same device annotation.
    let precision = |expr: &Expr| {
        if ident(expr) == Some("WP_FLOAT") || matches!(warp(expr), Some("float32" | "float64")) {
            dtype(expr, alias, types).ok()
        } else {
            None
        }
    };
    let left = precision(&c.left)?;
    let right = precision(right)?;
    if !matches!(left, "f32" | "f64") || !matches!(right, "f32" | "f64") {
        return None;
    }
    match op {
        ast::CmpOp::Eq | ast::CmpOp::Is => Some(left == right),
        ast::CmpOp::NotEq | ast::CmpOp::IsNot => Some(left != right),
        _ => None,
    }
}

// Evaluate a restricted Python host expression before Warp rounds a
// global to its kernel precision. Never run user code or treat a typed
// Warp/NumPy constant as an unrounded Python float.
struct HostConstants<'a> {
    integers: &'a HashMap<String, i32>,
    floats: &'a HashMap<String, FloatConstant>,
    math: &'a HashSet<String>,
    numpy: &'a HashSet<String>,
}

// A static expression sees only module constants, never a local whose
// spelling happens to match a constant or a host module import.
pub(super) fn static_float(
    e: &Expr,
    integers: &HashMap<String, i32>,
    floats: &HashMap<String, FloatConstant>,
    shadowed: impl Fn(&str) -> bool,
) -> Option<f64> {
    fn valid(e: &Expr, shadowed: &impl Fn(&str) -> bool) -> bool {
        match e {
            Expr::Name(name) => !shadowed(name.id.as_str()),
            Expr::Constant(_) => true,
            Expr::UnaryOp(u) => valid(&u.operand, shadowed),
            Expr::BinOp(b) => valid(&b.left, shadowed) && valid(&b.right, shadowed),
            _ => false,
        }
    }
    if !valid(e, &shadowed) {
        return None;
    }
    let empty = HashSet::new();
    HostConstants { integers, floats, math: &empty, numpy: &empty }.float(e)
}

impl HostConstants<'_> {
    fn number(&self, e: &Expr) -> Option<f64> {
        if let Some(n) = module_integer(e, self.integers) {
            return Some(f64::from(n));
        }
        self.float(e)
    }

    fn float(&self, e: &Expr) -> Option<f64> {
        use ast::Operator;
        if let Some(x) = decimal(e) {
            return x.is_finite().then_some(x);
        }
        let result = match e {
            Expr::Attribute(attr) if attr.attr.as_str() == "pi" => {
                let name = ident(&attr.value)?;
                if !self.math.contains(name) && !self.numpy.contains(name) {
                    return None;
                }
                std::f64::consts::PI
            }
            Expr::Name(n) => match self.floats.get(n.id.as_str())? {
                FloatConstant::Literal(x) => *x,
                _ => return None,
            },
            Expr::UnaryOp(u) if u.op == ast::UnaryOp::USub => -self.float(&u.operand)?,
            Expr::BinOp(b) => {
                // Integer-only expressions must stay integers, even if
                // they overflow the importer's supported range.
                if b.op != Operator::Div
                    && module_integer(&b.left, self.integers).is_some()
                    && module_integer(&b.right, self.integers).is_some()
                {
                    return None;
                }
                let a = self.number(&b.left)?;
                let bval = self.number(&b.right)?;
                match b.op {
                    Operator::Add => a + bval,
                    Operator::Sub => a - bval,
                    Operator::Mult => a * bval,
                    Operator::Div if bval != 0. => a / bval,
                    Operator::Pow if bval == 2. => a.powf(bval),
                    Operator::Pow if a == 2. && (-1022.0..=1023.0).contains(&bval)
                        && bval.fract() == 0. => a.powi(bval as i32),
                    _ => return None,
                }
            }
            Expr::Call(c) if c.keywords.is_empty() => {
                let [arg] = c.args.as_slice() else {
                    return None;
                };
                let Expr::Attribute(attr) = c.func.as_ref() else {
                    return None;
                };
                if !self.math.contains(ident(&attr.value)?) {
                    return None;
                }
                let x = self.number(arg)?;
                match attr.attr.as_str() {
                    "sqrt" => x.sqrt(),
                    "log" => x.ln(),
                    _ => return None,
                }
            }
            _ => return None,
        };
        result.is_finite().then_some(result)
    }
}

// Evaluate Python true division only inside a statically declared
// module-level precision cast. Never apply these rules to kernel integer
// division, eager calls, or arithmetic with runtime parameters.
fn literal_ratio(expr: &Expr) -> Option<f64> {
    let Expr::BinOp(b) = expr else {
        return None;
    };
    if b.op != ast::Operator::Div {
        return None;
    }
    fn operand(expr: &Expr) -> Option<f64> {
        match decimal(expr) {
            Some(x) if x.is_finite() => Some(x),
            None => integer(expr).map(f64::from),
            _ => None,
        }
    }
    let numerator = operand(&b.left)?;
    let denominator = operand(&b.right)?;
    if denominator == 0.0 {
        return None;
    }
    let result = numerator / denominator;
    result.is_finite().then_some(result)
}
pub(super) fn decimal(e: &Expr) -> Option<f64> {
    match e {
        Expr::Constant(a) => {
            if let Constant::Float(s) = a.value {
                Some(s)
            } else {
                None
            }
        }
        Expr::UnaryOp(a) if a.op == ast::UnaryOp::USub => Some(-decimal(&a.operand)?),
        // A binary scaling threshold is exact when the exponent and
        // both the power and its reciprocal are representable.
        Expr::BinOp(b) if b.op == ast::Operator::Pow && decimal(&b.left) == Some(2.0) => {
            let p = integer(&b.right)?;
            if (-1022..=1022).contains(&p) {
                Some(2f64.powi(p))
            } else {
                None
            }
        }
        _ => None,
    }
}
// Resolve only a direct, imported NumPy dtype. No arbitrary Python calls.
fn finfo(e: &Expr, aliases: &HashSet<String>) -> Option<f64> {
    let Expr::Attribute(attr) = e else {
        return None;
    };
    let Expr::Call(call) = &*attr.value else {
        return None;
    };
    let Expr::Attribute(func) = &*call.func else {
        return None;
    };
    let module = ident(&func.value)?;
    if !aliases.contains(module) || func.attr.as_str() != "finfo" || !call.keywords.is_empty() {
        return None;
    }
    let [Expr::Attribute(ty)] = call.args.as_slice() else {
        return None;
    };
    if ident(&ty.value) != Some(module) {
        return None;
    }
    match (ty.attr.as_str(), attr.attr.as_str()) {
        ("float64", "tiny" | "smallest_normal") => Some(f64::MIN_POSITIVE),
        ("float32", "tiny" | "smallest_normal") => Some(f32::MIN_POSITIVE as f64),
        ("float64", "eps") => Some(f64::EPSILON),
        ("float32", "eps") => Some(f32::EPSILON as f64),
        ("float64", "max") => Some(f64::MAX),
        ("float32", "max") => Some(f32::MAX as f64),
        _ => None,
    }
}
// Static NumPy scalar arithmetic rounds at every operation. Both operands
// must be explicitly typed. Reject arbitrary functions and mixed arithmetic.
fn numpy_single(expr: &Expr, numpy: &HashSet<String>) -> Option<f32> {
    let x = match expr {
        Expr::Call(c) if c.keywords.is_empty() => {
            let Expr::Attribute(f) = &*c.func else {
                return None;
            };
            let [arg] = c.args.as_slice() else {
                return None;
            };
            if f.attr.as_str() != "float32" || !numpy.contains(ident(&f.value)?) {
                return None;
            }
            decimal(arg).or_else(|| integer(arg).map(f64::from))? as f32
        }
        Expr::BinOp(b) => {
            let a = numpy_single(&b.left, numpy)?;
            let bval = numpy_single(&b.right, numpy)?;
            match b.op {
                ast::Operator::Add => a + bval,
                ast::Operator::Sub => a - bval,
                ast::Operator::Mult => a * bval,
                _ => return None,
            }
        }
        _ => return None,
    };
    x.is_finite().then_some(x)
}
fn widened_single(expr: &Expr, numpy: &HashSet<String>, builtin: bool) -> Option<f64> {
    let Expr::Call(c) = expr else { return None };
    let [arg] = c.args.as_slice() else {
        return None;
    };
    if !builtin || ident(&c.func) != Some("float") || !c.keywords.is_empty() {
        return None;
    }
    numpy_single(arg, numpy).map(f64::from)
}

// A Python float constructed at module scope is binary64. Keep this
// separate from a float annotation inside a Warp function (binary32).
fn scaled_epsilon(e: &Expr, numpy: &HashSet<String>) -> Option<f64> {
    let Expr::BinOp(product) = e else { return None };
    if product.op != ast::Operator::Mult {
        return None;
    }
    let multiplier = integer(&product.left)?;
    if finfo(&product.right, numpy)? != f64::EPSILON {
        return None;
    }
    Some(f64::from(multiplier) * f64::EPSILON)
}
pub(super) fn vector_type<'a>(
    expr: &'a Expr,
    integers: &HashMap<String, i32>,
    alias: Option<Ty>,
    scope: &Aliases,
) -> Option<(usize, Ty, Option<&'a str>)> {
    let Expr::Call(c) = expr else { return None };
    if !matches!(
        qualified(&c.func).as_deref(),
        Some("wp.types.vector" | "warp.types.vector")
    ) || !c.args.is_empty()
        || c.keywords.len() != 2
    {
        return None;
    }
    let mut n = None;
    let mut dimension = None;
    let mut ty = None;
    for kw in &c.keywords {
        let value = &kw.value;
        match kw.arg.as_deref()? {
            "length" => {
                dimension = ident(value);
                n = module_integer(value, integers);
            }
            "dtype" => ty = dtype(value, alias, scope).ok(),
            _ => return None,
        }
    }
    let count = usize::try_from(n?).ok()?;
    let t = ty?;
    if !(1..=255).contains(&count) || !matches!(t, "f32" | "f64" | "i32") {
        return None;
    }
    Some((count, t, dimension))
}
// These are register ranges, not array ABI widths. The checked
// instruction format reserves eight bits for the local component count.
fn local_matrix(
    expr: &Expr,
    integers: &HashMap<String, i32>,
    alias: Option<Ty>,
    scope: &Aliases,
) -> Option<(u32, u32, Ty)> {
    let Expr::Call(c) = expr else { return None };
    if !matches!(
        qualified(&c.func).as_deref(),
        Some("wp.types.matrix" | "warp.types.matrix")
    ) || !c.args.is_empty()
        || c.keywords.len() != 2
    {
        return None;
    }
    let mut axes = None;
    let mut dtype_name = None;
    for kw in &c.keywords {
        match kw.arg.as_deref()? {
            "shape" => {
                let Expr::Tuple(shape) = &kw.value else {
                    return None;
                };
                let [rows, cols] = shape.elts.as_slice() else {
                    return None;
                };
                axes = Some((
                    u32::try_from(module_integer(rows, integers)?).ok()?,
                    u32::try_from(module_integer(cols, integers)?).ok()?,
                ));
            }
            "dtype" => dtype_name = dtype(&kw.value, alias, scope).ok(),
            _ => return None,
        }
    }
    let (rows, cols) = axes?;
    let ty = dtype_name?;
    if rows < 2 || cols < 2 || rows.checked_mul(cols)? > 255 || !matches!(ty, "i32" | "f32" | "f64")
    {
        return None;
    }
    Some((rows, cols, ty))
}

impl<'a> Symbols<'a> {
    pub fn collect(
        body: &'a [Stmt],
        alias: Option<Ty>,
        integers: &mut HashMap<String, i32>,
        bindings: &HashMap<String, super::ScalarBinding>,
    ) -> Self {
        let mut table = Self::default();
        let mut numpy = HashSet::new();
        let mut math = HashSet::new();
        for prefix in ["wp", "warp"] {
            for (name, x) in [
                ("pi", std::f64::consts::PI),
                ("half_pi", std::f64::consts::FRAC_PI_2),
                ("tau", std::f64::consts::TAU),
            ] {
                for key in [name.to_string(), name.to_uppercase()] {
                    table
                        .constants
                        .insert(format!("{prefix}.{key}"), FloatConstant::Literal(x));
                }
            }
        }
        let effects = flow::Effects::of(body);

        let mut builtin_int = !effects.modifies("int");
        let mut builtin_round = !effects.modifies("round");
        let mut builtin_float = !effects.modifies("float");
        // A vector declaration can bind a private integer as a structural
        // constant. Keep ordinary lowercase host variables out of kernels.
        let mut dimensions = integers.clone();
        for stmt in body {
            let mut shadow = None;
            match stmt {
                Stmt::FunctionDef(f) => shadow = Some(f.name.as_str()),
                Stmt::ClassDef(c) => shadow = Some(c.name.as_str()),
                _ => {}
            }
            if let Some(name) = shadow {
                math.remove(name);
                numpy.remove(name);
                if name == "int" {
                    builtin_int = false;
                }
                if name == "round" {
                    builtin_round = false;
                }
            }
            match stmt {
                Stmt::FunctionDef(f) if f.name.as_str() == "float" => builtin_float = false,
                Stmt::ClassDef(c) if c.name.as_str() == "float" => builtin_float = false,
                Stmt::ImportFrom(i) => {
                    for symbol in &i.names {
                        let bound = symbol.asname.as_ref().unwrap_or(&symbol.name).as_str();
                        numpy.remove(bound);
                        math.remove(bound);
                        if bound == "*" {
                            math.clear();
                            numpy.clear();
                        }
                        if matches!(bound, "int" | "*") {
                            builtin_int = false;
                        }
                        if matches!(bound, "round" | "*") {
                            builtin_round = false;
                        }
                        if matches!(bound, "float" | "*") {
                            builtin_float = false;
                        }
                    }
                }
                Stmt::Import(i) => {
                    for item in &i.names {
                        let alias = item.asname.as_ref().unwrap_or(&item.name).to_string();
                        if alias == "int" {
                            builtin_int = false;
                        }
                        if alias == "float" {
                            builtin_float = false;
                        }
                        numpy.remove(&alias);
                        math.remove(&alias);
                        if alias == "round" {
                            builtin_round = false;
                        }
                        if item.name.as_str() == "math" && !effects.modifies(&alias) {
                            math.insert(alias.clone());
                        }
                        if item.name.as_str() == "numpy" && !effects.modifies(&alias) {
                            numpy.insert(alias);
                        }
                    }
                }
                Stmt::FunctionDef(f)
                    if f.decorator_list.len() == 1
                        && (warp(&f.decorator_list[0]) == Some("func")
                            || intrinsics::declaration(f).is_some()) =>
                {
                    table.helpers.entry(f.name.as_str()).or_default().push(f);
                }
                Stmt::FunctionDef(f) if f.decorator_list.iter().any(decorator) => {
                    table.kernels.insert(f.name.as_str(), f);
                }
                Stmt::FunctionDef(f) if f.decorator_list.is_empty() => {
                    if let Some(spec) = registrations::inspect(f, &table.registrations) {
                        table.registrations.insert(f.name.to_string(), spec);
                    }
                }
                Stmt::ClassDef(c)
                    if c.decorator_list.len() == 1
                        && warp(&c.decorator_list[0]) == Some("struct") =>
                {
                    table.structs.insert(c.name.as_str(), c);
                }
                Stmt::Assign(a) if a.targets.len() == 1 => {
                    let Some(id) = ident(&a.targets[0]) else {
                        continue;
                    };
                    numpy.remove(id);
                    table.types.remove(id);
                    table.constants.remove(id);
                    integers.remove(id);
                    dimensions.remove(id);
                    let expr = value(&a.value);
                    table.constructors.remove(id);
                    table.local_shapes.remove(id);
                    if effects.stable(id) {
                        if let Some(shape) = local_matrix(expr, &dimensions, alias, &table.types) {
                            table.local_shapes.insert(id.into(), shape);
                            continue;
                        }
                    }
                    if let Some((width, ty, dimension)) =
                        vector_type(expr, &dimensions, alias, &table.types)
                    {
                        if let Some(name) = dimension {
                            integers.insert(name.to_string(), width as i32);
                        }
                        if width <= values::LOCAL_LIMIT {
                            table.constructors.insert(id.to_owned(), (width, ty));
                        } else if effects.stable(id) {
                            table
                                .local_shapes
                                .insert(id.to_owned(), (width as u32, 1, ty));
                        }
                        continue;
                    }
                    if let Ok(annotation) = parameter(expr, alias, &table.types) {
                        table.types.insert(id.into(), annotation);
                        continue;
                    }
                    // A __main__ assignment is a real mutation. Only an explicit
                    // specialization may resolve it. Insert before folding later
                    // declarations, so their dependencies see the selected value.
                    if let Some(binding) = bindings.get(id) {
                        match *binding {
                            super::ScalarBinding::Int(k) => {
                                dimensions.insert(id.into(), k);
                                integers.insert(id.into(), k);
                            }
                            super::ScalarBinding::Float(x) => {
                                table.constants.insert(id.into(), FloatConstant::Literal(x));
                            }
                        }
                        continue;
                    }
                    if !effects.stable(id) {
                        continue;
                    }
                    let explicit_constant = !std::ptr::eq(expr, a.value.as_ref());
                    let expr = match expr {
                        Expr::IfExp(choice) => match precision_test(&choice.test, alias, &table.types) {
                            Some(true) => choice.body.as_ref(),
                            Some(false) => choice.orelse.as_ref(),
                            None => expr,
                        },
                        _ => expr,
                    };
                    let int = module_integer(expr, integers).or_else(|| {
                        let Expr::Call(c) = expr else { return None };
                        let [test] = c.args.as_slice() else { return None };
                        if ident(&c.func) != Some("int") || !c.keywords.is_empty()
                            || !builtin_int {
                            return None;
                        }
                        precision_test(test, alias, &table.types).map(i32::from)
                    });
                    if let Some(k) = int {
                        dimensions.insert(id.to_string(), k);
                    }
                    // Avoid freezing ordinary host variables that may change at runtime.
                    if id.chars().any(char::is_lowercase) && !explicit_constant {
                        continue;
                    }
                    if let Some(k) = int {
                        integers.insert(id.into(), k);
                        continue;
                    }
                    let host = HostConstants {
                        integers,
                        floats: &table.constants,
                        math: &math,
                        numpy: &numpy,
                    };
                    if let Expr::Call(c) = expr {
                        if builtin_round && ident(&c.func) == Some("round") && c.keywords.is_empty()
                        {
                            if let [arg] = c.args.as_slice() {
                                if let Some(x) = host.number(arg) {
                                    let n = x.round_ties_even();
                                    if n >= i32::MIN as f64 && n <= i32::MAX as f64 {
                                        integers.insert(id.into(), n as i32);
                                    }
                                }
                            }
                            continue;
                        }
                    }
                    if let Some(x) = host.float(expr) {
                        if x.is_finite() && (x as f32).is_finite() {
                            table.constants.insert(id.into(), FloatConstant::Literal(x));
                        }
                        continue;
                    }
                    if let Expr::Call(c) = expr {
                        if c.args.len() != 1 || !c.keywords.is_empty() {
                            continue;
                        }
                        if ident(&c.func) == Some("float") {
                            if builtin_float {
                                if matches!(&c.args[0], Expr::Constant(k) if matches!(&k.value, Constant::Str(v) if v == "inf")) {
                                    table.constants.insert(id.into(), FloatConstant::Literal(f64::INFINITY));
                                    continue;
                                }
                                if let Some(x) = scaled_epsilon(&c.args[0], &numpy)
                                    .or(finfo(&c.args[0], &numpy))
                                    .or(decimal(&c.args[0]))
                                    .or_else(|| module_integer(&c.args[0], integers).map(f64::from))
                                {
                                    if x.is_finite() {
                                        table
                                            .constants
                                            .insert(id.into(), FloatConstant::Typed(x, "f64"));
                                    }
                                }
                            }
                            continue;
                        }
                        if let Ok(t) = dtype(&c.func, alias, &table.types) {
                            if let Some(x) = decimal(&c.args[0])
                                .or(literal_ratio(&c.args[0]))
                                .or(finfo(&c.args[0], &numpy))
                                .or_else(|| widened_single(&c.args[0], &numpy, builtin_float))
                            {
                                if x.is_finite()
                                    && (t == "f64" || t == "f32" && (x as f32).is_finite())
                                {
                                    table
                                        .constants
                                        .insert(id.into(), FloatConstant::Typed(x, t));
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        table
    }
}

pub(super) fn without_doc(stmts: &[Stmt]) -> &[Stmt] {
    if matches!(stmts.first(),Some(Stmt::Expr(doc)) if matches!(doc.value.as_ref(),Expr::Constant(c) if matches!(c.value,Constant::Str(_))))
    {
        &stmts[1..]
    } else {
        stmts
    }
}

enum Operand<'a> {
    Scalar(String, Ty, Option<usize>),
    Vector(Vec<String>, Ty),
    Array(String, Ty, usize, usize),
    Structure(String, &'a ast::StmtClassDef),
}

pub(super) fn literal_default(value: &Expr) -> bool {
    match value {
        Expr::Constant(c) => matches!(
            c.value,
            Constant::Bool(_) | Constant::Float(_) | Constant::Int(_)
        ),
        Expr::UnaryOp(u) if u.op == ast::UnaryOp::USub => {
            integer(value).is_some() || decimal(value).is_some()
        }
        Expr::Call(c)
            if matches!(
                warp(&c.func),
                Some("float64" | "float32" | "int32" | "int64")
            ) && c.keywords.is_empty() =>
        {
            matches!(c.args.as_slice(),[x] if integer(x).is_some()||decimal(x).is_some())
        }
        _ => false,
    }
}

impl Operand<'_> {
    fn matches(&self, annotation: &Expr, alias: Option<Ty>, scope: &Symbols<'_>) -> bool {
        match self {
            Self::Scalar(_, t, _) => dtype(annotation, alias, &scope.types).ok() == Some(*t),
            Self::Vector(lanes, t) => match dtype(annotation, alias, &scope.types) {
                Ok(name) => vector(name) == Some((lanes.len(), *t)),
                _ => false,
            },
            Self::Array(_, t, n, width) => match parameter(annotation, alias, &scope.types) {
                Ok((ty, ndim)) => {
                    ndim == *n
                        && (if *width > 1 {
                            vector(ty) == Some((*width, *t))
                        } else {
                            ty == *t || ty == "generic"
                        })
                }
                _ => false,
            },
            Self::Structure(_, class) => {
                if let Some(key) = qualified(annotation) {
                    if let Some((expected, _)) = scope.structure(&key) {
                        return std::ptr::eq(*class, expected);
                    }
                }
                false
            }
        }
    }
}

impl<'a> Compiler<'a> {
    // Access policies belong to the original storage binding. Keep one
    // accumulated set across nested calls, but use fresh lexical scopes.
    fn swap_access(&mut self, other: &mut Self) {
        macro_rules! exchange {($($field:ident),+)=>{$(std::mem::swap(&mut self.$field,&mut other.$field);)+};}
        self.sweeps.exchange(&mut other.sweeps);
        exchange!(
            order,
            arrays,
            ranks,
            vectors,
            grids,
            gathers,
            lookups,
            partitions,
            uniform,
            row_guards,
            guarded_lengths,
            all_reads_guarded,
            sibling_guards,
            ranges,
            index_limits,
            lane_limits,
            positive,
            stride_axes,
            extended,
            required_lengths,
            ordered_targets,
            ordered_checked,
            slots,
            constant_writes,
            unstable,
            nonnegative,
            bypass,
            reductions,
            indexed,
            tables,
            column_tables,
            full_grid,
            linear,
            axes,
            explicit_axes,
            writes,
            neighbours,
            spans,
            single,
            packed,
            segmented,
            lengths,
            optional,
            loop_reads,
            conditional_access,
            branch_only,
            active_shape_bounds,
            access_bounds,
            nonstandard_access,
            direct
        );
    }

    pub fn procedure(&mut self, e: &Expr) -> Result<String> {
        if self.pure {
            return Err("returning helpers cannot have side effects".into());
        }
        if let Expr::Call(call) = e {
            if let Some(key) = qualified(&call.func) {
                if self.module().has_helper(&key) {
                    return Ok(self.invoke(&key, call, None, true, &mut [])?.0);
                }
            }
        }
        self.atomic(e)
    }

    fn operand(&mut self, arg: &Expr) -> Result<Operand<'a>> {
        if let Some(name) = qualified(arg) {
            if let Some(class) = self.structures.get(&name) {
                return Ok(Operand::Structure(name, class));
            }
        }
        if let Some(key) = self.reference(arg) {
            if let Some(ty) = self.arrays.get(&key) {
                let width = self.vectors.get(&key).copied().unwrap_or(1);
                let rank = self.ranks[&key];
                return Ok(Operand::Array(key, ty, rank, width));
            }
        }
        if let Some(n) = self.width(arg) {
            let mut lanes = Vec::new();
            let mut scalar = None;
            for k in 0..n {
                let (code, t) = self.project(arg, k, n)?;
                if let Some(prev) = scalar.replace(t) {
                    if prev != t {
                        return Err("helper vectors require matching component types".into());
                    }
                }
                lanes.push(code);
            }
            return Ok(Operand::Vector(lanes, scalar.ok_or("empty vector")?));
        }
        let (value, ty) = self.expr(arg)?;
        let mut axis = None;
        for (n, id) in self.indices.iter().enumerate() {
            if ident(arg) == Some(id.as_str()) || self.indices.len() == 1 && is_tid(arg) {
                axis = Some(n);
            }
        }
        Ok(Operand::Scalar(value, ty, axis))
    }

    pub fn module(&self) -> &'a Symbols<'a> {
        self.symbols.expect("compiler has module symbols")
    }
    pub(super) fn inline(&mut self, name: &str, call: &ast::ExprCall) -> Result<(String, Ty)> {
        self.inline_part(name, call, None)
    }
    pub(super) fn inline_part(
        &mut self,
        name: &str,
        call: &ast::ExprCall,
        projection: Option<(usize, usize)>,
    ) -> Result<(String, Ty)> {
        self.invoke(name, call, projection, false, &mut [])
    }
    pub(super) fn invoke(
        &mut self,
        name: &str,
        call: &ast::ExprCall,
        projection: Option<(usize, usize)>,
        procedure: bool,
        outputs: &mut [values::Field],
    ) -> Result<(String, Ty)> {
        if self.column_grid.is_some() || self.segments.is_some() {
            return Err("cannot transfer grouped ownership through a helper".into());
        }
        let module = self.module();
        let (scope, integers, original) = if let Some((unit, key)) = module.imported.get(name) {
            let (scope, constants) = module.dependencies[*unit].as_ref();
            (scope, constants.clone(), key.as_str())
        } else {
            (module, self.constants.clone(), name)
        };
        let candidates = scope.helpers.get(original).ok_or("unknown helper")?;
        if self.depth >= 12 {
            return Err("recursive or excessively nested helper call".into());
        }
        let mut inputs = Vec::new();
        let mut actuals = Vec::new();
        for arg in &call.args {
            actuals.push(arg);
            inputs.push(self.operand(arg)?);
        }
        for kw in &call.keywords {
            if kw.arg.is_none() {
                return Err("keyword expansion is unsupported".into());
            }
            actuals.push(&kw.value);
            inputs.push(self.operand(&kw.value)?);
        }
        let mut selected = None;
        'overloads: for f in candidates {
            let Ok(slots) = helper_positions(f, call) else {
                continue;
            };
            // Defaults are appended only for the selected exact overload.
            // All supplied arguments keep their source evaluation order.
            let mut positions = Vec::new();
            let mut defaults = Vec::new();
            for (arg, slot) in f.args.args.iter().zip(slots) {
                let pos = match slot {
                    Some(index) => index,
                    None => {
                        let Some(value) = arg.default.as_deref() else {
                            continue 'overloads;
                        };
                        // Never evaluate a Python default, or resolve a name in the caller.
                        // Only closed scalar literals are safe to bind at compile time.
                        if !literal_default(value) {
                            continue 'overloads;
                        }
                        let mut literals = Compiler {
                            symbols: Some(scope),
                            alias: self.alias,
                            ..Default::default()
                        };
                        let Ok((expression, ty)) = literals.expr(value) else {
                            continue 'overloads;
                        };
                        let index = inputs.len() + defaults.len();
                        defaults.push((value, Operand::Scalar(expression, ty, None)));
                        index
                    }
                };
                positions.push(pos);
                let operand = if pos < inputs.len() {
                    &inputs[pos]
                } else {
                    &defaults[pos - inputs.len()].1
                };
                let Some(a) = &arg.def.annotation else {
                    continue 'overloads;
                };
                if !operand.matches(a, self.alias, scope) {
                    continue 'overloads;
                }
            }
            if positions.len() != inputs.len() + defaults.len() {
                continue;
            }
            if selected.is_some() {
                return Err(format!("ambiguous overload of {name}"));
            }
            selected = Some((*f, positions, defaults));
        }
        let Some((f, positions, defaults)) = selected else {
            return Err(mismatch(name, candidates, call));
        };
        for (actual, value) in defaults {
            actuals.push(actual);
            inputs.push(value);
        }
        if let Some(d) = intrinsics::declaration(f) {
            if projection.is_some() || procedure || !outputs.is_empty() {
                return Err("native intrinsics require scalar results".into());
            }
            let mut scalars = Vec::new();
            for &position in &positions {
                let Operand::Scalar(arg, ty, _) = &inputs[position] else {
                    return Err("expected scalar intrinsic arguments".into());
                };
                scalars.push((arg.clone(), *ty));
            }
            return intrinsics::lower(f, d, &scalars, self.alias, &scope.types);
        }
        if self.depth == 0
            && !procedure
            && projection.is_none()
            && outputs.is_empty()
            && call.keywords.is_empty()
            && call.args.len() == 1
            && self.indices.len() == 1
            && ident(&call.args[0]) == Some(self.indices[0].as_str())
            && self.effects.stable(&self.indices[0])
            && matches!(inputs.as_slice(), [Operand::Scalar(_, "i32", _)])
        {
            self.finite.observe(call, f);
        }
        let mut inner = Compiler {
            effects: flow::Effects::of(&f.body),
            depth: self.depth + 1,
            ordered: self.ordered,
            fusing: self.fusing,
            checked_single: self.checked_single,
            branch: self.branch.clone(),
            in_branch: self.in_branch,
            active_shape_bounds: self.active_shape_bounds.clone(),
            pure: self.pure || (!procedure && outputs.is_empty()),
            local_return: procedure && (self.ordered || self.fusing || !self.tail_call),
            exclude: self.exclude.clone(),
            results: vec![values::Field::default(); outputs.len()],
            projection,
            symbols: Some(scope),
            alias: self.alias,
            lines: self.lines,
            constants: integers,
            ..Default::default()
        };
        // Evaluate arguments exactly once, before binding any formal names.
        let mut block = String::new();
        for (i, operand) in inputs.iter().enumerate() {
            if let Operand::Vector(lanes, _) = operand {
                for (j, code) in lanes.iter().enumerate() {
                    block.push_str(&format!("let argument_{i}_{j}={code};\n"));
                }
            }
            if let Operand::Scalar(code, _, _) = operand {
                block.push_str(&format!("let argument_{i}={code};\n"));
            }
        }
        for axis in 0..self.indices.len() {
            inner.indices.push(format!("__gpu_axis_{axis}"));
        }
        let mut coordinate_args = HashMap::new();
        for (arg, &i) in f.args.args.iter().zip(&positions) {
            let input = &inputs[i];
            let key = checked_name(&arg.def.arg)?;
            inner.params.insert(key.into());
            match input {
                Operand::Scalar(_, ty, axis) => {
                    inner.locals.insert(key.into(), *ty);
                    if *ty == "i32" && inner.effects.rebinds(key) {
                        inner.mutable_inputs.insert(key.into());
                        block.push_str(&format!("let mut v_{key}=0i32;v_{key}=argument_{i};\n"));
                        continue;
                    }
                    let actual = actuals[i];
                    self.forward_partition(&mut inner, key, actual)?;
                    if let Some(rows) = self.row_source(actual) {
                        inner.row_aliases.insert(key.into(), rows);
                    }
                    if let Some(n) = self.constant_index(actual) {
                        inner.literal_args.insert(key.into(), n);
                        // Normalize the literal to an expanded device value.
                        // CubeCL otherwise propagates a compile-time branch
                        // into a short-circuit expression with a runtime arm.
                        block.push_str(&format!("let mut v_{key}=0i32;v_{key}=argument_{i};\n"));
                        continue;
                    }
                    if let Some(id) = ident(actual) {
                        if *ty == "i32" && self.sweeps.coordinate(id).is_some() {
                            coordinate_args.insert(id.into(), key.into());
                        }
                        if let Some((local, map)) = &self.row {
                            if id == local {
                                inner.row = Some((key.into(), map.clone()));
                            }
                        }
                        if let Some((position, plan)) = self.segment_locals.get(id) {
                            inner
                                .segment_locals
                                .insert(key.into(), (*position, plan.clone()));
                        }
                        if let Some(origin) = self.lane_sources.get(id) {
                            inner.lane_sources.insert(key.into(), origin.clone());
                        }
                        if let Some(bound) = self.fixed.get(id) {
                            inner.fixed.insert(key.into(), *bound);
                        }
                        if let Some(origin) = self.scalar_names.get(id) {
                            inner.scalar_names.insert(key.into(), origin.clone());
                        }
                    }
                    if let Some(n) = axis {
                        inner.indices[*n] = key.into();
                    }
                    block.push_str(&format!("let v_{key}=argument_{i};\n"));
                }
                Operand::Vector(lanes, t) => {
                    if inner.effects.modifies(key) && (procedure || self.expanded) {
                        return Err("vector parameter edits require a value-returning helper outside expanded batches".into());
                    }
                    inner.products.insert(key.into(), lanes.len());
                    for j in 0..lanes.len() {
                        let lane = values::lane_name(key, j);
                        if inner.effects.modifies(key) {
                            block.push_str(&format!(
                                "let mut v_{lane}=0{t};v_{lane}=argument_{i}_{j};\n"
                            ));
                        } else {
                            block.push_str(&format!("let v_{lane}=argument_{i}_{j};\n"));
                        }
                        inner.locals.insert(lane, *t);
                    }
                }
                Operand::Array(id, ..) => {
                    inner.handles.insert(key.into(), id.clone());
                }
                Operand::Structure(owner, class) => {
                    inner.structures.insert(key.into(), class);
                    let prefix = format!("{owner}.");
                    for (base, nested) in &self.structures {
                        if let Some(path) = base.strip_prefix(&prefix) {
                            inner.structures.insert(format!("{key}.{path}"), nested);
                        }
                    }
                    for ((base, field), id) in &self.members {
                        let bound = if base == owner {
                            key.to_string()
                        } else if let Some(path) = base.strip_prefix(&prefix) {
                            format!("{key}.{path}")
                        } else {
                            continue;
                        };
                        inner.members.insert((bound, field.clone()), id.clone());
                        if let Some(t) = self.locals.get(id) {
                            inner.locals.insert(id.clone(), *t);
                        }
                    }
                }
            }
        }
        inner.sweeps.coordinates = self.sweeps.forward(&coordinate_args);
        self.swap_access(&mut inner);
        let statements = without_doc(&f.body);
        inner.lookup_pattern(statements);
        let (body, ty) = if procedure {
            let mut code = if let Some((Stmt::Return(last), prefix)) = statements.split_last() {
                let mut code = inner.statements(prefix)?;
                if let Some(value) = &last.value {
                    if let Some(n) = inner.width(value) {
                        for i in 0..n {
                            let (value, _) = inner.project(value, i, n)?;
                            code.push_str(&format!("let unused_{i}={value};"));
                        }
                    } else {
                        let (value, _) = inner.expr(value)?;
                        code.push_str(&format!("let unused_value={value};"));
                    }
                }
                code
            } else {
                inner.statements(statements)?
            };
            code.push('\n');
            if f.returns.is_some() {
                return Err("cannot discard an annotated helper result".into());
            }
            // Inlined procedures must not return from the calling kernel.
            // A return in a tail call can still use a direct kernel exit.
            let flag = format!("__gpu_done{}", inner.depth);
            if inner.local_return && inner.effects.exits {
                code.insert_str(0, &format!("let mut {flag}=false;\n"));
            }
            (code, "void")
        } else {
            match inner.return_body(statements) {
                Ok(result) => result,
                Err(reason) => return Err(format!("helper {name}: {reason}")),
            }
        };
        for id in inner.locals.keys().chain(inner.declarations.keys()) {
            for name in inner.handles.values() {
                if name == id {
                    return Err(format!("helper scalar shadows array {id}"));
                }
            }
        }
        self.swap_access(&mut inner);
        block.push_str(&inner.local_declarations());
        outputs.copy_from_slice(&inner.results);
        if let Some(r) = &f.returns {
            for index in 0..outputs.len().max(1) {
                let (actual, piece) = if outputs.is_empty() {
                    (values::Field::scalar(ty), projection)
                } else {
                    (outputs[index], Some((index, outputs.len())))
                };
                let declared = if let Some((part, count)) = piece {
                    if let Expr::Subscript(args) = r.as_ref() {
                        let members = items(&args.slice);
                        if !matches!(ident(&args.value), Some("tuple" | "Tuple"))
                            || members.len() != count
                        {
                            return Err("invalid tuple return annotation".into());
                        }
                        dtype(&members[part], self.alias, &scope.types)?
                    } else {
                        let (width, element) = vector(dtype(r, self.alias, &scope.types)?)
                            .ok_or("expected result vector type")?;
                        if width != count {
                            return Err("incorrect vector return width".into());
                        }
                        element
                    }
                } else {
                    dtype(r, self.alias, &scope.types)?
                };
                if values::Field::declared(declared) != actual {
                    return Err(format!("incorrect return type for helper {name}"));
                }
            }
        }
        if block.len() + body.len() > 256 * 1024 {
            return Err("inlined expression too large".into());
        }
        Ok((format!("{{{block}{body}}}"), ty))
    }

    fn capture_fields(&mut self, value: &Expr) -> Result<String> {
        let mut code = String::new();
        let (bindings, components) = self.bind_fields(value, self.results.len())?;
        code.push_str(&bindings);
        for (i, ty) in components.into_iter().enumerate() {
            if self.results[i].width != 0 && self.results[i] != ty {
                return Err("inconsistent return component type".into());
            }
            self.results[i] = ty;
            for lane in 0..ty.width {
                let slot = ty.suffix(i, lane);
                code.push_str(&format!(
                    "__gpu_result_{}_{slot}=__gpu_tuple_{slot};\n",
                    self.depth
                ));
            }
        }
        Ok(code)
    }

    pub(super) fn capture_return(&mut self, value: &Expr) -> Result<String> {
        if !self.results.is_empty() {
            let code = self.capture_fields(value)?;
            return Ok(format!("{code}__gpu_done{}=true;", self.depth));
        }
        let (result, ty) = if let Some((part, count)) = self.projection {
            self.project(value, part, count)?
        } else {
            self.expr(value)?
        };
        if let Some(previous) = self.return_value.replace(ty) {
            if !previous.is_empty() && previous != ty {
                return Err("inconsistent helper loop return type".into());
            }
        }
        let depth = self.depth;
        Ok(format!(
            "__gpu_return_{depth}={result};__gpu_done{depth}=true;"
        ))
    }
    fn loop_returns(&mut self, stmts: &[Stmt]) -> Result<(String, Ty)> {
        if !matches!(stmts.last(),Some(Stmt::Return(r)) if r.value.is_some()) {
            return Err("helper with loop return requires a final return".into());
        }
        self.local_return = true;
        self.return_value = Some("");
        self.intervals = interval::Facts::of(stmts, &self.params);
        let source = self.statements(stmts)?;
        if !self.results.is_empty() {
            return Ok((
                format!("let mut __gpu_done{}=false;\n{source}", self.depth),
                "void",
            ));
        }
        let Some(ty) = self.return_value else {
            return Err("untyped helper return".into());
        };
        if !matches!(
            ty,
            "bool" | "i32" | "u8" | "u16" | "i16" | "u32" | "i64" | "u64" | "f32" | "f64"
        ) {
            return Err("expected scalar loop return".into());
        }
        let init = if ty == "bool" {
            "false".to_owned()
        } else {
            format!("0{ty}")
        };
        let depth = self.depth;
        Ok((format!("let mut __gpu_done{depth}=false;let mut __gpu_return_{depth}={init};\n{source}__gpu_return_{depth}"),ty))
    }
    // On the false edge of (i < 0 or i >= N), i is a valid index
    // into a dimension of at least N records. Only immutable integer
    // formals can carry the fact through the remaining helper body.
    fn bounded_formal(&self, test: &Expr) -> Option<(String, grid::Axis)> {
        let Expr::BoolOp(b) = test else { return None };
        if b.op != ast::BoolOp::Or {
            return None;
        }
        let [Expr::Compare(lo), Expr::Compare(hi)] = b.values.as_slice() else {
            return None;
        };
        let ([ast::CmpOp::Lt], [zero]) = (lo.ops.as_slice(), lo.comparators.as_slice()) else {
            return None;
        };
        let ([ast::CmpOp::GtE], [end]) = (hi.ops.as_slice(), hi.comparators.as_slice()) else {
            return None;
        };
        let name = ident(&lo.left)?;
        if ident(&hi.left)? != name
            || integer(zero)? != 0
            || !self.params.contains(name)
            || self.effects.rebinds(name)
            || self.locals.get(name) != Some(&"i32")
        {
            return None;
        }
        let extent = self.constant_index(end)?;
        Some((name.to_owned(), grid::Axis::Fixed(extent)))
    }

    fn return_body(&mut self, stmts: &[Stmt]) -> Result<(String, Ty)> {
        if values::returns_in_loop(stmts) {
            return self.loop_returns(stmts);
        }
        self.return_path(stmts, &[], &mut 4096)
    }

    // An inner branch can fall through to a return in an enclosing block.
    // Carry those continuations in source order. Expand only reachable paths
    // and cap work for pathological trees of partially returning branches.
    fn return_path<'s>(
        &mut self,
        stmts: &'s [Stmt],
        following: &[&'s [Stmt]],
        budget: &mut usize,
    ) -> Result<(String, Ty)> {
        let mut code = String::new();
        for (pos, stmt) in stmts.iter().enumerate() {
            *budget = budget
                .checked_sub(1)
                .ok_or("helper return tree too large")?;
            match stmt {
                Stmt::Return(ret) if pos + 1 == stmts.len() => {
                    let value = ret.value.as_deref().ok_or("expected helper result")?;
                    if !self.results.is_empty() {
                        code.push_str(&self.capture_fields(value)?);
                        return Ok((code, "void"));
                    }
                    let (result, ty) = if let Some((part, count)) = self.projection {
                        self.project(value, part, count)?
                    } else {
                        self.expr(value)?
                    };
                    return Ok((format!("{code}{result}"), ty));
                }
                Stmt::Assign(a) if a.targets.len() == 1 => {
                    code.push_str(&self.assign(&a.targets[0], &a.value, None)?);
                }
                Stmt::AugAssign(a) => {
                    code.push_str(&self.assign(&a.target, &a.value, Some(a.op))?);
                }
                Stmt::For(f) if !values::returns(&f.body) => {
                    code.push_str(&self.range(f)?);
                }
                Stmt::While(w) if !values::returns(&w.body) => {
                    code.push_str(&self.statements(std::slice::from_ref(stmt))?);
                }
                Stmt::If(branch)
                    if !values::returns(&branch.body) && !values::returns(&branch.orelse) =>
                {
                    code.push_str(&self.statements(std::slice::from_ref(stmt))?);
                }
                Stmt::If(branch) => {
                    let test = self.condition(&branch.test)?;
                    let mut next = following.to_vec();
                    if pos + 1 < stmts.len() {
                        next.push(&stmts[pos + 1..]);
                    }
                    let saved = self.locals.clone();
                    let widths = self.guarded_lengths.clone();
                    self.assume_length(&branch.test);
                    let (yes, left) = self.return_path(&branch.body, &next, budget)?;
                    self.guarded_lengths = widths;
                    self.locals = saved;
                    let ranges = self.grid_ranges.clone();
                    if let Some((key, extent)) = self.bounded_formal(&branch.test) {
                        self.grid_ranges.insert(key, extent);
                    }
                    let (no, right) = self.return_path(&branch.orelse, &next, budget)?;
                    self.grid_ranges = ranges;
                    if left != right {
                        return Err("helper return branches disagree".into());
                    }
                    return Ok((format!("{code}if {test} {{{yes}}} else {{{no}}}"), left));
                }
                _ => {
                    return Err(
                        "helper must be a pure scalar expression or a returning conditional".into(),
                    )
                }
            }
        }
        if let Some((tail, rest)) = following.split_last() {
            let (suffix, ty) = self.return_path(tail, rest, budget)?;
            return Ok((format!("{code}{suffix}"), ty));
        }
        Err("helper is missing a return value".into())
    }
}

type FieldCache = HashMap<(*const ast::StmtFunctionDef, usize), HashSet<String>>;

#[derive(Eq, PartialEq, Hash)]
enum Formal {
    Pos(usize),
    Key(String),
}

struct Fields<'a> {
    owner: &'a str,
    used: HashSet<String>,
    calls: HashSet<(String, Formal, String)>,
}
impl Fields<'_> {
    fn track(&mut self, key: &str, position: Formal, expr: &Expr) {
        if let Some(path) = qualified(expr) {
            if path == self.owner {
                self.calls
                    .insert((key.to_string(), position, String::new()));
            } else if let Some(suffix) = path.strip_prefix(&format!("{}.", self.owner)) {
                self.calls
                    .insert((key.to_string(), position, format!("{suffix}.")));
            }
        }
    }
}
impl ast::Visitor for Fields<'_> {
    fn visit_keyword(&mut self, kw: ast::Keyword) {
        self.visit_expr(kw.value);
    }
    fn visit_expr_call(&mut self, c: ast::ExprCall) {
        if let Some(key) = qualified(&c.func) {
            for (position, e) in c.args.iter().enumerate() {
                self.track(&key, Formal::Pos(position), e);
            }
            for kw in &c.keywords {
                if let Some(id) = &kw.arg {
                    self.track(&key, Formal::Key(id.to_string()), &kw.value);
                }
            }
        }
        self.generic_visit_expr_call(c);
    }
    fn visit_expr_attribute(&mut self, a: ast::ExprAttribute) {
        if let Some(base) = qualified(&a.value) {
            if base == self.owner {
                self.used.insert(a.attr.to_string());
            } else if let Some(path) = base.strip_prefix(&format!("{}.", self.owner)) {
                self.used.insert(format!("{path}.{}", a.attr));
            }
        }
        self.generic_visit_expr_attribute(a);
    }
}

// An unconditional choice of two named formal records can forward
// fields through either one. Type and lifetime checks occur in lowering.
pub(super) fn named_choice(assignment: &ast::StmtAssign) -> Option<(&str, &Expr, &str, &str)> {
    let [target] = assignment.targets.as_slice() else {
        return None;
    };
    let Expr::Call(call) = &*assignment.value else {
        return None;
    };
    if warp(&call.func) != Some("where") || !call.keywords.is_empty() {
        return None;
    }
    let [cond, yes, no] = call.args.as_slice() else {
        return None;
    };
    Some((ident(target)?, cond, ident(yes)?, ident(no)?))
}

// Trace only fields reachable from the specific argument. Avoid counting
// unused fields and avoid exponential recursion through shared helpers.
fn used_fields<'a>(
    scope: &'a Symbols<'a>,
    owner: &str,
    stmts: &[Stmt],
    class: &ast::StmtClassDef,
    cache: &mut FieldCache,
    depth: usize,
) -> Result<HashSet<String>> {
    use ast::Visitor;
    if depth >= 12 {
        return Err("excessive struct forwarding depth".into());
    }
    let mut fields = Fields {
        owner,
        used: HashSet::new(),
        calls: HashSet::new(),
    };
    for (pos, stmt) in stmts.iter().enumerate() {
        fields.visit_stmt(stmt.clone());
        if let Stmt::Assign(a) = stmt {
            if let Some((alias, _, yes, no)) = named_choice(a) {
                if owner == yes || owner == no {
                    let mut selected = Fields {
                        owner: alias,
                        used: HashSet::new(),
                        calls: HashSet::new(),
                    };
                    for next in &stmts[pos + 1..] {
                        selected.visit_stmt(next.clone());
                    }
                    fields.used.extend(selected.used);
                    fields.calls.extend(selected.calls);
                }
            }
        }
    }
    // A local copy of a nested record can access additional fields
    // directly or pass them through a helper, including inside branches.
    #[derive(Default)]
    struct Copies(Vec<(String, String)>);
    impl ast::Visitor for Copies {
        fn visit_stmt_assign(&mut self, stmt: ast::StmtAssign) {
            if let ([Expr::Name(dst)], Some(src)) =
                (stmt.targets.as_slice(), qualified(&stmt.value))
            {
                self.0.push((dst.id.to_string(), src));
            }
        }
    }
    let mut copies = Copies::default();
    for stmt in stmts {
        copies.visit_stmt(stmt.clone());
    }
    for (alias, src) in copies.0 {
        let Some(path) = src.strip_prefix(&format!("{owner}.")) else {
            continue;
        };
        let mut selected = Fields {
            owner: &alias,
            used: HashSet::new(),
            calls: HashSet::new(),
        };
        for stmt in stmts {
            selected.visit_stmt(stmt.clone());
        }
        fields.used.extend(
            selected
                .used
                .into_iter()
                .map(|field| format!("{path}.{field}")),
        );
        fields.calls.extend(
            selected
                .calls
                .into_iter()
                .map(|(f, p, extra)| (f, p, format!("{path}.{extra}"))),
        );
    }
    for (callee, formal, prefix) in fields.calls {
        let (unit, key) = if let Some((index, original)) = scope.imported.get(&callee) {
            (&scope.dependencies[*index].0, original.as_str())
        } else {
            (scope, callee.as_str())
        };
        let Some(candidates) = unit.helpers.get(key) else {
            continue;
        };
        for &f in candidates {
            let position = match &formal {
                Formal::Pos(i) => *i,
                Formal::Key(key) => {
                    let mut index = 0;
                    for item in &f.args.args {
                        if item.def.arg.as_str() == key {
                            break;
                        }
                        index += 1;
                    }
                    index
                }
            };
            let Some(arg) = f.args.args.get(position) else {
                continue;
            };
            let Some(ty) = arg.def.annotation.as_deref().and_then(qualified) else {
                continue;
            };
            let Some((expected, _)) = unit.structure(&ty) else {
                continue;
            };
            if !prefix.is_empty() || std::ptr::eq(class, expected) {
                // Reachability is conservative for an overloaded child.
                // Actual argument type identity is checked again in invoke.
                let binding = (std::ptr::from_ref(f), position);
                let paths = if let Some(previous) = cache.get(&binding) {
                    previous
                } else {
                    let found =
                        used_fields(unit, &arg.def.arg, &f.body, expected, cache, depth + 1)?;
                    cache.entry(binding).or_insert(found)
                };
                for path in paths {
                    fields.used.insert(format!("{prefix}{path}"));
                }
            }
        }
    }
    Ok(fields.used)
}

impl<'a> Compiler<'a> {
    pub(super) fn reference(&self, expr: &Expr) -> Option<String> {
        if let Expr::Attribute(a) = expr {
            let key = (qualified(&a.value)?, a.attr.to_string());
            let id = self.members.get(&key)?;
            return Some(self.order.resolve(id));
        }
        let name = ident(expr)?;
        if self.depth != 0 {
            return self.handles.get(name).cloned();
        }
        Some(self.order.resolve(name))
    }

    pub(super) fn argument(
        &mut self,
        position: usize,
        field: Option<String>,
        id: String,
        annotation: &Expr,
        module: &Symbols<'_>,
    ) -> Result<Argument> {
        let (mut ty, ndim, mut width) = record_parameter(annotation, self.alias, module)?;
        if !self.checked && width > 4 {
            return Err("wide record arrays require checked execution".into());
        }
        if ty == "generic" {
            if field.is_some() {
                return Err("struct array fields require explicit dtypes".into());
            }
            if let Some(fixed) = self.fixed_generic {
                (width, ty) = vector(fixed).unwrap_or((1, fixed));
            } else {
                self.generic.get_or_insert(position);
                ty = if self.single_precision { "f32" } else { "f64" };
            }
        }
        if width > 1 {
            if ndim == 0 {
                return Err("expected a vector array argument".into());
            }
            self.vectors.insert(id.clone(), width);
        }
        let array = ndim > 0;
        if array {
            self.arrays.insert(id.clone(), ty);
            self.ranks.insert(id.clone(), ndim);
        } else {
            self.locals.insert(id.clone(), ty);
        }
        Ok(Argument {
            rank: ndim,
            width,
            position,
            field,
            component: None,
            name: id,
            layout: Layout::Direct,
            ty,
            array,
            writable: false,
            uniform: false,
        })
    }

    /// A numerical record array crosses the host boundary as immutable
    /// typed columns. No user-defined byte offsets or padding enter a kernel.
    pub(super) fn columns(
        &mut self,
        position: usize,
        owner: &str,
        class: &'a ast::StmtClassDef,
        scope: &'a Symbols<'a>,
    ) -> Result<Vec<Argument>> {
        let name = checked_name(&class.name)?;
        let mut fields = HashSet::new();
        let mut args = Vec::new();
        self.structures.insert(owner.into(), class);
        for item in without_doc(&class.body) {
            let Stmt::AnnAssign(field) = item else {
                return Err("expected typed scalar record fields".into());
            };
            let key = checked_name(ident(&field.target).ok_or("expected named field")?)?;
            if !fields.insert(key) || fields.len() > 32 || field.value.is_some() {
                return Err(
                    "record arrays require up to 32 distinct fields without defaults".into(),
                );
            }
            let (ty, rank, width) = record_parameter(&field.annotation, self.alias, scope)?;
            if rank != 0
                || width != 1
                || !matches!(ty, "f32" | "f64" | "i32" | "u32" | "i16" | "u16" | "u8")
            {
                return Err("record arrays require explicit numerical scalar fields".into());
            }
            args.push(Argument {
                rank: 1,
                width: 1,
                position,
                field: Some(format!("[{name}].{key}")),
                component: None,
                name: format!("__gpu_column_{position}_{key}"),
                layout: Layout::Shaped { rank: 1 },
                ty,
                array: true,
                writable: false,
                uniform: false,
            });
        }
        if args.is_empty() {
            return Err("empty record array dtype".into());
        }
        Ok(args)
    }

    /// Lower only accessed fields, in declaration order. Keep scalar arguments
    /// by value and array bindings by reference, including writable arrays.
    pub(super) fn flatten(
        &mut self,
        position: usize,
        owner: &str,
        class: &'a ast::StmtClassDef,
        scope: &'a Symbols<'a>,
        stmts: &[Stmt],
    ) -> Result<Vec<Argument>> {
        let used = used_fields(
            self.module(),
            owner,
            stmts,
            class,
            &mut FieldCache::new(),
            0,
        )?;
        // A kernel can retain a common signature while using only a subset
        // of the records. Keep host arity and all original argument indices.
        // A forwarded or otherwise referenced record must still resolve.
        if used.is_empty() && !compaction::uses(stmts).contains_key(owner) {
            return Ok(Vec::new());
        }
        let mut args = Vec::new();
        let record = Record {
            owner: owner.into(),
            path: String::new(),
            class,
            scope,
        };
        self.bind_record(position, &record, used, &mut args)?;
        Ok(args)
    }

    fn bind_record(
        &mut self,
        position: usize,
        record: &Record<'a>,
        mut used: HashSet<String>,
        args: &mut Vec<Argument>,
    ) -> Result<()> {
        if used.is_empty() {
            return Err(format!("no reachable fields of {}", record.owner));
        }
        if record.path.matches('.').count() > 12 {
            return Err("excessive struct nesting".into());
        }
        self.structures.insert(record.owner.clone(), record.class);
        for stmt in without_doc(&record.class.body) {
            let Stmt::AnnAssign(field) = stmt else {
                continue;
            };
            let key = checked_name(ident(&field.target).ok_or("expected named field")?)?;
            if !used.remove(key) {
                continue;
            }
            let path = format!("{}{key}", record.path);
            let mut child = HashSet::new();
            let prefix = format!("{key}.");
            for other in &used {
                if let Some(rest) = other.strip_prefix(&prefix) {
                    child.insert(rest.to_string());
                }
            }
            for suffix in &child {
                used.remove(&format!("{prefix}{suffix}"));
            }
            if let Some(name) = qualified(&field.annotation) {
                if let Some((class, scope)) = record.scope.structure(&name) {
                    let nested = Record {
                        class,
                        scope,
                        owner: format!("{}.{key}", record.owner),
                        path: format!("{path}."),
                    };
                    self.bind_record(position, &nested, child, args)?;
                    continue;
                }
            }
            let id = if record.path.is_empty() {
                format!("__gpu_field_{position}_{key}")
            } else {
                format!("__gpu_nested_{position}_{}_{key}", args.len())
            };
            self.members
                .insert((record.owner.clone(), key.into()), id.clone());
            self.params.insert(id.clone());
            args.push(self.argument(position, Some(path), id, &field.annotation, record.scope)?);
        }
        if !used.is_empty() {
            return Err(format!("unknown member of {}", record.owner));
        }
        Ok(())
    }
}
struct Record<'a> {
    owner: String,
    path: String,
    class: &'a ast::StmtClassDef,
    scope: &'a Symbols<'a>,
}
