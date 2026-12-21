// SPDX-License-Identifier: AGPL-3.0-only
//! Closed numerical subset of a void native declaration. Source never
//! reaches a native compiler. Lower a single counted loop, scalar FP64
//! accumulators and guarded gathers to the usual checked IR. C and Python
//! parse the accepted arithmetic with identical precedence. No calls,
//! casts, implicit promotions, pointer arithmetic or arbitrary statements.
use super::{memory::Place, *};

const INVALID: &str = "unsupported native loop (expected bounded FP64 array arithmetic)";

#[derive(Default)]
struct Scope {
    arguments: HashSet<String>,
    scalars: HashMap<String, Number>,
    buffers: HashMap<String, Array>,
    mutable: HashSet<String>,
    accumulators: HashSet<String>,
}

fn identifier(name: &str) -> Result<&str> {
    if !matches!(
        name.as_bytes().first(),
        Some(b'_' | b'a'..=b'z' | b'A'..=b'Z')
    ) {
        return Err(INVALID.into());
    }
    checked_name(name)
}
impl Scope {
    fn fresh(&self, name: &str) -> Result<()> {
        if self.arguments.contains(name)
            || self.scalars.contains_key(name)
            || self.buffers.contains_key(name)
        {
            return Err(INVALID.into());
        }
        identifier(name)?;
        Ok(())
    }

    fn number(&self, name: &str) -> Result<Number> {
        self.scalars
            .get(name)
            .copied()
            .ok_or_else(|| INVALID.into())
    }

    fn expr(&self, b: &mut Builder, e: &Expr) -> Result<Number> {
        match e {
            Expr::Name(n) => self.number(n.id.as_str()),
            Expr::Constant(c) => match c.value {
                Constant::Int(_) => Ok(b.int(symbols::integer(e).ok_or(INVALID)?)),
                Constant::Float(v) if v.is_finite() => Ok(b.literal("f64", v)),
                _ => Err(INVALID.into()),
            },
            Expr::Subscript(item) => {
                let alias = ident(&item.value).ok_or(INVALID)?;
                let array = *self.buffers.get(alias).ok_or(INVALID)?;
                let index = self.expr(b, &item.slice)?.index()?;
                let offset = b.offset(array, &[index])?;
                b.read(&Place::Cell(array, offset))?.number()
            }
            Expr::BinOp(v)
                if matches!(
                    v.op,
                    ast::Operator::Add | ast::Operator::Sub | ast::Operator::Mult
                ) =>
            {
                let x = self.expr(b, &v.left)?;
                let y = self.expr(b, &v.right)?;
                if !matches!(x.shape.ty, "i32" | "f64") {
                    return Err(INVALID.into());
                }
                b.binary(v.op, x, y)
            }
            Expr::Compare(c)
                if c.ops.len() == 1
                    && matches!(
                        c.ops[0],
                        ast::CmpOp::Gt | ast::CmpOp::Lt | ast::CmpOp::GtE | ast::CmpOp::LtE
                    ) =>
            {
                let x = self.expr(b, &c.left)?;
                let y = self.expr(b, &c.comparators[0])?;
                if x.shape.ty != "i32" || y.shape.ty != "i32" {
                    return Err(INVALID.into());
                }
                b.compare(c.ops[0], x, y)
            }
            _ => Err(INVALID.into()),
        }
    }

    fn parse(&self, b: &mut Builder, source: &str) -> Result<Number> {
        // Exclude comments, preprocessor tokens, C increments and strings
        // before using the expression parser. Bound parser input separately.
        if source.len() > 512
            || source.contains("++")
            || source.contains("--")
            || !source
                .bytes()
                .all(|x| x.is_ascii_alphanumeric() || b" _.+*-<>=()[]".contains(&x))
        {
            return Err(INVALID.into());
        }
        let e = Expr::parse(source, "<numerical expression>").map_err(|_| INVALID)?;
        self.expr(b, &e)
    }

    fn declare(
        &mut self,
        b: &mut Builder,
        line: &str,
        arrays: &HashMap<&str, Array>,
    ) -> Result<()> {
        let decl = line.strip_suffix(';').ok_or(INVALID)?;
        let (left, right) = decl.split_once(" = ").ok_or(INVALID)?;
        if let Some(key) = left.strip_prefix("const int ") {
            self.fresh(key)?;
            let input = right.strip_suffix(".shape.dims[0]").ok_or(INVALID)?;
            let n = b.size(*arrays.get(input).ok_or(INVALID)?, 0)?;
            self.scalars.insert(key.to_owned(), n);
            return Ok(());
        }
        let readonly = left.starts_with("const ");
        let name = left
            .strip_prefix("const ")
            .unwrap_or(left)
            .strip_prefix("double* __restrict__ ")
            .ok_or(INVALID)?;
        self.fresh(name)?;
        let input = right.strip_suffix(".data").ok_or(INVALID)?;
        let array = *arrays.get(input).ok_or(INVALID)?;
        if self.buffers.values().any(|a| a.slot == array.slot) {
            return Err(INVALID.into());
        }
        self.buffers.insert(name.to_owned(), array);
        if !readonly {
            self.mutable.insert(name.to_owned());
        }
        Ok(())
    }

    fn statement(&mut self, b: &mut Builder, line: &str, iterator: &str) -> Result<()> {
        let stmt = line.strip_suffix(';').ok_or(INVALID)?;
        if let Some(test) = stmt.strip_prefix("if (") {
            let (predicate, update) = test.split_once(") ").ok_or(INVALID)?;
            let (key, right) = update.split_once(" += ").ok_or(INVALID)?;
            if !self.accumulators.contains(key) {
                return Err(INVALID.into());
            }
            let flag = self.parse(b, predicate)?;
            if flag.shape.ty != "bool" {
                return Err(INVALID.into());
            }
            let skip = b.jump(Code::BRANCH_ZERO, flag.base);
            let acc = self.number(key)?;
            let value = self.parse(b, right)?;
            let sum = b.calc(Code::ADD, acc, value)?;
            b.copy(acc, sum)?;
            b.patch(skip);
            return Ok(());
        }
        let (left, right) = stmt.split_once(" = ").ok_or(INVALID)?;
        let value = self.parse(b, right)?;
        if value.shape != Shape::scalar("f64") {
            return Err(INVALID.into());
        }
        if let Some(key) = left
            .strip_prefix("const ")
            .unwrap_or(left)
            .strip_prefix("double ")
        {
            self.fresh(key)?;
            let local = b.scalar("f64");
            b.copy(local, value)?;
            self.scalars.insert(key.to_owned(), local);
            if !left.starts_with("const ") {
                self.accumulators.insert(key.to_owned());
            }
        } else {
            let alias = left.strip_suffix(&format!("[{iterator}]")).ok_or(INVALID)?;
            if !self.mutable.contains(alias) {
                return Err(INVALID.into());
            }
            let array = self.buffers[alias];
            let offset = b.offset(array, &[self.number(iterator)?])?;
            b.write(&Place::Cell(array, offset), &Value::Number(value))?;
        }
        Ok(())
    }
}

impl Builder {
    pub(super) fn native_loop(
        &mut self,
        f: &ast::StmtFunctionDef,
        d: &ast::ExprCall,
        values: &[Value<'_>],
    ) -> Result<()> {
        let [Expr::Constant(c)] = d.args.as_slice() else {
            return Err(INVALID.into());
        };
        let Constant::Str(text) = &c.value else {
            return Err(INVALID.into());
        };
        if !d.keywords.is_empty() || text.len() > 8192 || !text.is_ascii() {
            return Err(INVALID.into());
        }
        let mut arrays = HashMap::new();
        let mut scope = Scope::default();
        for (arg, value) in f.args.args.iter().zip(values) {
            let key = arg.def.arg.as_str();
            scope.arguments.insert(key.to_owned());
            match value {
                Value::Array(a) if a.rank == 1 && a.width == 1 && a.ty == "f64" => {
                    arrays.insert(key, *a);
                }
                Value::Number(n) if matches!(n.shape.ty, "i32" | "f64") => {
                    scope.scalars.insert(key.to_owned(), n.scalar()?);
                }
                _ => return Err(INVALID.into()),
            }
        }
        let mut lines = text.trim().lines().map(str::trim);
        let header = loop {
            let line = lines.next().ok_or(INVALID)?;
            if line.starts_with("for ") {
                break line;
            }
            scope.declare(self, line, &arrays)?;
        };
        let tokens: Vec<_> = header.split_ascii_whitespace().collect();
        let ["for", "(int", var, "=", first, check, "<", stop, add, "{"] = tokens.as_slice() else {
            return Err(INVALID.into());
        };
        if var != check || **add != format!("++{var})") || scope.mutable.is_empty() {
            return Err(INVALID.into());
        }
        scope.fresh(var)?;
        let begin = scope
            .number(first.strip_suffix(';').ok_or(INVALID)?)?
            .index()?;
        let limit = scope
            .number(stop.strip_suffix(';').ok_or(INVALID)?)?
            .index()?;
        let cursor = self.scalar("i32");
        self.copy(cursor, begin)?;
        scope.scalars.insert(var.to_string(), cursor);
        let one = self.int(1);
        let head = self.instructions.len() as u32;
        let flag = self.calc(Code::LT, cursor, limit)?;
        let end = self.jump(Code::BRANCH_ZERO, flag.base);
        let mut body: Vec<_> = lines.collect();
        if body.pop() != Some("}") || body.is_empty() {
            return Err(INVALID.into());
        }
        for line in body {
            scope.statement(self, line, var)?;
        }
        self.emit(Code::I_ADD, cursor.base, cursor.base, one.base);
        self.emit(Code::JUMP, head, 0, 0);
        self.patch(end);
        self.restricted_pointers = true;
        Ok(())
    }
}
