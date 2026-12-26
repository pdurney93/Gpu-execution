// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
use ast::{BoolOp, UnaryOp};

impl Builder {
    // Named access shares the indexed lane operation. Keep the address
    // for a local assignment, and snapshot the scalar for an expression.
    pub(super) fn field_place<'a>(
        &mut self,
        value: Value<'a>,
        key: &str,
    ) -> Result<memory::Place<'a>> {
        if let Value::Number(number) = value {
            if number.shape.cols == 1 && number.shape.rows > 1 {
                let index = values::named_lane(key, number.shape.rows as usize)?;
                return Ok(memory::Place::Lane(number, self.int(index as i32)));
            }
        }
        Ok(memory::Place::Local(value.field(key)?))
    }
    pub(super) fn condition(&mut self, s: &mut Frame<'_>, test: &Expr) -> Result<Number> {
        let v = self.expr(s, test)?.number()?.scalar()?;
        if v.shape.ty == "i32" {
            return self.cast("bool", v);
        }
        if v.shape.ty != "bool" {
            return Err(format!("expected boolean test, found {}", v.shape.ty));
        }
        Ok(v)
    }
    fn boolean(&mut self, s: &mut Frame<'_>, b: &ast::ExprBoolOp) -> Result<Number> {
        let mut ends = vec![];
        let mut out = self.scalar("bool");
        let mut conditional = false;
        for arg in &b.values {
            let flag = self.condition(s, arg)?;
            self.copy(out, flag)?;
            if let Some(x) = flag.known {
                out.known = flag.known;
                if (x != 0) == (b.op == BoolOp::Or) {
                    break;
                }
                continue;
            }
            conditional = true;
            let gate = if b.op == BoolOp::Or {
                self.unary(Code::NOT, flag, "bool")
            } else {
                flag
            };
            ends.push(self.jump(Code::BRANCH_ZERO, gate.base));
        }
        if conditional {
            out.known = None;
        }
        for p in ends {
            self.patch(p);
        }
        Ok(out)
    }
    fn conditional<'a>(&mut self, s: &mut Frame<'a>, v: &ast::ExprIfExp) -> Result<Value<'a>> {
        let flag = self.condition(s, &v.test)?;
        if let Some(x) = flag.known {
            return self.expr(s, if x != 0 { &v.body } else { &v.orelse });
        }
        let no = self.jump(Code::BRANCH_ZERO, flag.base);
        let yes = self.expr(s, &v.body)?;
        let result = self.duplicate(&yes, false)?;
        let end = self.jump(Code::JUMP, 0);
        self.patch(no);
        let other = self.expr(s, &v.orelse)?;
        self.assign(&result, &other)?;
        self.patch(end);
        Ok(result)
    }
    fn reference<'a>(&mut self, s: &mut Frame<'a>, e: &Expr) -> Result<Value<'a>> {
        if let Some(key) = qualified(e) {
            let root = key.split('.').next().ok_or("missing symbol")?;
            let guarded = s
                .guarded
                .get(root)
                .filter(|_| matches!(s.locals.get(root), Some(Value::Number(_))));
            if s.defined.contains(root) || guarded.is_some() {
                // A short-circuited expression may skip this instruction.
                // A read never proves initialization for later expressions.
                if !s.defined.contains(root) {
                    if let Some(&flag) = guarded {
                        self.emit(Code::REQUIRE, flag, 0, 0);
                    }
                }
                let mut v = s.locals.get(root).ok_or("unknown variable")?.clone();
                for field in key.split('.').skip(1) {
                    let place = self.field_place(v, field)?;
                    v = self.read(&place)?;
                }
                return Ok(v);
            }
            if s.effects.rebinds(root) {
                return Err(format!("{root} can be used before assignment"));
            }
            if let Some(&n) = s.integers.get(&key) {
                return Ok(Value::Number(self.int(n)));
            }
            if let Some(k) = s.module.constants.get(&key) {
                let (v, ty) = k.operand();
                let x = if ty == "f32" { f64::from(v as f32) } else { v };
                return Ok(Value::Number(self.literal(ty, x)));
            }
            let x = match warp(e) {
                Some("inf") => f64::INFINITY,
                Some("nan") => f64::NAN,
                _ => return Err(format!("unknown symbol {key}")),
            };
            return Ok(Value::Number(self.literal("f32", x)));
        }
        if let Expr::Attribute(a) = e {
            let value = self.expr(s, &a.value)?;
            let place = self.field_place(value, &a.attr)?;
            return self.read(&place);
        }
        Err("unresolved reference".into())
    }
    pub(super) fn expr<'a>(&mut self, s: &mut Frame<'a>, e: &Expr) -> Result<Value<'a>> {
        self.limit()?;
        let n = match e {
            Expr::Name(_) | Expr::Attribute(_) => return self.reference(s, e),
            Expr::Subscript(sub) => return self.access(s, sub),
            Expr::BoolOp(b) => self.boolean(s, b)?,
            Expr::IfExp(v) => return self.conditional(s, v),
            Expr::Constant(c) => match c.value {
                Constant::Int(_) => self.int(symbols::integer(e).ok_or("literal exceeds int32")?),
                Constant::Bool(x) => self.literal("bool", f64::from(x)),
                Constant::Float(x) => self.literal("f32", f64::from(x as f32)),
                _ => return Err("unsupported constant".into()),
            },
            Expr::UnaryOp(u) => {
                let x = self.expr(s, &u.operand)?.number()?;
                match u.op {
                    UnaryOp::Not
                        if x.shape == Shape::scalar("bool") || x.shape == Shape::scalar("i32") =>
                    {
                        self.unary(Code::NOT, x, "bool")
                    }
                    UnaryOp::USub if matches!(x.shape.ty, "i64" | "u64") => {
                        let zero = self.literal(x.shape.ty, 0.);
                        self.calc(Code::W_SUB, zero, x)?
                    }
                    UnaryOp::USub if x.shape.ty == "i32" => {
                        let zero = self.int(0);
                        self.calc(Code::I_SUB, zero, x)?
                    }
                    UnaryOp::USub if matches!(x.shape.ty, "f64" | "f32") => {
                        let out = self.alloc(x.shape);
                        for i in 0..x.shape.len() {
                            self.emit(Code::NEG, out.base + i, x.base + i, 0);
                        }
                        out
                    }
                    UnaryOp::Invert if x.shape.ty == "i32" => {
                        let all = self.int(-1);
                        self.calc(Code::I_XOR, all, x)?
                    }
                    _ => return Err("unsupported unary operation".into()),
                }
            }
            Expr::BinOp(v) => {
                let x = self.expr(s, &v.left)?.number()?;
                let y = self.expr(s, &v.right)?.number()?;
                self.binary(v.op, x, y)?
            }
            Expr::Compare(v) if !v.ops.is_empty() && v.ops.len() == v.comparators.len() => {
                let mut left = self.expr(s, &v.left)?.number()?;
                if v.ops.len() == 1 {
                    let right = self.expr(s, &v.comparators[0])?.number()?;
                    self.compare(v.ops[0], left, right)?
                } else {
                    // Each intermediate operand is evaluated once and an
                    // earlier false comparison protects a later subscript.
                    let result = self.scalar("bool");
                    let mut exits = vec![];
                    for (i, (op, operand)) in v.ops.iter().zip(&v.comparators).enumerate() {
                        let right = self.expr(s, operand)?.number()?;
                        let flag = self.compare(*op, left, right)?;
                        self.copy(result, flag)?;
                        if i + 1 < v.ops.len() {
                            exits.push(self.jump(Code::BRANCH_ZERO, result.base));
                        }
                        left = right;
                    }
                    for pc in exits {
                        self.patch(pc);
                    }
                    result
                }
            }
            Expr::Tuple(t) => {
                let mut items = vec![];
                for e in &t.elts {
                    items.push(self.expr(s, e)?);
                }
                return Ok(Value::Tuple(items));
            }
            Expr::Call(_) if is_tid(e) => return self.coordinates(),
            Expr::Call(c) => return self.call(s, c),
            _ => return Err("unsupported checked expression".into()),
        };
        Ok(Value::Number(n))
    }
}
