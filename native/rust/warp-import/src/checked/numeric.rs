// SPDX-License-Identifier: AGPL-3.0-only
//! Scalar instructions and lane-wise expansion of fixed-size arithmetic.
use super::*;
use ast::{CmpOp, Operator};
fn folded(op: Code, x: i32, y: i32) -> Option<i32> {
    use Code::*;
    match op {
        I_ADD => x.checked_add(y),
        I_SUB => x.checked_sub(y),
        I_MUL => x.checked_mul(y),
        I_DIV => x.checked_div(y),
        I_MOD => x.checked_rem(y),
        I_AND => Some(x & y),
        I_OR => Some(x | y),
        I_XOR => Some(x ^ y),
        EQ => Some(i32::from(x == y)),
        NE => Some(i32::from(x != y)),
        LT => Some(i32::from(x < y)),
        LE => Some(i32::from(x <= y)),
        GT => Some(i32::from(x > y)),
        GE => Some(i32::from(x >= y)),
        _ => None,
    }
}
fn operator(op: Operator, ty: Ty) -> Result<Code> {
    use Operator::*;
    Ok(match (op, ty) {
        (Add, "i64" | "u64") => Code::W_ADD,
        (Sub, "i64" | "u64") => Code::W_SUB,
        (Mult, "i64" | "u64") => Code::W_MUL,
        (BitAnd, "i64" | "u64") => Code::W_AND,
        (BitOr, "i64" | "u64") => Code::W_OR,
        (BitXor, "i64" | "u64") => Code::W_XOR,
        (LShift, "i64" | "u64") => Code::W_SHL,
        (RShift, "i64") => Code::W_SHR,
        (RShift, "u64") => Code::W_UNSIGNED_SHR,
        (Add, "i32") => Code::I_ADD,
        (Sub, "i32") => Code::I_SUB,
        (Mult, "i32") => Code::I_MUL,
        (Div | FloorDiv, "i32") => Code::I_DIV,
        (Mod, "i32") => Code::I_MOD,
        (BitAnd, "i32") => Code::I_AND,
        (BitOr, "i32") => Code::I_OR,
        (BitXor, "i32") => Code::I_XOR,
        (LShift, "i32") => Code::I_SHL,
        (RShift, "i32") => Code::I_SHR,
        (BitAnd, "u32") => Code::U_AND,
        (BitOr, "u32") => Code::U_OR,
        (BitXor, "u32") => Code::U_XOR,
        (LShift, "u32") => Code::U_SHL,
        (RShift, "u32") => Code::U_SHR,
        (Add, "f64" | "f32") => Code::ADD,
        (Sub, "f64" | "f32") => Code::SUB,
        (Mult, "f64" | "f32") => Code::MUL,
        (Div, "f64" | "f32") => Code::DIV,
        (Pow, "f32") => Code::POW32,
        (Pow, "f64") => Code::POW,
        _ => return Err(format!("unsupported {ty} arithmetic {op:?}")),
    })
}
impl Builder {
    pub(super) fn unary(&mut self, op: Code, x: Number, ty: Ty) -> Number {
        let mut out = self.scalar(ty);
        self.emit(op, out.base, x.base, 0);
        if let Some(i) = x.known {
            out.known = match op {
                Code::NOT => Some(i32::from(i == 0)),
                Code::INT => Some(i),
                _ => None,
            };
        }
        if ty == "f32" && op != Code::FLOAT {
            self.emit(Code::FLOAT, out.base, out.base, 0);
        }
        out
    }
    pub(super) fn cast(&mut self, ty: Ty, v: Number) -> Result<Number> {
        let v = v.scalar()?;
        if ty == v.shape.ty {
            return Ok(v);
        }
        if matches!(v.shape.ty, "i64" | "u64") {
            let op = match ty {
                "u64" | "i64" => Code::MOV,
                "i32" => Code::W_TO_INT,
                "u32" => Code::W_TO_UINT,
                "f64" if v.shape.ty == "i64" => Code::W_TO_DOUBLE,
                "f64" => Code::W_UNSIGNED_TO_DOUBLE,
                "bool" => {
                    let zero = self.literal(v.shape.ty, 0.);
                    return self.calc(Code::NE, v, zero);
                }
                _ => return Err(format!("unsupported wide integer conversion to {ty}")),
            };
            return Ok(self.unary(op, v, ty));
        }
        let op = match ty {
            "u64" | "i64" if matches!(v.shape.ty, "i32" | "u32" | "i16" | "u16" | "u8" | "bool") => Code::W_FROM_INT,
            "f32" => Code::FLOAT,
            "f64" => Code::MOV,
            "i32" if v.shape.ty == "u32" => Code::U_TO_INT,
            "i32" => Code::INT,
            "u32" if matches!(v.shape.ty, "i32" | "i16" | "u16" | "u8" | "bool") => Code::U_CAST,
            "u8" => Code::BYTE,
            "u16" => Code::USHORT,
            "i16" => Code::SHORT,
            "bool" => {
                let test = self.unary(Code::NOT, v, "bool");
                return Ok(self.unary(Code::NOT, test, "bool"));
            }
            _ => return Err(format!("unsupported conversion to {ty}")),
        };
        Ok(self.unary(op, v, ty))
    }
    pub(super) fn calc(&mut self, op: Code, x: Number, y: Number) -> Result<Number> {
        let (x, y) = (x.scalar()?, y.scalar()?);
        if x.shape.ty != y.shape.ty {
            return Err(format!(
                "incompatible {} and {} operands for {op:?}",
                x.shape.ty, y.shape.ty
            ));
        }
        if matches!(x.shape.ty, "i64" | "u64") {
            use Code::*;
            let lt = if x.shape.ty == "i64" { W_LT } else { W_UNSIGNED_LT };
            let (inst, left, right, invert) = match op {
                EQ | NE => (W_EQ, x, y, op == NE),
                LT | GE => (lt, x, y, op == GE),
                GT | LE => (lt, y, x, op == LE),
                W_ADD | W_SUB | W_MUL | W_AND | W_OR | W_XOR | W_SHL | W_SHR | W_UNSIGNED_SHR => {
                    let out = self.scalar(x.shape.ty);
                    self.emit(op, out.base, x.base, y.base);
                    return Ok(out);
                }
                _ => return Err(format!("unsupported wide integer operation {op:?}")),
            };
            let out = self.scalar("bool");
            self.emit(inst, out.base, left.base, right.base);
            return Ok(if invert { self.unary(NOT, out, "bool") } else { out });
        }
        let ty = match op {
            Code::EQ | Code::NE | Code::LT | Code::LE | Code::GT | Code::GE => "bool",
            _ => x.shape.ty,
        };
        let mut out = self.scalar(ty);
        self.emit(op, out.base, x.base, y.base);
        if ty == "f32" {
            self.emit(Code::FLOAT, out.base, out.base, 0);
        }
        if let (Some(a), Some(b)) = (x.known, y.known) {
            out.known = folded(op, a, b);
        }
        Ok(out)
    }
    pub(super) fn compare(&mut self, op: CmpOp, x: Number, y: Number) -> Result<Number> {
        let code = match op {
            CmpOp::Eq => Code::EQ,
            CmpOp::NotEq => Code::NE,
            CmpOp::Lt => Code::LT,
            CmpOp::LtE => Code::LE,
            CmpOp::Gt => Code::GT,
            CmpOp::GtE => Code::GE,
            _ => return Err("unsupported comparison".into()),
        };
        // Widen the already rounded fp32 value. Comparisons have no
        // floating result and do not change either operand's storage type.
        if x.shape.len() == 1 && y.shape.len() == 1
            && matches!((x.shape.ty, y.shape.ty), ("f32", "f64") | ("f64", "f32"))
        {
            let left = self.cast("f64", x)?;
            let right = self.cast("f64", y)?;
            return self.calc(code, left, right);
        }
        if x.shape != y.shape {
            return Err(format!(
                "incompatible comparison {:?} vs {:?}",
                x.shape, y.shape
            ));
        }
        if x.shape.len() == 1 {
            return self.calc(code, x, y);
        }
        if !matches!(code, Code::EQ | Code::NE) {
            return Err("expected equality between vectors".into());
        }
        let mut eq = self.calc(Code::EQ, x.component(0), y.component(0))?;
        for i in 1..x.shape.len() {
            let test = self.calc(Code::EQ, x.component(i), y.component(i))?;
            eq = self.calc(Code::I_AND, eq, test)?;
        }
        if code == Code::NE {
            return Ok(self.unary(Code::NOT, eq, "bool"));
        }
        Ok(eq)
    }
    pub(super) fn binary(&mut self, op: Operator, x: Number, y: Number) -> Result<Number> {
        if x.shape.ty != y.shape.ty {
            return Err(format!(
                "incompatible arithmetic {:?} vs {:?}",
                x.shape, y.shape
            ));
        }
        let code = operator(op, x.shape.ty)?;
        if x.shape.len() == 1 && y.shape.len() == 1 {
            return self.calc(code, x, y);
        }
        if code == Code::MUL && x.shape.cols > 1 && y.shape.len() > 1 {
            if x.shape.cols != y.shape.rows {
                return Err("matrix shape mismatch".into());
            }
            return self.product(x, y, x.shape.rows, y.shape.cols, x.shape.cols);
        }
        let shape = if y.shape.len() == 1 && matches!(op, Operator::Mult | Operator::Div) {
            x.shape
        } else if x.shape.len() == 1 && op == Operator::Mult {
            y.shape
        } else if x.shape == y.shape && matches!(op, Operator::Add | Operator::Sub) {
            x.shape
        } else {
            return Err(format!("unsupported vector operands for {op:?}"));
        };
        let out = self.alloc(shape);
        for i in 0..shape.len() {
            let a = x.component(i % x.shape.len());
            let b = y.component(i % y.shape.len());
            let v = self.calc(code, a, b)?;
            self.copy(out.component(i), v)?;
        }
        Ok(out)
    }
    fn product(
        &mut self,
        x: Number,
        y: Number,
        rows: u32,
        cols: u32,
        inner: u32,
    ) -> Result<Number> {
        let ty = x.shape.ty;
        if !matches!(ty, "f64" | "f32")
            || ty != y.shape.ty
            || rows.checked_mul(cols).is_none_or(|n| n > 255)
            || rows * inner != x.shape.len()
            || cols * inner != y.shape.len()
        {
            return Err("incompatible product dimensions".into());
        }
        let out = self.alloc(Shape { ty, rows, cols });
        for i in 0..rows {
            for j in 0..cols {
                let mut sum = self.calc(Code::MUL, x.component(i * inner), y.component(j))?;
                for k in 1..inner {
                    let term = self.calc(
                        Code::MUL,
                        x.component(i * inner + k),
                        y.component(k * cols + j),
                    )?;
                    sum = self.calc(Code::ADD, sum, term)?;
                }
                self.copy(out.component(i * cols + j), sum)?;
            }
        }
        Ok(out)
    }
    pub(super) fn vector_op(&mut self, name: &str, x: Number, y: Number) -> Result<Number> {
        if x.shape != y.shape || x.shape.cols != 1 || !matches!(x.shape.ty, "f64" | "f32") {
            return Err("expected matching floating-point vectors".into());
        }
        let n = x.shape.rows;
        match name {
            "dot" if n > 1 => self.product(x, y, 1, 1, n),
            "outer" if (2..=4).contains(&n) => self.product(x, y, n, n, 1),
            "cross" if n == 3 => {
                let out = self.alloc(x.shape);
                for i in 0..3 {
                    let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                    let a = self.calc(Code::MUL, x.component(j), y.component(k))?;
                    let b = self.calc(Code::MUL, x.component(k), y.component(j))?;
                    let v = self.calc(Code::SUB, a, b)?;
                    self.copy(out.component(i), v)?;
                }
                Ok(out)
            }
            _ => Err(format!("unsupported vector operation {name}")),
        }
    }
}
