// SPDX-License-Identifier: AGPL-3.0-only
//! Symmetric 3x3 eigendecomposition in ordinary checked scalar instructions.
use super::*;
use Code::*;

impl Builder {
    pub(super) fn matrix<'a>(&mut self, op: &str, input: Number) -> Result<Value<'a>> {
        let Shape { ty, rows, cols } = input.shape;
        if rows <= 1 || cols <= 1 {
            return Err("expected a matrix".into());
        }
        if op == "transpose" {
            let out = self.alloc(Shape {
                ty,
                rows: cols,
                cols: rows,
            });
            for i in 0..rows {
                for j in 0..cols {
                    self.copy(out.component(j * rows + i), input.component(i * cols + j))?;
                }
            }
            return Ok(Value::Number(out));
        }
        if (rows, cols, ty) != (3, 3, "f64") {
            return Err("checked eig3 expects a symmetric mat33d".into());
        }
        let matrix = self.alloc(input.shape);
        self.copy(matrix, input)?;
        let vectors = self.alloc(input.shape);
        let zero = self.literal(ty, 0.);
        let one = self.literal(ty, 1.);
        for i in 0..9 {
            self.copy(vectors.component(i), if i % 4 == 0 { one } else { zero })?;
        }
        // Cyclic Jacobi. Rotate columns of the orthogonal basis in the
        // same order as the similarity transforms of the input matrix.
        let rounds = self.int(10);
        let step = self.int(1);
        let head = self.instructions.len() as u32;
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let a = matrix.component(4 * p);
            let d = matrix.component(4 * q);
            let b = matrix.component(3 * p + q);
            let nonzero = self.calc(NE, b, zero)?;
            let skip = self.jump(BRANCH_ZERO, nonzero.base);
            // Scaling the diagonal difference by one half before
            // subtracting prevents overflow for opposite signs.
            let half = self.literal(ty, 0.5);
            let lo = self.calc(MUL, a, half)?;
            let hi = self.calc(MUL, d, half)?;
            let diff = self.calc(SUB, hi, lo)?;
            let abs_diff = self.unary(ABS, diff, ty);
            let abs_b = self.unary(ABS, b, ty);
            let scale = self.calc(MAX, abs_diff, abs_b)?;
            let x = self.calc(DIV, abs_diff, scale)?;
            let y = self.calc(DIV, b, scale)?;
            let xx = self.calc(MUL, x, x)?;
            let yy = self.calc(MUL, y, y)?;
            let sum = self.calc(ADD, xx, yy)?;
            let norm = self.unary(SQRT, sum, ty);
            let denom = self.calc(ADD, x, norm)?;
            let t = self.calc(DIV, y, denom)?;
            let negative = self.calc(LT, diff, zero)?;
            let positive = self.jump(BRANCH_ZERO, negative.base);
            self.emit(NEG, t.base, t.base, 0);
            self.patch(positive);
            let tt = self.calc(MUL, t, t)?;
            let square = self.calc(ADD, one, tt)?;
            let length = self.unary(SQRT, square, ty);
            let cos = self.calc(DIV, one, length)?;
            let sin = self.calc(MUL, t, cos)?;
            let delta = self.calc(MUL, t, b)?;
            self.emit(SUB, a.base, a.base, delta.base);
            self.emit(ADD, d.base, d.base, delta.base);
            self.copy(b, zero)?;
            self.copy(matrix.component(3 * q + p), zero)?;
            for row in 0..3 {
                self.rotate_pair(
                    vectors.component(3 * row + p),
                    vectors.component(3 * row + q),
                    cos,
                    sin,
                )?;
                if row != p && row != q {
                    let l = matrix.component(3 * row + p);
                    let r = matrix.component(3 * row + q);
                    self.rotate_pair(l, r, cos, sin)?;
                    self.copy(matrix.component(3 * p + row), l)?;
                    self.copy(matrix.component(3 * q + row), r)?;
                }
            }
            self.patch(skip);
        }
        self.emit(I_SUB, rounds.base, rounds.base, step.base);
        let done = self.jump(BRANCH_ZERO, rounds.base);
        self.emit(JUMP, head, 0, 0);
        self.patch(done);
        let spectrum = self.alloc(Shape::vector(ty, 3));
        for i in 0..3 {
            self.copy(spectrum.component(i), matrix.component(4 * i))?;
        }
        Ok(Value::Tuple(vec![
            Value::Number(vectors),
            Value::Number(spectrum),
        ]))
    }

    fn rotate_pair(&mut self, x: Number, y: Number, c: Number, s: Number) -> Result<()> {
        let cx = self.calc(MUL, c, x)?;
        let sy = self.calc(MUL, s, y)?;
        let sx = self.calc(MUL, s, x)?;
        let cy = self.calc(MUL, c, y)?;
        self.emit(SUB, x.base, cx.base, sy.base);
        self.emit(ADD, y.base, sx.base, cy.base);
        Ok(())
    }
}
