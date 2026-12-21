// SPDX-License-Identifier: AGPL-3.0-only
//! Recognize a single partial dot in the typed kernel AST. Do not use
//! source names or infer the accumulation order from the output shape.
use proc_macro2::{Ident, TokenStream};
use quote::quote;
use syn::{BinOp, Block, Expr, FnArg, Lit, Pat, Signature, Stmt, Type};

fn bare(mut e: &Expr) -> &Expr {
    while let Expr::Paren(p) = e {
        e = &p.expr;
    }
    e
}

fn var(e: &Expr) -> Option<&Ident> {
    let Expr::Path(p) = bare(e) else { return None };
    if p.qself.is_some() {
        return None;
    }
    p.path.get_ident()
}

fn cast<'a>(e: &'a Expr, ty: &str) -> Option<&'a Expr> {
    let Expr::Cast(c) = bare(e) else { return None };
    if matches!(c.ty.as_ref(), Type::Path(t) if t.path.is_ident(ty)) {
        Some(bare(&c.expr))
    } else {
        None
    }
}

fn local(s: &Stmt) -> Option<(&Ident, &Expr)> {
    let Stmt::Local(local) = s else { return None };
    let Pat::Ident(p) = &local.pat else {
        return None;
    };
    let init = local.init.as_ref()?;
    if p.by_ref.is_some() || p.subpat.is_some() || init.diverge.is_some() {
        return None;
    }
    Some((&p.ident, bare(&init.expr)))
}

fn store(s: &Stmt) -> Option<(&Expr, &Expr)> {
    let Stmt::Expr(Expr::Assign(a), _) = s else {
        return None;
    };
    Some((bare(&a.left), bare(&a.right)))
}

fn zero(e: &Expr, ty: &str) -> bool {
    let Expr::Lit(l) = bare(e) else { return false };
    match &l.lit {
        Lit::Float(f) => f.suffix() == ty && matches!(f.base10_parse::<f64>(), Ok(0.)),
        Lit::Int(i) => i.suffix() == ty && i.base10_digits() == "0",
        _ => false,
    }
}

fn indexed(e: &Expr) -> Option<(&Ident, &Expr)> {
    let Expr::Index(i) = bare(e) else { return None };
    Some((var(&i.expr)?, cast(&i.index, "usize")?))
}

// A two-dimensional access must be exactly row * pitch + column.
fn matrix<'a>(e: &'a Expr, row: &Ident, col: &Ident) -> Option<(&'a Ident, &'a Ident)> {
    let (buffer, Expr::Binary(add)) = indexed(e)? else {
        return None;
    };
    let Expr::Binary(mul) = bare(&add.left) else {
        return None;
    };
    if !matches!(add.op, BinOp::Add(_))
        || !matches!(mul.op, BinOp::Mul(_))
        || var(&add.right)? != col
        || var(&mul.left)? != row
    {
        return None;
    }
    Some((buffer, var(&mul.right)?))
}

#[derive(Clone, Copy)]
enum Operand {
    Input,
    Output,
    Integer,
}

fn slot(sig: &Signature, id: &Ident, expect: Operand) -> Option<usize> {
    for (i, arg) in sig.inputs.iter().enumerate().skip(2) {
        let FnArg::Typed(p) = arg else { return None };
        let Pat::Ident(name) = &*p.pat else {
            return None;
        };
        if &name.ident != id {
            continue;
        }
        let compatible = match (p.ty.as_ref(), expect) {
            (Type::Path(t), Operand::Integer) => t.path.is_ident("i32"),
            (Type::Reference(r), Operand::Input | Operand::Output) => {
                let Type::Slice(s) = r.elem.as_ref() else {
                    return None;
                };
                r.mutability.is_some() == matches!(expect, Operand::Output)
                    && matches!(s.elem.as_ref(),Type::Path(t) if t.path.is_ident("f64"))
            }
            _ => false,
        };
        return compatible.then_some(i - 2);
    }
    None
}

pub(super) struct Plan {
    buffers: [Ident; 3],
    matrix: usize,
    vector: usize,
    output: usize,
    pitch: usize,
    width: usize,
    count: usize,
    stride: usize,
}

impl Plan {
    pub(super) fn recognize(sig: &Signature, body: &Block) -> Option<Self> {
        let [first, second, a, b, init, start, repeat, end] = body.stmts.as_slice() else {
            return None;
        };
        if quote!(#body).to_string().contains('#') {
            return None;
        }
        let (row, rhs) = local(first)?;
        let row_index = var(cast(rhs, "i32")?)?;
        let (lane, rhs) = local(second)?;
        let lane_index = var(cast(rhs, "i32")?)?;
        let mut left = local(a)?;
        let mut right = local(b)?;
        if zero(left.1, "f64") {
            std::mem::swap(&mut left, &mut right);
        }
        let ((cursor, ix), (sum, value)) = (left, right);
        if !zero(ix, "i32") || !zero(value, "f64") {
            return None;
        }
        let locals = [row, lane, cursor, sum];
        for (i, id) in locals.iter().enumerate() {
            if locals[..i].contains(id) {
                return None;
            }
        }
        for (i, input) in sig.inputs.iter().enumerate() {
            let FnArg::Typed(arg) = input else {
                return None;
            };
            let Pat::Ident(p) = arg.pat.as_ref() else {
                return None;
            };
            if locals.contains(&&p.ident)
                || i == 0 && &p.ident != row_index
                || i == 1 && &p.ident != lane_index
            {
                return None;
            }
        }
        let (acc, x) = store(init)?;
        let (pos, origin) = store(start)?;
        if var(acc)? != sum || !zero(x, "f64") || var(pos)? != cursor || var(origin)? != lane {
            return None;
        }
        let Stmt::Expr(Expr::While(w), _) = repeat else {
            return None;
        };
        let Expr::Binary(test) = bare(&w.cond) else {
            return None;
        };
        if !matches!(test.op, BinOp::Lt(_)) || var(&test.left)? != cursor {
            return None;
        }
        let [accumulate, Stmt::Expr(Expr::Binary(next), _)] = w.body.stmts.as_slice() else {
            return None;
        };
        if !matches!(next.op, BinOp::AddAssign(_)) || var(&next.left)? != cursor {
            return None;
        }
        let (target, Expr::Binary(add)) = store(accumulate)? else {
            return None;
        };
        if var(target)? != sum || !matches!(add.op, BinOp::Add(_)) || var(&add.left)? != sum {
            return None;
        }
        let Expr::Binary(product) = bare(&add.right) else {
            return None;
        };
        if !matches!(product.op, BinOp::Mul(_)) {
            return None;
        }
        let (input, pitch) = matrix(&product.left, row, cursor)?;
        let (vector, index) = indexed(&product.right)?;
        let (target, result) = store(end)?;
        let (output, width) = matrix(target, row, lane)?;
        if var(index)? != cursor || var(result)? != sum {
            return None;
        }
        Some(Self {
            buffers: [input.clone(), vector.clone(), output.clone()],
            matrix: slot(sig, input, Operand::Input)?,
            vector: slot(sig, vector, Operand::Input)?,
            output: slot(sig, output, Operand::Output)?,
            pitch: slot(sig, pitch, Operand::Integer)?,
            width: slot(sig, width, Operand::Integer)?,
            count: slot(sig, var(&test.right)?, Operand::Integer)?,
            stride: slot(sig, var(&next.right)?, Operand::Integer)?,
        })
    }
    pub(super) fn validate(&self, args: &[TokenStream]) -> TokenStream {
        let [a, b, c] = &self.buffers;
        let (pitch, width) = (&args[self.pitch], &args[self.width]);
        let (count, stride) = (&args[self.count], &args[self.stride]);
        quote! {
            ::gpu_execution::reduction::check_striped_dots(
                [#a.len(), #b.len(), #c.len()], __gpu_shape, [#pitch,#width], #count,#stride
            )?;
        }
    }
    pub(super) fn render(&self, host: &[Ident], fallback: &TokenStream) -> TokenStream {
        let (a, b, c) = (&host[self.matrix], &host[self.vector], &host[self.output]);
        let (pitch, width) = (&host[self.pitch], &host[self.width]);
        let (count, stride) = (&host[self.count], &host[self.stride]);
        quote! {
            if ::gpu_execution::reduction::try_striped_dots(#a,#b,#c,__gpu_shape,[#pitch,#width],#count,#stride) {
                ::gpu_execution::checked::submitted_striped_dots();
            } else {
                #fallback
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use syn::ItemFn;
    const DOT: &str = r#"
        fn project(i:usize, j:usize, a:&[f64], x:&[f64], out:&mut [f64],
                   pitch:i32, stride:i32, n:i32) {
            let row=i as i32;
            let col=j as i32;
            let mut acc=0f64;
            let mut p=0i32;
            acc=0.0f64;
            p=col;
            while p<n {
                acc=acc+a[(row*pitch+p) as usize]*x[p as usize];
                p+=stride;
            }
            out[(row*stride+col) as usize]=acc;
        }
    "#;

    fn recognized(code: &str) -> bool {
        let f = syn::parse_str::<ItemFn>(code).unwrap();
        Plan::recognize(&f.sig, &f.block).is_some()
    }
    #[test]
    fn requires_the_exact_dot_and_lane_order() {
        assert!(recognized(DOT));
        for (from, to) in [
            ("p=col", "p=row"),
            ("row*pitch+p", "p*pitch+row"),
            ("*x[p", "*x[col"),
            ("*x[p", "+x[p"),
            ("acc=0.0", "acc=-0.0"),
            ("p<n", "p<=n"),
            ("p+=stride", "p-=stride"),
            ("row*stride+col", "row*stride+row"),
            ("p+=stride;", "acc=0f64;p+=stride;"),
            ("x:&[f64]", "x:&[f32]"),
            ("let mut p", "let mut col"),
        ] {
            let changed = DOT.replace(from, to);
            assert!(!recognized(&changed), "{to}");
        }
    }
}
