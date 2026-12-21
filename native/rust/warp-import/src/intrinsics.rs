// SPDX-License-Identifier: AGPL-3.0-only
//! Forward-only intrinsic replacements. Never compile foreign snippets.
//! The host grammar recognizes typed identities, sums of two floating
//! arguments and integer or boolean literals. An empty barrier is rejected.
use super::*;

pub(super) fn declaration(f: &ast::StmtFunctionDef) -> Option<&ast::ExprCall> {
    let [Expr::Call(d)] = f.decorator_list.as_slice() else {
        return None;
    };
    if warp(&d.func) != Some("func_native") {
        return None;
    }
    Some(d)
}

fn cuda_guard(line: &str) -> bool {
    if matches!(line, "#ifdef __CUDA_ARCH__" | "#if defined(__CUDA_ARCH__)") {
        return true;
    }
    if let Some(version) = line.strip_prefix("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= ") {
        return version.parse::<u32>().is_ok();
    }
    false
}
fn host_return(text: &str) -> Option<&str> {
    if text.contains(['\\', '\r']) || text.contains("/*") || text.contains("*/") {
        return None;
    }
    let mut cuda = false;
    let mut seen = false;
    let mut alternate = false;
    let mut closed = false;
    let mut result = None;
    for line in text.lines().map(str::trim) {
        match line {
            "" => continue,
            guard if cuda_guard(guard) && !seen && result.is_none() => {
                seen = true;
                cuda = true;
            }
            "#else" if cuda => {
                alternate = true;
                cuda = false;
            }
            "#endif" if seen && !closed => {
                closed = true;
                cuda = false;
            }
            l if l.starts_with("#pragma ") && cuda => continue,
            l if l.contains('#') => return None,
            _ if cuda => continue,
            _ if alternate && closed || result.is_some() => return None,
            l => result = Some(l.strip_prefix("return ")?.strip_suffix(';')?.trim()),
        }
    }
    if seen != closed {
        return None;
    }
    result
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Forward {
    Bool(bool),
    Integer(i32),
    Copy(usize),
    Sum(usize, usize),
    Reserve { paired: bool },
}
// Recognize a returned unit reservation in the portable host branch.
// Only the two forms below map to an isolated checked int32 counter.
// No native text is emitted, built or executed.
fn reservation(
    f: &ast::StmtFunctionDef,
    text: &str,
    alias: Option<Ty>,
    types: &Aliases,
) -> Option<Forward> {
    let args = &f.args.args;
    let array = &args.first()?.def;
    if parameter(array.annotation.as_deref()?, alias, types).ok()? != ("i32", 1) {
        return None;
    }
    let field = array.arg.as_str();
    if args.len() == 1 {
        return (host_return(text)? == format!("wp::atomic_add({field}.data, 1)"))
            .then_some(Forward::Reserve { paired: false });
    }
    let [_, flag] = args.as_slice() else {
        return None;
    };
    if dtype(flag.def.annotation.as_deref()?, alias, types).ok()? != "bool" {
        return None;
    }
    let (decl, body) = text.trim().split_once('\n')?;
    let (pointer, init) = decl.strip_prefix("int* ")?.split_once(" = ")?;
    if pointer.is_empty()
        || !pointer
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        || pointer.as_bytes()[0].is_ascii_digit()
        || pointer == field
        || pointer == flag.def.arg.as_str()
        || init != format!("{field}.data + ({} ? 0 : 1);", flag.def.arg)
    {
        return None;
    }
    (host_return(body)? == format!("wp::atomic_add({pointer}, 1)"))
        .then_some(Forward::Reserve { paired: true })
}

pub(super) fn classify(
    f: &ast::StmtFunctionDef,
    d: &ast::ExprCall,
    alias: Option<Ty>,
    types: &Aliases,
) -> Result<(Forward, Ty)> {
    let unsupported = format!(
        "native function {} requires a portable forward intrinsic",
        f.name
    );
    let [Expr::Constant(c)] = d.args.as_slice() else {
        return Err(unsupported);
    };
    let Constant::Str(source) = &c.value else {
        return Err(unsupported);
    };
    for kw in &d.keywords {
        if kw.arg.as_deref() != Some("adj_snippet") {
            return Err(unsupported);
        }
    }
    let ty = dtype(f.returns.as_deref().ok_or(&unsupported)?, alias, types)?;
    if ty == "i32" {
        if let Some(op) = reservation(f, source, alias, types) {
            return Ok((op, ty));
        }
    }
    let value = host_return(source).ok_or(&unsupported)?;
    let args = &f.args.args;
    if args.is_empty() && ty == "bool" && matches!(value, "true" | "false") {
        return Ok((Forward::Bool(value == "true"), ty));
    }
    if args.is_empty() && ty == "i32" {
        if let Ok(n) = value.parse::<i32>() {
            if n.to_string() == value {
                return Ok((Forward::Integer(n), ty));
            }
        }
    }
    let mut positions = HashMap::new();
    for (i, arg) in args.iter().enumerate() {
        let kind = dtype(
            arg.def.annotation.as_deref().ok_or(&unsupported)?,
            alias,
            types,
        )?;
        if kind == ty && vector(ty).is_none() {
            positions.insert(arg.def.arg.as_str(), i);
        }
    }
    if let Some(&i) = positions.get(value) {
        return Ok((Forward::Copy(i), ty));
    }
    // Only the exact two-argument floating return is accepted. Never
    // re-emit a foreign identifier or parse an arbitrary expression.
    if args.len() == 2 && matches!(ty, "f64" | "f32") {
        if let Some((left, right)) = value.split_once('+') {
            if let (Some(&a), Some(&b)) = (positions.get(left.trim()), positions.get(right.trim()))
            {
                return Ok((Forward::Sum(a, b), ty));
            }
        }
    }
    Err(unsupported)
}

pub(super) fn lower(
    f: &ast::StmtFunctionDef,
    d: &ast::ExprCall,
    inputs: &[(String, Ty)],
    alias: Option<Ty>,
    types: &Aliases,
) -> Result<(String, Ty)> {
    if inputs.len() != f.args.args.len() {
        return Err("invalid native intrinsic arity".into());
    }
    let (op, ty) = classify(f, d, alias, types)?;
    let mut code = String::new();
    for (index, (arg, _)) in inputs.iter().enumerate() {
        code.push_str(&format!("let intrinsic_{index}={arg};"));
    }
    Ok((
        match op {
            Forward::Reserve { .. } => {
                return Err("returned counter reservations require checked execution".into())
            }
            Forward::Bool(x) => x.to_string(),
            Forward::Integer(i) => format!("{i}i32"),
            Forward::Copy(i) => format!("{{{code}intrinsic_{i}}}"),
            Forward::Sum(a, b) => format!("{{{code}intrinsic_{a}+intrinsic_{b}}}"),
        },
        ty,
    ))
}

#[test]
fn host_grammar_rejects_side_effects_and_unmatched_directives() {
    assert_eq!(
        host_return("#ifdef __CUDA_ARCH__\nreturn 64;\n#else\nreturn 1;\n#endif"),
        Some("1")
    );
    assert_eq!(
        host_return("#ifdef __CUDA_ARCH__\nxxx\n#endif\nreturn v;"),
        Some("v")
    );
    for bad in [
        "#ifdef __CUDA_ARCH__\n#else\nreturn 1;",
        "return x;\ny++;",
        "#if SOMETHING\nreturn 1;\n#endif",
        "/*\nreturn 1;",
        "return x;\nreturn y;",
    ] {
        assert_eq!(host_return(bad), None);
    }
}
