// SPDX-License-Identifier: AGPL-3.0-only
//! Forward-only intrinsic replacements. Never compile foreign snippets.
//! The only recognized host branches are typed identities and integer
//! or boolean literals. In particular, an empty host barrier is NOT an identity.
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

pub(super) fn lower(
    f: &ast::StmtFunctionDef,
    d: &ast::ExprCall,
    inputs: &[(String, Ty)],
    alias: Option<Ty>,
    types: &Aliases,
) -> Result<(String, Ty)> {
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
    let value = host_return(source).ok_or(&unsupported)?;
    let ty = dtype(f.returns.as_deref().ok_or(&unsupported)?, alias, types)?;
    if inputs.is_empty() && ty == "bool" && matches!(value, "true" | "false") {
        return Ok((value.to_owned(), ty));
    }
    if inputs.is_empty() && ty == "i32" {
        if let Ok(n) = value.parse::<i32>() {
            if n.to_string() == value {
                return Ok((format!("{n}i32"), ty));
            }
        }
    }
    for (i, (_, t)) in inputs.iter().enumerate() {
        if value == f.args.args[i].def.arg.as_str() && ty == *t && vector(ty).is_none() {
            let mut code = String::new();
            for (index, (arg, _)) in inputs.iter().enumerate() {
                code.push_str(&format!("let intrinsic_{index}={arg};"));
            }
            return Ok((format!("{{{code}intrinsic_{i}}}"), ty));
        }
    }
    Err(unsupported)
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
