// SPDX-License-Identifier: AGPL-3.0-only
//! Build an immutable registry. Kernel identity includes its full translation,
//! so a stale module or a second file with the same name cannot misdispatch.
#![forbid(unsafe_code)]
#[cfg(not(feature = "python"))]
fn main() {}

#[cfg(feature = "python")]
fn main() {
    use std::{collections::BTreeMap, env, fmt::Write, fs, path::PathBuf};
    println!("cargo:rerun-if-env-changed=WARP_SOURCES");
    println!("cargo:rerun-if-env-changed=WARP_FLOAT");
    println!("cargo:rerun-if-env-changed=WARP_ORDERED");
    println!("cargo:rerun-if-env-changed=WARP_IMPORT_ROOTS");
    let mut kernels = BTreeMap::new();
    let mut skipped = 0;
    if let Some(path) = env::var_os("WARP_SOURCES") {
        let translation_start = std::time::Instant::now();
        for path in env::split_paths(&path) {
            println!("cargo:rerun-if-changed={}", path.display());
            for path in warp_import::sources(&path).expect("reading kernel sources") {
                let text = fs::read_to_string(&path).expect("reading Warp source");
                if !text.contains("kernel") {
                    continue;
                }
                let entries = warp_import::audit_configured(
                    &path,
                    &text,
                    env::var("WARP_FLOAT").ok().as_deref(),
                    env::var("WARP_IMPORT_ROOTS").ok().as_deref(),
                    env::var("WARP_ORDERED").ok().as_deref(),
                )
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                for dep in entries.dependencies {
                    println!("cargo:rerun-if-changed={}", dep.path.display());
                }
                for finding in entries.findings {
                    match finding.result {
                        Ok(t) => {
                            kernels.insert(t.rust.clone(), t);
                        }
                        Err(_) => skipped += 1,
                    }
                }
            }
        }
        assert!(
            !kernels.is_empty(),
            "no supported kernels, run warp-import audit on your source"
        );
        println!(
            "cargo:warning=Source discovery and translation {:.6} s",
            translation_start.elapsed().as_secs_f64()
        );
        println!("cargo:warning=Compiling {} distinct kernels, {skipped} unsupported definitions will raise on launch",kernels.len());
    }
    let mut functions = String::new();
    let mut registry = String::new();
    let mut stamps = String::new();
    let mut ordered = String::new();
    let mut empty = String::new();
    let mut dispatch = String::new();
    let mut parameters = String::new();
    let mut tiles = String::new();
    for (id, (code, kernel)) in kernels.iter().enumerate() {
        writeln!(functions, "mod k{id} {{ {code} }}").unwrap();
        writeln!(registry, "{code:?} => Some({id}),").unwrap();
        writeln!(
            stamps,
            "{id}=>Some({:?}),",
            warp_import::translation_id(code)
        )
        .unwrap();
        if kernel.ordered {
            writeln!(ordered, "{id}=>\"ordered\",").unwrap();
        }
        if let Some(key) = &kernel.requires_empty {
            writeln!(empty, "{id}=>Some({key:?}),").unwrap();
        }
        let rank = kernel.rank;
        let count = kernel.arity;
        if let Some(param) = kernel.tile_width {
            writeln!(tiles, "{id}=>Some({param}),").unwrap();
        }
        let outputs: Vec<_> = kernel
            .arguments
            .iter()
            .enumerate()
            .filter_map(|(i, a)| a.writable.then_some(i))
            .collect();
        writeln!(
            dispatch,
            "{id} => {{ validate_call(args, dims, {rank}, {count})?;"
        )
        .unwrap();
        for a in &kernel.arguments {
            if a.field.is_none() {
                writeln!(parameters, "({id},{:?})=>Some({}),", a.name, a.position).unwrap();
            }
        }
        let mut fields = String::new();
        let mut structured = false;
        for a in &kernel.arguments {
            let pos = a.position;
            if let Some(field) = &a.field {
                structured = true;
                write!(fields, "args[{pos}]").unwrap();
                for member in field.split('.') {
                    write!(fields, ".getattr({member:?})?").unwrap();
                }
                fields.push(',');
            } else {
                write!(fields, "args[{pos}].clone(),").unwrap();
            }
        }
        if structured {
            writeln!(dispatch, "let args=&[{fields}];").unwrap();
        }
        writeln!(dispatch, "let args=snapshot_aliases(args,&{outputs:?})?;").unwrap();
        if let Some(index) = kernel.generic {
            let mut flat = None;
            for (i, a) in kernel.arguments.iter().enumerate() {
                if a.position == index {
                    flat = Some(i);
                    break;
                }
            }
            let pos = flat.unwrap();
            writeln!(dispatch,"let use_f32=args[{pos}].extract::<PyRef<'_,Array>>()?.dtype_name==\"float32\"; if use_f32 {{").unwrap();
        }
        for kernel in kernel
            .float32
            .iter()
            .map(Box::as_ref)
            .chain(std::iter::once(kernel))
        {
            let mut args = String::new();
            let mut exports = String::new();
            let mut release = String::new();
            for (i, a) in kernel.arguments.iter().enumerate() {
                let ty = a.ty;
                if a.array {
                    let (borrow, reference) = if a.writable {
                        if a.field.is_some() {
                            writeln!(exports, "a{i}.export_view(args[{i}].py())?;").unwrap();
                        }
                        ("data_mut", "&mut")
                    } else {
                        ("data", "&")
                    };
                    writeln!(release, "drop(storage{i});").unwrap();
                    let variant = ty.to_ascii_uppercase();
                    let expected = if a.uniform {
                        "&[1]"
                    } else if matches!(a.layout, warp_import::Layout::Shaped { .. }) {
                        "&[]"
                    } else if a.layout != warp_import::Layout::Direct {
                        "&[0]"
                    } else {
                        "dims"
                    };
                    let lanes = a.width;
                    let mutable = if a.writable { "mut" } else { "" };
                    writeln!(dispatch,"let a{i}: PyRef<'_,Array> = args[{i}].extract()?;
                    a{i}.check({expected})?;
                    if width(&a{i}.dtype_name)!={lanes} || {lanes}>1 && a{i}.dims.len()!=1 {{return Err(value_error(\"invalid vector layout for argument {i}\"));}}
                    let {mutable} storage{i}=a{i}.{borrow}()?;
                    let Storage::{variant}(arg{i})={reference} *storage{i} else {{return Err(value_error(\"argument {i} must be a {ty} array\"))}};").unwrap();
                } else {
                    writeln!(dispatch, "let arg{i}: {ty} = args[{i}].extract()?;").unwrap();
                }
                write!(args, ",arg{i}").unwrap();
            }
            let shape = if rank == 1 {
                "dims[0]".into()
            } else {
                format!("<[usize;{rank}]>::try_from(dims).unwrap()")
            };
            writeln!(
                dispatch,
                "k{id}::{}(device,{shape}{args}).map_err(value_error)?; {release} {exports} Ok(())",
                kernel.name
            )
            .unwrap();
            if kernel.generic.is_some() && kernel.float32.is_none() {
                dispatch.push_str("} else {");
            }
        }
        if kernel.generic.is_some() {
            dispatch.push('}');
        }
        dispatch.push_str("},");
    }
    let generated = format!(
        r#"{functions}
        #[allow(clippy::match_single_binding)]
        fn tile_param(id:usize)->Option<usize>{{match id {{ {tiles} _=>None }} }}
        #[allow(clippy::match_single_binding)]
        fn parameter_index(id:usize,name:&str)->Option<usize>{{
            match (id,name) {{ {parameters} _=>None }}
        }}
        #[allow(clippy::match_single_binding)]
        fn requires_empty(id:usize)->Option<&'static str> {{match id {{ {empty} _=>None }} }}
        #[allow(clippy::match_single_binding)]
        fn execution_mode(id:usize)->&'static str {{match id {{ {ordered} _=>"standard" }} }}
        #[allow(clippy::match_single_binding)]
        fn translation_stamp(id:usize)->Option<&'static str> {{match id {{ {stamps} _=>None }} }}
        #[allow(clippy::match_single_binding)]
        fn compiled_id(rust:&str)->Option<usize> {{match rust {{ {registry} _=>None }} }}
        #[allow(unused_variables,clippy::match_single_binding)]
        fn dispatch(id:usize, device:&Device,dims:&[usize],args:&[Bound<'_,PyAny>])->PyResult<()> {{
            match id {{ {dispatch} _=>Err(value_error("unknown kernel")) }}
        }}
    "#
    );
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("kernels.rs"),
        generated,
    )
    .unwrap();
}
