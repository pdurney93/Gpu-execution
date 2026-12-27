// SPDX-License-Identifier: AGPL-3.0-only
//! Build an immutable registry. Kernel identity includes its full translation,
//! so a stale module or a second file with the same name cannot misdispatch.
#![forbid(unsafe_code)]
#[cfg(not(feature = "python"))]
fn main() {}

#[cfg(feature = "python")]
fn main() {
    use std::{collections::BTreeMap, env, fmt::Write, fs, path::PathBuf};
    // Content changes can retain the same timestamps after a source restore.
    println!("cargo:rerun-if-env-changed=GPU_EXECUTION_BUILD_KEY");
    println!("cargo:rerun-if-env-changed=WARP_SOURCES");
    println!("cargo:rerun-if-env-changed=WARP_CPU_REFERENCE_SUMS");
    println!("cargo:rustc-check-cfg=cfg(cpu_reference_sums)");
    let order = match env::var("WARP_CPU_REFERENCE_SUMS").as_deref() {
        Ok("0") | Err(env::VarError::NotPresent) => warp_import::SumOrder::Tree,
        Ok("1") => {
            assert!(
                !cfg!(any(feature = "vulkan", feature = "cuda", feature = "rocm")),
                "input-order sums require a CPU-only reference build"
            );
            println!("cargo:rustc-cfg=cpu_reference_sums");
            warp_import::SumOrder::Input
        }
        _ => panic!("WARP_CPU_REFERENCE_SUMS must be 0 or 1"),
    };
    println!("cargo:rerun-if-env-changed=WARP_STRICT");
    let strict = env::var("WARP_STRICT").as_deref() == Ok("1");
    println!("cargo:rerun-if-env-changed=WARP_GLOBALS");
    println!("cargo:rerun-if-env-changed=WARP_FLOAT");
    println!("cargo:rerun-if-env-changed=WARP_ORDERED");
    println!("cargo:rerun-if-env-changed=WARP_CHECKED");
    println!("cargo:rerun-if-env-changed=WARP_ONLY_KERNELS");
    println!("cargo:rerun-if-env-changed=WARP_IMPORT_ROOTS");
    // Cargo interprets each stdout line as a potential build directive.
    // Never let a source path or a parser diagnostic introduce another line.
    fn watch(path: &std::path::Path) {
        let text = path.to_str().expect("source paths must be UTF-8");
        assert!(!text.contains(['\r', '\n']), "line break in source path");
        println!("cargo:rerun-if-changed={text}");
    }
    let mut kernels = BTreeMap::new();
    let mut snapshots = BTreeMap::new();
    let mut skipped = 0;
    let mut unparsed = 0;
    let mut unselected = 0usize;
    // WARP_ONLY_KERNELS restricts code generation to named kernels while still
    // auditing every source file for helpers and types. Unselected kernels are
    // absent from the extension and raise on launch; there is no fallback.
    let only: Option<std::collections::HashSet<String>> =
        env::var_os("WARP_ONLY_KERNELS").map(|raw| {
            raw.to_string_lossy()
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect()
        });
    if let Some(path) = env::var_os("WARP_SOURCES") {
        let translation_start = std::time::Instant::now();
        for path in env::split_paths(&path) {
            watch(&path);
            for path in warp_import::sources(&path).expect("reading kernel sources") {
                watch(&path);
                let text = fs::read_to_string(&path).expect("reading Warp source");
                let primary_float = env::var("WARP_FLOAT").ok();
                let mut passes: Vec<Option<&str>> = vec![primary_float.as_deref()];
                if text.contains("WP_FLOAT") {
                    match primary_float.as_deref() {
                        Some("f64") => passes.push(Some("f32")),
                        Some("f32") => passes.push(Some("f64")),
                        _ => {
                            passes.push(Some("f32"));
                            passes.push(Some("f64"));
                        }
                    }
                }
                for (pass, wp_float) in passes.iter().enumerate() {
                    let entries = match warp_import::audit_selected(
                        &path,
                        &text,
                        *wp_float,
                        env::var("WARP_IMPORT_ROOTS").ok().as_deref(),
                        env::var("WARP_ORDERED").ok().as_deref(),
                        env::var("WARP_CHECKED").ok().as_deref(),
                        order,
                        only.as_ref(),
                    ) {
                        Ok(entries) => entries,
                        Err(reason) => {
                            if pass == 0 {
                                unparsed += 1;
                                let reason = reason.replace(['\r', '\n'], " ");
                                println!(
                                    "cargo:warning=skipping unparsed module {}: {reason}",
                                    path.display()
                                );
                            }
                            continue;
                        }
                    };
                    for key in entries.resolution.variables() {
                        println!("cargo:rerun-if-env-changed={key}");
                    }
                    for dep in &entries.dependencies {
                        watch(&dep.path);
                    }
                    if entries.findings.is_empty() && entries.overloads.is_empty() {
                        continue;
                    }
                    let linked = warp_import::link::Module::link(
                        entries,
                        pass == 0,
                        |finding| {
                            if only
                                .as_ref()
                                .is_some_and(|names| !names.contains(&finding.name))
                            {
                                unselected += usize::from(pass == 0);
                                return false;
                            }
                            if let (0, Err(reason)) = (pass, &finding.result) {
                                skipped += 1;
                                if strict {
                                    let reason = reason.replace(['\r', '\n'], " ");
                                    println!(
                                        "cargo:warning={}:{} {} {reason}",
                                        path.display(),
                                        finding.line,
                                        finding.name
                                    );
                                }
                            }
                            true
                        },
                        |t| {
                            let next = kernels.len();
                            Some(kernels.entry(t.binding_key()).or_insert((next, t)).0)
                        },
                    );
                    let key = (
                        path.canonicalize().unwrap().to_str().unwrap().to_owned(),
                        wp_float.map(str::to_owned),
                    );
                    snapshots.insert(key, linked.snapshot(&text));
                }
            }
        }
        assert!(
            !strict || (skipped == 0 && unparsed == 0),
            "incomplete Warp coverage, {skipped} unsupported definitions and {unparsed} unparsed modules"
        );
        assert!(
            !kernels.is_empty(),
            "no supported kernels, run warp-import audit on your source"
        );
        println!(
            "cargo:warning=Source discovery and translation {:.6} s",
            translation_start.elapsed().as_secs_f64()
        );
        println!("cargo:warning=Compiling {} distinct kernels, {skipped} unsupported definitions and {unparsed} unparsed modules (their kernels raise on launch)",kernels.len());
        if let Some(only) = &only {
            println!("cargo:warning=WARP_ONLY_KERNELS selected {} named kernels, {unselected} source definitions not selected ({} names in filter)", kernels.len(), only.len());
        }
    }
    let copies: Vec<_> = kernels
        .values()
        .flat_map(|(_, kernel)| kernel.dtype_variants.iter().map(|(_, _, t)| t.clone()))
        .collect();
    for copy in copies {
        let next = kernels.len();
        kernels.entry(copy.binding_key()).or_insert((next, copy));
    }
    let ids: BTreeMap<_, _> = kernels.keys().zip(0usize..).collect();
    let mut dtype_ids = String::new();
    let mut dtype_slots = String::new();
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut sorted = vec![0usize; kernels.len()];
    for (id, (position, _)) in kernels.values().enumerate() {
        sorted[*position] = id;
    }
    let mut modules = String::new();
    for (index, ((source, precision), snapshot)) in snapshots.into_iter().enumerate() {
        let file = out.join(format!("module{index}.json"));
        fs::write(&file, snapshot.encode(&sorted).unwrap()).unwrap();
        writeln!(
            modules,
            "(({source:?},{precision:?}), include_bytes!({file:?})),"
        )
        .unwrap();
    }
    let mut functions = String::new();
    let mut registry = String::new();
    let mut stamps = String::new();
    let mut ordered = String::new();
    let mut empty = String::new();
    let mut launchers = String::new();
    let mut dispatch = String::new();
    let binding_args =
        "device:&Device,dims:&[usize],args:&[Bound<'_,PyAny>],plan:&binding::StoragePlan";
    let mut parameters = String::new();
    let mut signatures = String::new();
    for (id, (key, (_, kernel))) in kernels.iter().enumerate() {
        // Keep the compiler's source maps local to each kernel. Binding keys
        // contain the full translation and need no Rust tokenization.
        let source = out.join(format!("k{id}.rs"));
        let identity = out.join(format!("k{id}.key"));
        fs::write(&source, &kernel.rust).unwrap();
        fs::write(&identity, key).unwrap();
        writeln!(functions, "#[path={source:?}] mod k{id};").unwrap();
        // BTreeMap iteration orders the full binding keys by kernel ID.
        writeln!(registry, "include_str!({identity:?}),").unwrap();
        writeln!(
            stamps,
            "{id}=>Some({:?}),",
            warp_import::translation_id(key)
        )
        .unwrap();
        if kernel.checked {
            writeln!(ordered, "{id}=>\"checked_parallel\",").unwrap();
        }
        if kernel.ordered {
            writeln!(ordered, "{id}=>\"ordered\",").unwrap();
        }
        if let Some(key) = &kernel.requires_empty {
            writeln!(empty, "{id}=>Some({key:?}),").unwrap();
        }
        if let Some((slot, _, _)) = kernel.dtype_variants.first() {
            assert!(kernel.dtype_variants.iter().all(|(i, _, _)| i == slot));
            writeln!(dtype_slots, "{id} => Some({slot}),").unwrap();
        }
        for (_, ty, variant) in &kernel.dtype_variants {
            let alt = ids[&variant.binding_key()];
            let dtype = match *ty {
                "u16" => "uint16",
                "i32" => "int32",
                "i64" => "int64",
                vector if warp_import::vector(vector).is_some() => vector,
                _ => unreachable!(),
            };
            writeln!(dtype_ids, "({id}, {dtype:?}) => {alt},").unwrap();
        }
        let blocks = kernel.checked_cpu_blocks;
        let alt_blocks = kernel
            .float32
            .as_ref()
            .map_or(blocks, |t| t.checked_cpu_blocks);
        let rank = kernel.rank;
        let count = kernel.arity;
        let default = kernel.precision();
        let alternate = match &kernel.float32 {
            Some(other) => other.precision(),
            None => default,
        };
        let indirect = kernel.indirect && !matches!(&kernel.float32,Some(other) if !other.indirect);
        let mut aliases = vec![];
        for (src, dst, entry) in &kernel.aliases {
            aliases.push((*src, *dst, entry.is_some()));
        }
        write!(signatures,"{id}=>Some(&binding::Signature{{transfer:{:?},cpu_blocks:[{blocks},{alt_blocks}],aliases:&{aliases:?},indirect:{indirect},precision:[{default:?},{alternate:?}],rank:{rank},arity:{count},tile:{:?},partial_tile:{},fixed_tile:{:?},generic:{:?},single:{},fields:&[",kernel.transfer,kernel.tile_width,kernel.partial_tile,kernel.fixed_tile,kernel.generic,kernel.single).unwrap();
        writeln!(parameters, "&{:?},", kernel.parameters).unwrap();
        for (i, a) in kernel.arguments.iter().enumerate() {
            let mut path = Vec::new();
            if let Some(field) = &a.field {
                path.extend(field.split('.'));
            }
            let alt = match &kernel.float32 {
                Some(variant) => variant.arguments[i].ty,
                None => a.ty,
            };
            let covering = matches!(a.layout, warp_import::Layout::Direct) && !a.uniform;
            let mut selectors = Vec::new();
            if let warp_import::Layout::GuardedColumns { selectors: names } = &a.layout {
                for name in names {
                    let mut slot = None;
                    for (i, item) in kernel.arguments.iter().enumerate() {
                        if item.name == *name && item.rank == 0 && item.ty == "i32" {
                            slot = Some(i);
                        }
                    }
                    selectors.push(slot.expect("missing immutable row selector"));
                }
            }
            let nullable = !selectors.is_empty()
                || (kernel.generic != Some(a.position)
                    && ((kernel.checked
                        && a.record_column().is_none()
                        && (1..=3).contains(&a.rank))
                        || (matches!(a.layout, warp_import::Layout::Optional) && a.rank == 1)));
            let component = a.component;
            write!(signatures,"binding::Field{{selectors:&{selectors:?},component:{component:?},nullable:{nullable},position:{},path:&{path:?},types:[{:?},{alt:?}],ndim:{},lanes:{},direct:{covering},output:{}}},",a.position,a.ty,a.rank,a.width,a.writable).unwrap();
        }
        writeln!(signatures, "]}}),").unwrap();
        // Keep each kernel's borrows and error cleanup in a separate function.
        writeln!(launchers, "{id} => launch_{id}(device,dims,args,plan),").unwrap();
        writeln!(
            dispatch,
            "#[allow(unused_variables)] fn launch_{id}({binding_args})->PyResult<()> {{"
        )
        .unwrap();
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
                        writeln!(exports, "a{i}.export_view(args[{i}].py())?;").unwrap();
                        ("data_mut", "&mut")
                    } else {
                        ("data", "&")
                    };
                    writeln!(release, "drop(storage{i});").unwrap();
                    let variant = ty.to_ascii_uppercase();
                    let expected = if a.uniform {
                        "&[1]"
                    } else if matches!(
                        a.layout,
                        warp_import::Layout::Shaped { .. }
                            | warp_import::Layout::GuardedColumns { .. }
                    ) {
                        "&[]"
                    } else if a.layout != warp_import::Layout::Direct {
                        "&[0]"
                    } else {
                        "dims"
                    };
                    let lanes = a.width;
                    let ndim = a.rank;
                    let mutable = if a.writable { "mut" } else { "" };
                    writeln!(dispatch,"let a{i}: PyRef<'_,Array> = args[{i}].extract()?;
                    a{i}.check({expected})?;
                    if width(&a{i}.dtype_name)!={lanes} || a{i}.dims.len()!={ndim} {{return Err(value_error(\"invalid vector layout for argument {i}\"));}}").unwrap();
                    if kernel.checked && a.writable {
                        writeln!(dispatch,"let mut storage{i}=if plan.aliases.iter().any(|(slot,_)| *slot=={i}) {{None}} else {{Some(a{i}.data_mut()?)}};
                        let arg{i}=match storage{i}.as_deref_mut() {{
                            None=>None,
                            Some(Storage::{variant}(x))=>Some(x),
                            _=>return Err(value_error(\"argument {i} must be a {ty} array\")),
                        }};").unwrap();
                    } else if kernel.checked {
                        // An exact alias shares the writer's checked header.
                        // Never borrow the underlying storage twice.
                        writeln!(dispatch,"let storage{i}=if plan.aliases.iter().any(|(reader,_)| *reader=={i}) {{None}} else {{Some(a{i}.data()?)}};
                        let arg{i}=match storage{i}.as_deref() {{
                           None=>None,
                           Some(Storage::{variant}(x))=>Some(x),
                           _=>return Err(value_error(\"argument {i} must be a {ty} array\")),
                        }};").unwrap();
                    } else {
                        writeln!(dispatch,"let {mutable} storage{i}=a{i}.{borrow}()?;
                    let Storage::{variant}(arg{i})={reference} *storage{i} else {{return Err(value_error(\"argument {i} must be a {ty} array\"))}};").unwrap();
                    }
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
            let entry = if kernel.checked {
                args.push_str(",&plan.aliases,&plan.windows");
                format!("__gpu_checked_aliases_{}", kernel.name)
            } else {
                kernel.name.clone()
            };
            if !kernel.aliases.is_empty() && kernel.generic.is_none() {
                dispatch.push_str("match plan.in_place {");
                for (i, (_, _, variant)) in kernel.aliases.iter().enumerate() {
                    if let Some(name) = variant {
                        writeln!(dispatch, "{}=>k{id}::{name}(device,{shape}{args}),", i + 1)
                            .unwrap();
                    }
                }
                writeln!(dispatch,"_=>k{id}::{entry}(device,{shape}{args})}}.map_err(value_error)?; {release} {exports} Ok(())").unwrap();
            } else {
                writeln!(dispatch,"k{id}::{entry}(device,{shape}{args}).map_err(value_error)?; {release} {exports} Ok(())").unwrap();
            }
            if kernel.generic.is_some() && kernel.float32.is_none() {
                dispatch.push_str("} else {");
            }
        }
        if kernel.generic.is_some() {
            dispatch.push('}');
        }
        dispatch.push_str("}\n");
    }
    let generated = format!(
        r#"{functions}
        #[allow(clippy::match_single_binding)]
        fn signature(id:usize)->Option<&'static binding::Signature>{{match id {{ {signatures} _=>None }} }}
        fn parameter_index(id:usize,name:&str)->Option<usize>{{
            static PARAMETERS:&[&[&str]]=&[{parameters}];
            PARAMETERS.get(id)?.iter().position(|&p| p==name)
        }}
        #[allow(clippy::match_single_binding)]
        fn requires_empty(id:usize)->Option<&'static str> {{match id {{ {empty} _=>None }} }}
        #[allow(clippy::match_single_binding)]
        fn execution_mode(id:usize)->&'static str {{match id {{ {ordered} _=>"standard" }} }}
        #[allow(clippy::match_single_binding)]
        fn translation_stamp(id:usize)->Option<&'static str> {{match id {{ {stamps} _=>None }} }}
        #[allow(clippy::match_single_binding, clippy::needless_match)]
        fn dtype_slot(id: usize) -> Option<usize> {{
            match id {{ {dtype_slots} _ => None }}
        }}
        #[allow(clippy::match_single_binding, clippy::needless_match)]
        fn specialize_id(id: usize, dtype: &str) -> usize {{
            match (id, dtype) {{ {dtype_ids} _ => id }}
        }}
        static PRELINKED: &[ModuleEntry] = &[{modules}];
        fn compiled_id(key:&str)->Option<usize> {{
            static KEYS:&[&str]=&[{registry}];
            KEYS.binary_search(&key).ok()
        }}
        {dispatch}
        #[allow(unused_variables,clippy::match_single_binding)]
        fn dispatch(id:usize, {binding_args})->PyResult<()> {{
            match id {{ {launchers} _=>Err(value_error("unknown kernel")) }}
        }}
    "#
    );
    fs::write(out.join("kernels.rs"), generated).unwrap();
}
