// SPDX-License-Identifier: AGPL-3.0-only
#![forbid(unsafe_code)]
mod evidence;
mod input_cache;
mod inventory;
mod output;
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};
use warp_import::{select, sources, Result};
fn audit_path(path: &Path, source: &str, precision: Option<&str>) -> Result<warp_import::Audit> {
    warp_import::audit_modes(
        path,
        source,
        precision,
        env::var("WARP_IMPORT_ROOTS").ok().as_deref(),
        env::var("WARP_ORDERED").ok().as_deref(),
        env::var("WARP_CHECKED").ok().as_deref(),
    )
}

const USAGE:&str="warp-import plan [--portable] PATH ...\nwarp-import inputs [PATH ...]\nwarp-import host OUT_DIR [cpu|vulkan|cuda|rocm] [--release]\nwarp-import inventory PATH REPORT.json [--build cpu|vulkan|both]\nwarp-import evidence INVENTORY.json OUT.json RUN.json ...\nwarp-import audit PATH [--strict]\nwarp-import emit FILE NAME\nwarp-import convert PATH OUT_DIR [--strict]\nwarp-import build PATH OUT_DIR [cpu|vulkan|cuda|rocm] [--release] [--strict] [--cpu-reference-sums] [--also PATH ...]";

/// Work on independent modules concurrently, keeping output and diagnostics
/// in source order. Read failures are fatal, but callers handle parse errors
/// per file. Bound the number of live import graphs and give the recursive
/// parser and compiler a stack comparable to the main thread's.
fn map_files<T: Send>(
    files: &[PathBuf],
    visit: impl Fn(&Path, &str) -> Result<T> + Sync,
) -> Result<Vec<Result<T>>> {
    use std::{sync::Mutex, thread};

    let read = |path: &PathBuf| {
        fs::read_to_string(path)
            .map(|text| visit(path, &text))
            .map_err(|e| format!("{}: {e}", path.display()))
    };
    let jobs = thread::available_parallelism()
        .map_or(1, usize::from)
        .min(4)
        .min(files.len());
    if jobs <= 1 {
        return files.iter().map(read).collect();
    }
    let mut results: Vec<_> = files.iter().map(|_| None).collect();
    let queue = Mutex::new(files.iter().zip(&mut results));
    let run = || loop {
        let next = queue.lock().unwrap().next();
        let Some((path, slot)) = next else { break };
        *slot = Some(read(path));
    };
    thread::scope(|scope| {
        for _ in 1..jobs {
            if thread::Builder::new()
                .stack_size(8 * 1024 * 1024)
                .spawn_scoped(scope, run)
                .is_err()
            {
                // The caller can always drain the remaining queue.
                break;
            }
        }
        run();
    });
    results.into_iter().map(Option::unwrap).collect()
}

/// List the files the Python bootstrap must fingerprint. Use the compiler's
/// resolver rather than executing Python or guessing dependencies by filename.
fn inputs(roots: &[String]) -> Result<()> {
    let precision = env::var("WARP_FLOAT").ok();
    let import_roots = env::var("WARP_IMPORT_ROOTS").ok();
    let mut files = std::collections::BTreeSet::new();
    let mut variables = std::collections::BTreeSet::new();
    let mut has_kernels = false;
    let mut parse_errors: Vec<String> = Vec::new();
    let mut paths = Vec::new();
    for root in roots {
        let root = Path::new(root)
            .canonicalize()
            .map_err(|e| format!("{root}: {e}"))?;
        paths.extend(sources(&root)?);
    }
    let mut seen = std::collections::HashSet::new();
    paths.retain(|path| seen.insert(path.clone()));
    let cache = input_cache::location("inputs", &paths);
    let cached = cache
        .as_deref()
        .and_then(|path| input_cache::Index::load(path, import_roots.as_deref()));
    if let Some(index) = cached {
        variables.extend(index.resolution.variables().map(str::to_owned));
        has_kernels = index.registered;
        files.extend(index.sources.into_keys());
    } else {
        let reports = map_files(&paths, |path, source| {
            let (registered, deps, resolution) = warp_import::discovery::resolve_inputs(
                path,
                source,
                precision.as_deref(),
                import_roots.as_deref(),
            )?;
            let keys = resolution.variables().map(str::to_owned).collect::<Vec<_>>();
            let (dependencies, index) = if cache.is_some() {
                let mut index = input_cache::Index::module(path, source, deps, resolution, &seen);
                index.registered = registered;
                (Vec::new(), Some(index))
            } else {
                (deps.into_iter().map(|d| d.path).collect(), None)
            };
            Ok((registered, dependencies, index, keys))
        })?;
        let mut index = input_cache::Index::default();
        for (path, report) in paths.into_iter().zip(reports) {
            match report {
                Ok((registered, dependencies, module, keys)) => {
                    variables.extend(keys);
                    has_kernels |= registered;
                    files.extend(dependencies);
                    if let Some(module) = module {
                        index.merge(module);
                    }
                }
                Err(e) => {
                    let message = format!("{}: {e}", path.display());
                    eprintln!("warning: skipping unparsed module in input scan: {message}");
                    parse_errors.push(message);
                }
            }
            files.insert(path);
        }
        if !has_kernels && !parse_errors.is_empty() {
            return Err(parse_errors.join("; "));
        }
        if let Some(file) = cache.filter(|_| parse_errors.is_empty() && !files.is_empty()) {
            index.save(&file);
        }
        files.extend(index.sources.into_keys());
    }
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .ok_or("cannot locate platform workspace")?;
    println!(
        "{}",
        serde_json::json!({
            "schema": 1,
            "workspace": workspace,
            "engine": warp_import::ENGINE_REVISION,
            "sources": files,
            "has_kernels": has_kernels,
            "environment": variables,
        })
    );
    Ok(())
}

/// Report translation status without importing Python or writing generated code.
fn plan(paths: &[String]) -> Result<()> {
    let portable = paths[0] == "--portable";
    let paths = if portable { &paths[1..] } else { paths };
    if paths.is_empty() {
        return Err(USAGE.into());
    }
    let precision = env::var("WARP_FLOAT").ok();
    let mut rows = Vec::new();
    let mut errors = Vec::new();
    let mut files = std::collections::BTreeSet::new();
    for root in paths {
        files.extend(sources(Path::new(root))?);
    }
    let files: Vec<_> = files.into_iter().collect();
    let cache = input_cache::location(if portable { "portable-plan" } else { "plan" }, &files);
    let roots = env::var("WARP_IMPORT_ROOTS").ok();
    if let Some(index) = cache
        .as_deref()
        .and_then(|f| input_cache::Index::load(f, roots.as_deref()))
    {
        println!(
            "{}",
            serde_json::json!({"schema": 1, "kernels": index.rows, "errors": []})
        );
        return Ok(());
    }
    let primary_paths = files.iter().cloned().collect();
    let mut index = input_cache::Index::default();
    let reports = map_files(&files, |path, text| {
        let audit = if portable {
            warp_import::derivative::module_audit(path, text, precision.as_deref(), roots.as_deref())?
        } else {
            audit_path(path, text, precision.as_deref())?
        };
        let mut rows = Vec::new();
        let primary = audit.findings.into_iter().map(|entry| (entry, None));
        let variants = audit.overloads.into_iter().map(|alt| (alt.finding, Some(alt.class)));
        for (entry, variant) in primary.chain(variants) {
            if portable {
                let result = entry.result.and_then(|mut t| {
                    // Factories have one inventory entry but one plan per captured value.
                    if let Some((_, _, variants)) = t.factory.take() {
                        for (_, variant) in variants {
                            warp_import::derivative::module_forward(variant)?;
                        }
                    }
                    warp_import::derivative::module_forward(t)
                });
                let mut row = serde_json::json!({
                    "file": path, "line": entry.line, "kernel": entry.name, "variant": variant,
                    "mode": if result.is_ok() { "checked_parallel" } else { "unsupported" },
                    "reason": result.as_ref().err(),
                });
                if let Ok(forward) = result {
                    for (slot, minimum) in forward.product.launch.scalar_tiles {
                        row["scalar_tile_minimum"][&forward.parameters[slot]] = minimum.into();
                    }
                }
                rows.push(row);
                continue;
            }
            let mode = match &entry.result {
                Err(_) => "unsupported",
                Ok(t) if t.checked => "checked_parallel",
                Ok(t) if t.ordered => "ordered",
                Ok(t) if t.single => "single",
                Ok(_) => "parallel",
            };
            let mut row = serde_json::json!({
                "file": path, "line": entry.line, "kernel": entry.name, "variant": variant,
                "mode": mode, "reason": entry.result.as_ref().err(),
            });
            if let Ok(t) = entry.result {
                if !t.scalar_tiles.is_empty() {
                    row["scalar_tile_minimum"] = serde_json::json!(t.scalar_tiles);
                }
            }
            rows.push(row);
        }
        let inputs = cache.as_ref().map(|_| {
            input_cache::Index::module(
                path,
                text,
                audit.dependencies,
                audit.resolution,
                &primary_paths,
            )
        });
        Ok((rows, inputs))
    })?;
    for (path, report) in files.iter().zip(reports) {
        match report {
            Ok((entries, inputs)) => {
                rows.extend(entries);
                if let Some(inputs) = inputs {
                    index.merge(inputs);
                }
            }
            Err(reason) => errors.push(serde_json::json!({"file": path, "reason": reason})),
        }
    }
    if let Some(file) = cache.filter(|_| errors.is_empty()) {
        index.rows = rows;
        index.save(&file);
        rows = index.rows;
    }
    println!("{}", serde_json::json!({"schema": 1, "kernels": rows, "errors": errors}));
    Ok(())
}

fn scan(root: &Path, strict: bool, output: Option<&Path>) -> Result<()> {
    let mut generated=String::from("// Automatically translated. Retain the licences and notices of the source files.\n#![forbid(unsafe_code)]\n");
    let mut rows = vec![];
    let mut variants = 0;
    let (mut count, mut ok, mut failed_files) = (0, 0, 0);
    for path in sources(root)? {
        let file = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let relative = path
            .strip_prefix(root)
            .ok()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(&path)
            .display();
        let findings = match audit_path(&path, &file, env::var("WARP_FLOAT").ok().as_deref()) {
            Ok(f) => {
                let mut entries = f.findings;
                variants += f.overloads.len();
                for alt in f.overloads {
                    let mut entry = alt.finding;
                    entry.name = format!("{}[{}={}]", entry.name, alt.parameter, alt.class);
                    entries.push(entry);
                }
                entries
            }
            Err(e) => {
                rows.push(format!("parse-error\t{relative}\t-\t{e}"));
                failed_files += 1;
                continue;
            }
        };
        for v in findings {
            count += 1;
            match v.result {
                Ok(t) => {
                    let module = format!("kernel_{ok:04}");
                    generated.push_str(&format!("pub mod {module} {{\n{}}}\n", t.rust));
                    ok += 1;
                    let label = if t.checked {
                        "checked_parallel"
                    } else if t.ordered {
                        "ordered"
                    } else {
                        "translated"
                    };
                    rows.push(format!(
                        "{label}\t{relative}:{}\t{}\t{module}::{}",
                        v.line, v.name, t.name
                    ));
                }
                Err(e) => rows.push(format!(
                    "unsupported\t{relative}:{}\t{}\t{e}",
                    v.line, v.name
                )),
            }
        }
    }
    if let Some(out) = output {
        let runtime = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../gpu-execution")
            .canonicalize()
            .map_err(|e| e.to_string())?;
        let path = serde_json::to_string(runtime.to_str().ok_or("runtime path must be UTF-8")?)
            .map_err(|e| e.to_string())?;
        // Cargo can otherwise reuse a different path package with the same
        // package id when callers share CARGO_TARGET_DIR between conversions.
        use std::hash::{Hash, Hasher};
        let mut artifact = std::collections::hash_map::DefaultHasher::new();
        generated.hash(&mut artifact);
        let id = artifact.finish();
        let manifest = format!(
            r#"[package]
name = "converted-kernels-{id:016x}"
version = "0.1.0"
edition = "2021"
publish = false

[lib]
name = "converted_kernels"

[workspace]

[dependencies]
gpu-execution = {{ path = {path} }}

[features]
spatial = ["gpu-execution/spatial"]
vulkan = ["gpu-execution/vulkan"]
cuda = ["gpu-execution/cuda"]
rocm = ["gpu-execution/rocm"]
"#
        );
        output::project(
            out,
            &manifest,
            &generated,
            &format!("status\tsource\tname\tresult\n{}\n", rows.join("\n")),
        )
        .map_err(|e| format!("cannot create a new project at {}: {e}", out.display()))?;
        if ok == 0 {
            return Err("no supported kernels, see conversion.tsv".into());
        }
    } else {
        for row in rows {
            println!("{row}");
        }
    }
    if variants == 0 {
        println!("Translated {ok} of {count} discovered Warp kernels, {} unsupported, {failed_files} file errors",count-ok);
    } else {
        println!("Translated {ok} of {count} entries ({} definitions plus {variants} record overloads), {} unsupported, {failed_files} file errors",count-variants,count-ok);
    }
    if strict && (count != ok || failed_files != 0 || count == 0) {
        return Err("incomplete Warp coverage".into());
    }
    Ok(())
}

fn extension_lock(manifest: &Path) -> Result<fs::File> {
    // Resolve the actual target even with Cargo config or a relative
    // CARGO_TARGET_DIR. Use the same trusted working directory as build.
    let metadata = Command::new("cargo")
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args([
            "metadata",
            "--locked",
            "--no-deps",
            "--format-version=1",
            "--manifest-path",
        ])
        .arg(manifest)
        .stderr(std::process::Stdio::inherit())
        .output()
        .map_err(|e| e.to_string())?;
    if !metadata.status.success() {
        return Err("could not locate the extension build directory".into());
    }
    let workspace: serde_json::Value =
        serde_json::from_slice(&metadata.stdout).map_err(|e| e.to_string())?;
    let target = workspace["target_directory"]
        .as_str()
        .map(Path::new)
        .filter(|path| path.is_absolute())
        .ok_or("missing absolute Cargo target directory")?;
    output::lock_extension(target).map_err(|e| format!("locking extension build directory: {e}"))
}

fn build(root: Option<&Path>, out: &Path, args: &[String]) -> Result<()> {
    let mut feature = None;
    let mut release = false;
    let mut reference_sums = false;
    let mut strict = false;
    let mut paths: Vec<_> = root.into_iter().map(Path::to_path_buf).collect();
    let mut parts = args.iter();
    while let Some(arg) = parts.next() {
        match arg.as_str() {
            "--release" => release = true,
            "--cpu-reference-sums" => reference_sums = true,
            "--strict" => strict = true,
            "--also" if root.is_some() => paths.push(parts.next().ok_or(USAGE)?.into()),
            other if feature.is_none() => feature = Some(other),
            _ => return Err(USAGE.into()),
        }
    }
    let feature = warp_import::build_backend(feature.unwrap_or("cpu"))?;
    if reference_sums && feature != "cpu" {
        return Err("--cpu-reference-sums requires the CPU backend".into());
    }
    if reference_sums {
        eprintln!("Reference build with input-order CPU sums. Excluded from production evidence.");
    }
    let features = match feature {
        "cpu" => "python".into(),
        "vulkan" | "cuda" | "rocm" => format!("python,{feature}"),
        _ => return Err(USAGE.into()),
    };
    let mut roots = Vec::new();
    for path in paths {
        match path.canonicalize() {
            Ok(p) => roots.push(p),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
    }
    let source = match env::join_paths(roots) {
        Ok(paths) => paths,
        Err(e) => return Err(e.to_string()),
    };
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("../warp-compat/Cargo.toml");
    let _lock = extension_lock(&manifest)?;
    let mut command = Command::new("cargo");
    // Never discover Cargo configuration in the caller's model directory.
    command.current_dir(env!("CARGO_MANIFEST_DIR")).arg("build");
    if release {
        command.arg("--release");
    }
    if root.is_some() {
        command.env("WARP_SOURCES", source);
    } else {
        command.env_remove("WARP_SOURCES");
    }
    let output = command
        .env(
            "WARP_CPU_REFERENCE_SUMS",
            if reference_sums { "1" } else { "0" },
        )
        .env("WARP_STRICT", if strict { "1" } else { "0" })
        .args(["--locked", "--manifest-path"])
        .arg(manifest)
        .args([
            "--message-format=json-render-diagnostics",
            "--features",
            &features,
        ])
        .stderr(std::process::Stdio::inherit())
        .output()
        .map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err("compatibility extension build failed".into());
    }
    let artifact = String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .find(|v| {
            v["reason"] == "compiler-artifact"
                && v["target"]["name"] == "warp"
                && v["target"]["kind"][0] == "cdylib"
        })
        .ok_or("no extension artifact")?;
    let file = artifact["filenames"][0]
        .as_str()
        .ok_or("missing extension path")?;
    output::install(out, Path::new(file)).map_err(|e| e.to_string())
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some((cmd, tail)) = args.split_first() else {
        return Err(USAGE.into());
    };
    match (cmd.as_str(), tail) {
        ("inputs", paths) => inputs(paths),
        ("plan", paths) if !paths.is_empty() => plan(paths),
        ("host", [out, args @ ..]) => build(None, Path::new(out), args),
        ("evidence", [input, out, runs @ ..]) if !runs.is_empty() => {
            evidence::run(Path::new(input), Path::new(out), runs)
        }
        ("inventory", [path, out]) => inventory::run(Path::new(path), Path::new(out), None),
        ("inventory", [path, out, flag, target]) if flag == "--build" => {
            inventory::run(Path::new(path), Path::new(out), Some(target))
        }
        ("audit", [path]) => scan(Path::new(path), false, None),
        ("audit", [path, strict]) if strict == "--strict" => scan(Path::new(path), true, None),
        ("convert", [root, out]) => scan(Path::new(root), false, Some(Path::new(out))),
        ("convert", [root, out, strict]) if strict == "--strict" => {
            scan(Path::new(root), true, Some(Path::new(out)))
        }
        ("emit", [path, name]) => {
            print!(
                "{}",
                select(
                    audit_path(
                        Path::new(path),
                        &fs::read_to_string(path).map_err(|e| e.to_string())?,
                        env::var("WARP_FLOAT").ok().as_deref()
                    )?
                    .findings,
                    name
                )?
                .rust
            );
            Ok(())
        }
        ("build", [root, out, args @ ..]) => build(Some(Path::new(root)), Path::new(out), args),
        ("--help" | "-h", []) => {
            println!("{USAGE}");
            Ok(())
        }
        _ => Err(USAGE.into()),
    }
}
