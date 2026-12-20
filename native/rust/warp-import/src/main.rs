// SPDX-License-Identifier: AGPL-3.0-only
#![forbid(unsafe_code)]
mod evidence;
mod inventory;
use std::{env, fs, path::Path, process::Command};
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

const USAGE:&str="warp-import inventory PATH REPORT.json [--build cpu|vulkan|both]\nwarp-import evidence INVENTORY.json OUT.json RUN.json ...\nwarp-import audit PATH [--strict]\nwarp-import emit FILE NAME\nwarp-import convert PATH OUT_DIR [--strict]\nwarp-import build PATH OUT_DIR [cpu|vulkan|cuda|rocm] [--release] [--strict] [--also PATH ...]";

fn scan(root: &Path, strict: bool, output: Option<&Path>) -> Result<()> {
    let mut generated=String::from("// Automatically translated. Retain the licences and notices of the source files.\n#![forbid(unsafe_code)]\n");
    let mut rows = vec![];
    let (mut count, mut ok, mut failed_files) = (0, 0, 0);
    for path in sources(root)? {
        let file = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let relative = path
            .strip_prefix(root)
            .ok()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(&path)
            .display();
        if !file.contains("kernel") {
            continue;
        }
        let findings = match audit_path(&path, &file, env::var("WARP_FLOAT").ok().as_deref()) {
            Ok(f) => f.findings,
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
                        v.line, v.name, v.name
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
vulkan = ["gpu-execution/vulkan"]
cuda = ["gpu-execution/cuda"]
rocm = ["gpu-execution/rocm"]
"#
        );
        if out.exists() {
            return Err(
                "choose a new output directory to avoid overwriting an existing project".into(),
            );
        }
        fs::create_dir_all(out.join("src")).map_err(|e| e.to_string())?;
        fs::write(out.join("Cargo.toml"), manifest).map_err(|e| e.to_string())?;
        fs::write(out.join("src/lib.rs"), generated).map_err(|e| e.to_string())?;
        fs::write(
            out.join("conversion.tsv"),
            format!("status\tsource\tname\tresult\n{}\n", rows.join("\n")),
        )
        .map_err(|e| e.to_string())?;
        if ok == 0 {
            return Err("no supported kernels, see conversion.tsv".into());
        }
    } else {
        for row in rows {
            println!("{row}");
        }
    }
    println!("Translated {ok} of {count} discovered Warp kernels, {} unsupported, {failed_files} file errors",count-ok);
    if strict && (count != ok || failed_files != 0 || count == 0) {
        return Err("incomplete Warp coverage".into());
    }
    Ok(())
}

fn build(root: &Path, out: &Path, args: &[String]) -> Result<()> {
    let mut feature = None;
    let mut release = false;
    let mut strict = false;
    let mut paths = vec![root.to_path_buf()];
    let mut parts = args.iter();
    while let Some(arg) = parts.next() {
        match arg.as_str() {
            "--release" => release = true,
            "--strict" => strict = true,
            "--also" => paths.push(parts.next().ok_or(USAGE)?.into()),
            other if feature.is_none() => feature = Some(other),
            _ => return Err(USAGE.into()),
        }
    }
    let feature = warp_import::build_backend(feature.unwrap_or("cpu"))?;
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
    let mut command = Command::new("cargo");
    command.arg("build");
    if release {
        command.arg("--release");
    }
    let output = command
        .env("WARP_SOURCES", source)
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
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let dest = out.join(if cfg!(windows) { "warp.pyd" } else { "warp.so" });
    if dest.exists() && !out.join(".gpu-execution").is_file() {
        return Err("choose a separate extension directory".into());
    }
    let tmp = out.join(format!(".warp-{}", std::process::id()));
    fs::copy(file, &tmp).map_err(|e| e.to_string())?;
    fs::rename(tmp, &dest).map_err(|e| e.to_string())?;
    fs::write(
        out.join(".gpu-execution"),
        "generated Warp compatibility module\n",
    )
    .map_err(|e| e.to_string())?;
    println!("Built {}", dest.display());
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some((cmd, tail)) = args.split_first() else {
        return Err(USAGE.into());
    };
    match (cmd.as_str(), tail) {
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
        ("build", [root, out, args @ ..]) => build(Path::new(root), Path::new(out), args),
        ("--help" | "-h", []) => {
            println!("{USAGE}");
            Ok(())
        }
        _ => Err(USAGE.into()),
    }
}
