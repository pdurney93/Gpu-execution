// SPDX-License-Identifier: AGPL-3.0-only
//! Stable cache namespace for the portable dispatch ABI. Do not include
//! application paths or VCS state, which vary between converted projects.
use std::{env, fs, path::Path, process::Command};

fn mix(id: &mut u64, bytes: &[u8]) {
    for byte in bytes {
        *id = (*id ^ u64::from(*byte)).wrapping_mul(0x100000001b3);
    }
}
fn source(id: &mut u64, path: &Path) {
    if path.is_symlink() {
        return;
    }
    if path.is_dir() {
        let mut files = Vec::new();
        for entry in fs::read_dir(path).expect("runtime sources") {
            files.push(entry.expect("source entry").path());
        }
        files.sort();
        for file in files {
            if file.is_dir() || file.extension().is_some_and(|ext| ext == "rs") {
                source(id, &file);
            }
        }
    } else {
        mix(id, &fs::read(path).expect("runtime source"));
    }
}
fn main() {
    if env::var_os("CARGO_FEATURE_SPATIAL").is_some() {
        println!("cargo:rerun-if-changed=warp_spatial.cpp");
        println!("cargo:rerun-if-changed=warp-native");
        cc::Build::new()
            .cpp(true)
            .file("warp_spatial.cpp")
            .include("warp-native")
            .flag_if_supported("-std=c++17")
            .warnings(false)
            .compile("warp_spatial");
    }
    if env::var_os("CARGO_FEATURE_VULKAN").is_none() {
        return;
    }
    let mut id = 0xcbf29ce484222325;
    for input in [
        "Cargo.toml",
        "build.rs",
        "src",
        "../gpu-execution-macros/src",
        "../warp-import/src",
        "../execution-ir/src",
        "../../../Cargo.lock",
    ] {
        let path = Path::new(input);
        if path.exists() {
            println!("cargo:rerun-if-changed={input}");
            source(&mut id, path);
        }
    }
    for key in [
        "TARGET",
        "PROFILE",
        "OPT_LEVEL",
        "CARGO_CFG_TARGET_FEATURE",
        "CARGO_ENCODED_RUSTFLAGS",
    ] {
        mix(&mut id, env::var(key).unwrap_or_default().as_bytes());
    }
    let output = Command::new(env::var_os("RUSTC").expect("Rust compiler"))
        .arg("--version")
        .output()
        .expect("Rust compiler version");
    assert!(output.status.success());
    let version = String::from_utf8(output.stdout).expect("compiler version");
    println!(
        "cargo:rustc-env=GPU_EXECUTION_COMPILER={}",
        version.lines().next().expect("rustc version")
    );
    println!("cargo:rustc-env=GPU_EXECUTION_RUNTIME={id:016x}");
}
