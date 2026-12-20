// SPDX-License-Identifier: AGPL-3.0-only
//! Keep generated projects, reports and compatibility libraries separate.
//! The caller must control the parent directory during publication.
use std::{
    fs::{self, File},
    io::{self, Write},
    path::Path,
};
use tempfile::NamedTempFile;

const MARKER: &[u8] = b"generated Warp compatibility module\n";
const LIBRARY: &str = if cfg!(windows) { "warp.pyd" } else { "warp.so" };

pub fn new_file(path: &Path, data: &[u8]) -> io::Result<()> {
    File::create_new(path)?.write_all(data)
}

pub fn project(out: &Path, manifest: &str, source: &str, mapping: &str) -> io::Result<()> {
    // Only create parents recursively. Claim the leaf exclusively, even for
    // concurrent conversions, dangling symlinks and existing empty projects.
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(out)?;
    fs::create_dir(out.join("src"))?;
    new_file(&out.join("Cargo.toml"), manifest.as_bytes())?;
    new_file(&out.join("src/lib.rs"), source.as_bytes())?;
    new_file(&out.join("conversion.tsv"), mapping.as_bytes())?;
    // Start resolution at the engine's reviewed versions. Cargo prunes
    // unused workspace entries and adds the generated package on first use.
    new_file(
        &out.join("Cargo.lock"),
        include_bytes!("../../../../Cargo.lock"),
    )
}

fn regular(path: &Path) -> io::Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(info) if info.is_file() => Ok(true),
        Ok(_) => Err(io::Error::other("expected a regular extension file")),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

pub fn install(out: &Path, artifact: &Path) -> io::Result<()> {
    fs::create_dir_all(out)?;
    if !fs::symlink_metadata(out)?.is_dir() {
        return Err(io::Error::other("expected a separate extension directory"));
    }
    let dest = out.join(LIBRARY);
    let marker = out.join(".gpu-execution");
    let managed = regular(&marker)?;
    let replace = regular(&dest)?;
    if managed {
        if fs::metadata(&marker)?.len() != MARKER.len() as u64 || fs::read(&marker)? != MARKER {
            return Err(io::Error::other("unrecognized extension marker"));
        }
    } else if replace || fs::read_dir(out)?.next().is_some() {
        return Err(io::Error::other("choose an empty extension directory"));
    }
    let mut temp = NamedTempFile::new_in(out)?;
    io::copy(&mut File::open(artifact)?, temp.as_file_mut())?;
    if !managed {
        new_file(&marker, MARKER)?;
    }
    if replace {
        temp.persist(&dest)?;
    } else {
        temp.persist_noclobber(&dest)?;
    }
    println!("Built {}", dest.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publication_requires_owned_output_and_preserves_previous_build_on_failure() {
        let root = tempfile::tempdir().unwrap();
        let out = root.path().join("compat");
        let artifact = root.path().join("artifact");
        let dest = out.join(LIBRARY);
        fs::write(&artifact, "first").unwrap();
        install(&out, &artifact).unwrap();
        assert!(install(&out, &root.path().join("missing")).is_err());
        assert_eq!(fs::read_dir(&out).unwrap().count(), 2);
        assert_eq!(fs::read(&dest).unwrap(), b"first");
        fs::write(&artifact, "second").unwrap();
        install(&out, &artifact).unwrap();
        fs::write(out.join(".gpu-execution"), "other").unwrap();
        fs::write(&artifact, "third").unwrap();
        assert!(install(&out, &artifact).is_err());
        assert_eq!(fs::read(&dest).unwrap(), b"second");
        assert!(install(root.path(), &artifact).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn linked_output_files_are_never_followed() {
        use std::os::unix::fs::symlink;
        let root = tempfile::tempdir().unwrap();
        let artifact = root.path().join("artifact");
        fs::write(&artifact, MARKER).unwrap();
        for name in [LIBRARY, ".gpu-execution"] {
            let out = root.path().join(format!("out-{name}"));
            fs::create_dir(&out).unwrap();
            symlink(&artifact, out.join(name)).unwrap();
            assert!(install(&out, &artifact).is_err());
        }
        let link = root.path().join("link");
        symlink(root.path(), &link).unwrap();
        assert!(install(&link, &artifact).is_err());
        assert!(project(&link, "", "", "").is_err());
        assert_eq!(fs::read(&artifact).unwrap(), MARKER);
    }
}
