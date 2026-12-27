// SPDX-License-Identifier: AGPL-3.0-only
//! Optional input discovery cache in the Python loader's private directory.
//! A miss, invalid entry or write failure leaves normal discovery available.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
};
use warp_import::{Dependency, Resolution};

#[derive(Default, Serialize, Deserialize)]
pub(crate) struct Index {
    pub registered: bool,
    pub rows: Vec<serde_json::Value>,
    pub sources: BTreeMap<PathBuf, [u8; 32]>,
    pub resolution: Resolution,
}

pub(crate) fn location(kind: &str, paths: &[PathBuf]) -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("GPU_EXECUTION_INPUT_CACHE")?);
    let flags = [
        "GPU_EXECUTION_INPUT_COMPILER",
        "WARP_CHECKED",
        "WARP_ORDERED",
        "WARP_FLOAT",
        "WARP_IMPORT_ROOTS",
        "WARP_GLOBALS",
    ]
    .map(|k| std::env::var(k).ok());
    // Recheck canonical paths even for cached plans. A symlink may have
    // changed its target without changing the bytes at the old path.
    if paths.is_empty()
        || paths
            .iter()
            .any(|p| !p.canonicalize().is_ok_and(|file| file == *p))
    {
        return None;
    }
    let key = serde_json::to_vec(&(warp_import::ENGINE_REVISION, flags, paths)).ok()?;
    Some(dir.join(format!("{kind}-{:x}.bin", Sha256::digest(key))))
}

impl Index {
    pub fn module(
        path: &Path,
        source: &str,
        dependencies: Vec<Dependency>,
        resolution: Resolution,
        primary: &std::collections::HashSet<PathBuf>,
    ) -> Self {
        let mut sources = BTreeMap::new();
        sources.insert(path.to_owned(), Sha256::digest(source).into());
        for dep in dependencies {
            // Directory inputs are fingerprinted by their own worker.
            if !primary.contains(&dep.path) {
                sources.insert(dep.path, Sha256::digest(dep.source).into());
            }
        }
        Self {
            sources,
            resolution,
            ..Self::default()
        }
    }

    pub fn merge(&mut self, other: Self) {
        self.registered |= other.registered;
        self.rows.extend(other.rows);
        self.sources.extend(other.sources);
        self.resolution.extend(other.resolution);
    }

    fn checksum(file: &Path, data: &[u8]) -> Option<[u8; 32]> {
        let mut hash = Sha256::new();
        hash.update(file.file_name()?.to_str()?);
        hash.update(data);
        Some(hash.finalize().into())
    }

    pub fn load(file: &Path, roots: Option<&str>) -> Option<Self> {
        if !file.symlink_metadata().ok()?.is_file() {
            return None;
        }
        let bytes = fs::read(file).ok()?;
        let (checksum, data) = bytes.split_at_checked(32)?;
        if checksum != Self::checksum(file, data)? {
            return None;
        }
        let index: Self = serde_json::from_slice(data).ok()?;
        if !index.resolution.current(roots) {
            return None;
        }
        for (path, hash) in &index.sources {
            if <[u8; 32]>::from(Sha256::digest(fs::read(path).ok()?)) != *hash {
                return None;
            }
        }
        Some(index)
    }

    pub fn save(&self, file: &Path) -> Option<()> {
        let data = serde_json::to_vec(self).ok()?;
        let mut temp = tempfile::NamedTempFile::new_in(file.parent()?).ok()?;
        temp.write_all(&Self::checksum(file, &data)?).ok()?;
        temp.write_all(&data).ok()?;
        temp.persist(file).ok()?;
        Some(())
    }
}
