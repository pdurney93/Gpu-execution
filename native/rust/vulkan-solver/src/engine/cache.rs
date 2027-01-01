// SPDX-License-Identifier: AGPL-3.0-only
//! Per-user, device-specific Vulkan pipeline binaries. A missing, stale or
//! unreadable cache only changes compilation work. Never cache model data.
use super::Context;
use ash::vk;
use std::{
    collections::hash_map::DefaultHasher,
    fs,
    hash::{Hash, Hasher},
    io::{Read, Write},
    path::{Path, PathBuf},
};

const MAX_BYTES: usize = 64 << 20;
const HEADER: usize = 32;

fn checksum(bytes: &[u8]) -> u64 {
    let mut digest = DefaultHasher::new();
    digest.write(bytes);
    digest.finish()
}

fn compatible(bytes: &[u8], id: &[u8; 24]) -> bool {
    bytes.len() > HEADER + 8
        && bytes.len() <= MAX_BYTES
        && bytes[..4] == (HEADER as u32).to_le_bytes()
        && bytes[4..8] == 1u32.to_le_bytes()
        && bytes[8..HEADER] == *id
        && bytes[bytes.len() - 8..] == checksum(&bytes[..bytes.len() - 8]).to_le_bytes()
}

fn directory() -> Option<PathBuf> {
    if let Some(root) = std::env::var_os("DW_VK_PIPELINE_CACHE") {
        if root.is_empty() || root == "0" {
            return None;
        }
        return Some(root.into());
    }
    if cfg!(target_os = "linux") {
        if let Some(dir) = std::env::var_os("XDG_CACHE_HOME") {
            let path = PathBuf::from(dir);
            if path.is_absolute() {
                return Some(path.join("gpu-execution"));
            }
        }
        let home = PathBuf::from(std::env::var_os("HOME")?);
        if home.is_absolute() {
            return Some(home.join(".cache/gpu-execution"));
        }
    }
    None
}

pub(super) fn path(c: &Context, shaders: &[(&str, &[u8], Option<u32>)]) -> Option<PathBuf> {
    let dir = directory()?;
    let mut digest = DefaultHasher::new();
    (c.driver, c.cache_id, usize::BITS, shaders).hash(&mut digest);
    Some(dir.join(format!("fvm-v1-{:016x}.bin", digest.finish())))
}

pub(super) unsafe fn restore(c: &mut Context, path: &Path) -> Option<usize> {
    let file = fs::File::open(path).ok()?;
    let mut data = Vec::new();
    file.take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut data)
        .ok()?;
    if !compatible(&data, &c.cache_id) {
        return None;
    }
    let len = data.len() - 8;
    // The cache directory is local to the user, like the driver's own
    // binary cache. The trailer detects accidental truncation/corruption.
    let info = vk::PipelineCacheCreateInfo::default().initial_data(&data[..len]);
    let cache = c.device.create_pipeline_cache(&info, None).ok()?;
    c.device.destroy_pipeline_cache(c.cache, None);
    c.cache = cache;
    Some(len)
}

pub(super) unsafe fn save(c: &Context, path: &Path) -> Option<usize> {
    let data = c.device.get_pipeline_cache_data(c.cache).ok()?;
    if data.len() <= HEADER || data.len() + 8 > MAX_BYTES {
        return None;
    }
    fs::create_dir_all(path.parent()?).ok()?;
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut options = fs::OpenOptions::new();
    options.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&tmp).ok()?;
    let result = file
        .write_all(&data)
        .and(file.write_all(&checksum(&data).to_le_bytes()));
    drop(file);
    if result.is_err() || fs::rename(&tmp, path).is_err() {
        let _ = fs::remove_file(tmp);
        return None;
    }
    Some(data.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_truncated_corrupt_or_foreign_binary() {
        let mut data = Vec::from(32u32.to_le_bytes());
        data.extend(1u32.to_le_bytes());
        data.extend([7; 24]);
        data.extend([55; 13]);
        data.extend(checksum(&data).to_le_bytes());
        assert!(compatible(&data, &[7; 24]));
        assert!(!compatible(&data, &[8; 24]));
        for n in 0..data.len() {
            assert!(!compatible(&data[..n], &[7; 24]));
        }
        data[35] ^= 1;
        assert!(!compatible(&data, &[7; 24]));
    }
}
