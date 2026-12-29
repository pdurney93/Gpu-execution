// SPDX-License-Identifier: AGPL-3.0-only
//! Only data is loaded. No executable shaders or arbitrary launch expressions.
use super::{Family, Precision, Strategy};
use crate::{accelerator::Accelerator, vulkan::Limits, Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    env,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

const VERSION: u32 = 2;
const MAX_BYTES: u64 = 2 * 1024 * 1024;
const OWNER: &str = "gpu-execution/vulkan-tuning";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[cfg_attr(test, derive(Default))]
pub struct Hardware {
    pub selector: String,
    pub name: String,
    pub kind: String,
    pub software: bool,
    pub vendor: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub pci_bus_id: String,
    pub driver: String,
    pub backend: String,
    pub compiler: String,
    pub runtime: String,
    pub fingerprint: String,
    pub device_local_heap_bytes: Option<u64>,
    pub max_allocation_bytes: u64,
    pub vector_registers: Option<u32>,
    pub multiprocessors: Option<u32>,
    pub load_width: u32,
    pub fp32: bool,
    pub fp64: bool,
    pub int64: bool,
    pub limits: Limits,
}
impl Hardware {
    pub(super) fn identify(gpu: &Accelerator) -> Option<Self> {
        let card = gpu.adapter.as_ref()?;
        let props = gpu.client.properties();
        Some(Self {
            selector: card.selector.clone(),
            name: card.name.clone(),
            kind: format!("{:?}", card.kind),
            software: card.software(),
            vendor: card.vendor().to_owned(),
            vendor_id: card.vendor_id,
            device_id: card.device_id,
            pci_bus_id: card.pci_bus_id.clone(),
            driver: card.driver.clone(),
            backend: "Vulkan / CubeCL 0.11.4 / SPIR-V".into(),
            compiler: env!("GPU_EXECUTION_COMPILER").into(),
            runtime: env!("GPU_EXECUTION_RUNTIME").into(),
            fingerprint: props.identity.fingerprint.clone(),
            device_local_heap_bytes: props.memory.max_memory(),
            max_allocation_bytes: props
                .memory
                .max_page_size
                .min(card.limits.max_buffer_bytes)
                .min(card.limits.max_binding_bytes),
            vector_registers: props.hardware.vector_register_count,
            multiprocessors: props.hardware.num_streaming_multiprocessors,
            load_width: props.hardware.load_width,
            fp32: true,
            fp64: gpu.supports_f64,
            int64: gpu.supports_i64,
            limits: card.limits.clone(),
        })
    }
    fn file_name(&self) -> Result<String> {
        let mut tag = 0xcbf29ce484222325u64;
        for byte in serde_json::to_vec(self).map_err(invalid)? {
            tag = (tag ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
        let class = if self.software {
            "software"
        } else {
            "hardware"
        };
        Ok(format!("v{VERSION}-{class}-{tag:016x}.json"))
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Size {
    Tiny,
    Small,
    Medium,
    Large,
    Huge,
}
impl Size {
    pub fn of(n: usize) -> Self {
        match n {
            0..=128 => Self::Tiny,
            129..=16384 => Self::Small,
            16385..=262144 => Self::Medium,
            262145..=2097152 => Self::Large,
            _ => Self::Huge,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Workload {
    pub family: Family,
    pub precision: Precision,
    pub rank: u8,
    pub size: Size,
    pub kernel: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Choice {
    pub workload: Workload,
    pub strategy: Strategy,
    pub elements: usize,
    pub baseline_s: f64,
    pub selected_s: f64,
    pub tested: u32,
    pub exhaustive: bool,
    pub max_abs_error: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    owner: String,
    version: u32,
    pub hardware: Hardware,
    pub choices: Vec<Choice>,
}

fn invalid(_: serde_json::Error) -> String {
    "invalid tuning profile".into()
}
impl Profile {
    pub(super) fn empty(hardware: Hardware) -> Self {
        Self {
            owner: OWNER.into(),
            version: VERSION,
            hardware,
            choices: Vec::new(),
        }
    }
    pub(super) fn index(&self, card: &Hardware) -> Result<BTreeMap<Workload, Strategy>> {
        if self.owner != OWNER
            || self.version != VERSION
            || self.hardware != *card
            || self.choices.len() > 4096
        {
            return Err("incompatible tuning profile".into());
        }
        let mut index = BTreeMap::new();
        for c in &self.choices {
            let key = c.workload;
            c.strategy.validate(&card.limits)?;
            if !(1..=3).contains(&key.rank)
                || c.elements == 0
                || c.elements > i32::MAX as usize
                || Size::of(c.elements) != key.size
                || c.tested == 0
                || c.max_abs_error != 0.
                || !c.baseline_s.is_finite()
                || !c.selected_s.is_finite()
                || c.baseline_s <= 0.
                || c.selected_s <= 0.
                || (matches!(key.precision, Precision::F64 | Precision::Mixed) && !card.fp64)
                || (key.rank < 3 && c.strategy.group[2] > 1)
                || (key.rank < 2 && c.strategy.group[1] > 1)
                || (key.family == Family::Atomic && c.strategy.items > 1)
                || (key.family == Family::OrderedFold
                    && (key.kernel.is_some()
                        || key.rank != 1
                        || key.precision != Precision::F64
                        || key.size == Size::Tiny
                        || !matches!(c.strategy.group, [32 | 64 | 128, 1, 1])
                        || c.strategy.items != 1))
                || (matches!(key.family, Family::Checked | Family::StructuredGather)
                    && (key.kernel.is_some()
                        || key.rank != 1
                        || key.precision != Precision::F64
                        || key.size == Size::Huge
                        || c.strategy.items != 1))
                || (matches!(key.family, Family::CompiledQueue | Family::WorkQueue)
                    && (key.kernel.is_some()
                        || key.rank != 1
                        || key.precision != Precision::F64
                        || !matches!(key.size, Size::Small | Size::Medium | Size::Large)
                        || c.strategy != Strategy::default()
                            && (c.strategy.queue_geometry().is_none()
                                || c.strategy.batch > card.limits.max_groups_per_axis)))
                || (!matches!(
                    key.family,
                    Family::Graph | Family::CompiledQueue | Family::WorkQueue
                ) && c.strategy.batch != Strategy::DEFAULT_BATCH)
                || (key.family == Family::Graph
                    && (key.kernel.is_some()
                        || key.rank != 1
                        || key.precision != Precision::Integer
                        || c.strategy != Strategy::batched(c.strategy.batch)))
                || (matches!(
                    key.family,
                    Family::SumTail | Family::PairTail | Family::Readback
                ) && (key.rank != 1
                    || key.size != Size::Tiny
                    || key.kernel.is_some()
                    || (key.family == Family::Readback && c.elements != 1)
                    || !matches!(key.precision, Precision::F32 | Precision::F64)
                    || (c.strategy != Strategy::default()
                        && c.strategy
                            != match key.family {
                                Family::Readback => Strategy::paired_reads(),
                                _ => Strategy::linear(1, 1),
                            })))
                || index.insert(key, c.strategy).is_some()
            {
                return Err("invalid or duplicate tuning measurement".into());
            }
        }
        Ok(index)
    }
}

pub(super) fn directory() -> Option<PathBuf> {
    if let Some(dir) = env::var_os("GPU_EXECUTION_TUNING_DIR") {
        let dir = PathBuf::from(dir);
        return dir.is_absolute().then_some(dir);
    }
    for key in ["XDG_CACHE_HOME", "LOCALAPPDATA", "HOME"] {
        if let Some(os) = env::var_os(key) {
            let mut dir = PathBuf::from(os);
            if dir.is_absolute() {
                if key == "HOME" {
                    dir.push(".cache");
                }
                return Some(dir.join("gpu-execution").join("tuning"));
            }
        }
    }
    None
}
fn io_error(e: std::io::Error) -> String {
    format!("tuning cache I/O error ({:?})", e.kind())
}

pub(super) fn read(dir: &Path, card: &Hardware) -> Result<Option<Profile>> {
    let path = dir.join(card.file_name()?);
    let info = match fs::symlink_metadata(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io_error(e)),
        Ok(v) => v,
    };
    if !info.is_file()
        || info.len() > MAX_BYTES
        || !fs::symlink_metadata(dir).map_err(io_error)?.is_dir()
    {
        return Err("refusing nonregular or oversized tuning profile".into());
    }
    let file = File::open(path).map_err(io_error)?;
    let profile: Profile = serde_json::from_reader(file.take(MAX_BYTES + 1)).map_err(invalid)?;
    profile.index(card)?;
    Ok(Some(profile))
}

/// Merge after measuring, under an OS lock. Invalid or foreign files are
/// never replaced, including during reset. Temporary files stay adjacent.
pub(super) fn store(
    dir: &Path,
    card: &Hardware,
    added: Vec<Choice>,
    reset: bool,
) -> Result<Profile> {
    fs::create_dir_all(dir).map_err(io_error)?;
    if !fs::symlink_metadata(dir).map_err(io_error)?.is_dir() {
        return Err("expected a tuning directory".into());
    }
    let lock_path = dir.join("profiles.lock");
    if let Ok(info) = fs::symlink_metadata(&lock_path) {
        if !info.is_file() {
            return Err("expected a regular profile lock".into());
        }
    }
    let lock = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock_path)
        .map_err(io_error)?;
    lock.try_lock()
        .map_err(|_| "another process is updating tuning profiles")?;
    let prior = read(dir, card)?;
    let exists = prior.is_some();
    let mut result = prior.unwrap_or_else(|| Profile::empty(card.clone()));
    if reset {
        result.choices.clear();
    }
    for choice in added {
        result.choices.retain(|old| old.workload != choice.workload);
        result.choices.push(choice);
    }
    result.choices.sort_by_key(key);
    result.index(card)?;
    let bytes = serde_json::to_vec(&result).map_err(invalid)?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err("tuning profile full".into());
    }
    let mut file = NamedTempFile::new_in(dir).map_err(io_error)?;
    file.write_all(&bytes).map_err(io_error)?;
    file.as_file().sync_all().map_err(io_error)?;
    let path = dir.join(card.file_name()?);
    let saved = if exists {
        file.persist(path)
    } else {
        file.persist_noclobber(path)
    };
    saved.map_err(|e| io_error(e.error))?;
    Ok(result)
}
fn key(c: &Choice) -> Workload {
    c.workload
}

#[cfg(test)]
mod tests {
    use super::*;
    fn card() -> Hardware {
        Hardware {
            selector: "vulkan-software".into(),
            software: true,
            fp64: true,
            limits: Limits {
                workgroup_size: [256, 256, 64],
                max_invocations: 256,
                max_groups_per_axis: 65535,
                ..Default::default()
            },
            ..Default::default()
        }
    }
    fn sample() -> Choice {
        Choice {
            workload: Workload {
                family: Family::Stencil2d,
                precision: Precision::F64,
                rank: 2,
                size: Size::Small,
                kernel: None,
            },
            strategy: Strategy::tile(8, 8, 1),
            elements: 10201,
            baseline_s: 0.02,
            selected_s: 0.015,
            tested: 3,
            exhaustive: false,
            max_abs_error: 0.,
        }
    }

    #[test]
    fn profile_identity_and_independent_updates() -> Result<()> {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let a = card();
        let first = sample();
        let mut second = sample();
        second.workload.kernel = Some(123);
        second.strategy = Strategy::linear(64, 1);
        store(dir, &a, vec![first], false)?;
        store(dir, &a, vec![second], false)?;
        let current = read(dir, &a)?.unwrap();
        assert_eq!(current.choices.len(), 2);
        let mut newer = a.clone();
        newer.driver = "new driver".into();
        let mut physical = a.clone();
        physical.software = false;
        let mut changed = a.clone();
        changed.runtime = "new runtime".into();
        for card in [newer, physical, changed] {
            assert!(read(dir, &card)?.is_none());
            assert!(current.index(&card).is_err());
        }
        let mut invalid = sample();
        invalid.strategy = Strategy::linear(512, 1);
        assert!(store(dir, &a, vec![invalid], false).is_err());
        assert_eq!(read(dir, &a)?.unwrap().choices.len(), 2);
        store(dir, &a, vec![], true)?;
        assert!(read(dir, &a)?.unwrap().choices.is_empty());
        Ok(())
    }
    #[test]
    fn short_loops_do_not_override_numerical_launches() -> Result<()> {
        assert_eq!(Size::of(128), Size::Tiny);
        assert_eq!(Size::of(129), Size::Small);
        let card = card();
        let mut profile = Profile::empty(card.clone());
        let mut choice = sample();
        choice.strategy = Strategy::batched(4);
        profile.choices.push(choice);
        assert!(profile.index(&card).is_err());
        let invalid = profile.choices.first_mut().unwrap();
        invalid.workload.family = Family::Graph;
        invalid.workload.rank = 1;
        invalid.workload.precision = Precision::Integer;
        assert!(profile.index(&card).is_ok());
        profile.choices[0].strategy = Strategy::linear(64, 1);
        assert!(profile.index(&card).is_err());
        let readback = &mut profile.choices[0];
        readback.workload.family = Family::Readback;
        readback.workload.size = Size::Tiny;
        readback.workload.precision = Precision::F32;
        readback.elements = 1;
        readback.strategy = Strategy::paired_reads();
        assert!(profile.index(&card).is_ok());
        profile.choices[0].elements = 2;
        assert!(profile.index(&card).is_err());
        profile.choices[0].elements = 1;
        profile.choices[0].strategy = Strategy::linear(128, 2);
        assert!(profile.index(&card).is_err());
        Ok(())
    }
    #[test]
    fn checked_profiles_only_change_linear_workgroup_width() {
        let card = card();
        let mut profile = Profile::empty(card.clone());
        for family in [Family::Checked, Family::StructuredGather] {
            let mut entry = sample();
            entry.workload.family = family;
            entry.workload.rank = 1;
            entry.strategy = Strategy::linear(64, 1);
            profile.choices.push(entry);
            assert!(profile.index(&card).is_ok());
            profile.choices[0].strategy = Strategy::linear(64, 2);
            assert!(profile.index(&card).is_err());
            profile.choices[0].strategy = Strategy::linear(64, 1);
            profile.choices[0].workload.precision = Precision::F32;
            assert!(profile.index(&card).is_err());
            profile.choices.clear();
        }
    }
    #[test]
    fn queue_profiles_require_bounded_linear_groups() {
        let card = card();
        let mut profile = Profile::empty(card.clone());
        let mut entry = sample();
        entry.workload.family = Family::CompiledQueue;
        entry.workload.rank = 1;
        entry.strategy = Strategy::queue(64, 4);
        profile.choices.push(entry);
        assert!(profile.index(&card).is_ok());
        for strategy in [
            Strategy::queue(256, 32),
            Strategy::linear(64, 2),
            Strategy::tile(8, 8, 1),
        ] {
            profile.choices[0].strategy = strategy;
            assert!(profile.index(&card).is_err());
        }
        profile.choices[0].strategy = Strategy::default();
        assert!(profile.index(&card).is_ok());
        profile.choices[0].workload.precision = Precision::F32;
        assert!(profile.index(&card).is_err());
    }
    #[test]
    fn reset_preserves_foreign_files_and_symlinks() -> Result<()> {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let a = card();
        let file = dir.join(a.file_name()?);
        fs::write(&file, b"unrelated").unwrap();
        assert!(store(dir, &a, vec![], true).is_err());
        assert_eq!(fs::read(&file).unwrap(), b"unrelated");
        #[cfg(unix)]
        {
            let other = dir.join("other");
            fs::rename(&file, &other).unwrap();
            std::os::unix::fs::symlink(&other, &file).unwrap();
            assert!(store(dir, &a, vec![sample()], false).is_err());
            assert_eq!(fs::read(&other).unwrap(), b"unrelated");
            assert!(file.is_symlink());
        }
        Ok(())
    }
}
