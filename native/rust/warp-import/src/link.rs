// SPDX-License-Identifier: AGPL-3.0-only
//! Reuse the build's binding decisions only for the same source tree.
//! Keep buffer references, Python objects and mutable state out of the index.
use crate::{Audit, Dependency, Finding, Resolution, Result, Translation};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, path::PathBuf};

#[derive(Clone, Serialize, Deserialize)]
pub struct RecordChoice {
    pub parameter: String,
    pub class: String,
    pub origin: PathBuf,
    pub compiled: Result<usize>,
}

#[derive(Default, Serialize, Deserialize)]
pub struct Bindings {
    pub factories: BTreeMap<String, (String, BTreeMap<i32, usize>)>,
    pub choices: BTreeMap<String, Vec<RecordChoice>>,
    pub registry: BTreeMap<String, Result<usize>>,
}

pub struct Module {
    pub bindings: Bindings,
    pub dependencies: Vec<Dependency>,
    pub resolution: Resolution,
}

#[derive(Serialize, Deserialize)]
pub struct Snapshot {
    source: [u8; 32],
    dependencies: Vec<(PathBuf, [u8; 32])>,
    resolution: Resolution,
    bindings: Bindings,
}

impl Module {
    /// Build and fallback linking share overload selection and diagnostics.
    pub fn link(
        audit: Audit,
        default_precision: bool,
        mut select: impl FnMut(&Finding) -> bool,
        mut lookup: impl FnMut(Translation) -> Option<usize>,
    ) -> Self {
        let mut bindings = Bindings::default();
        for record in audit.overloads {
            let finding = record.finding;
            let selected = select(&finding);
            let compiled = finding.result.and_then(|t| {
                if selected {
                    if let Some(id) = lookup(t) {
                        return Ok(id);
                    }
                }
                Err("record overload changed, rebuild the extension".into())
            });
            bindings
                .choices
                .entry(finding.name)
                .or_default()
                .push(RecordChoice {
                    parameter: record.parameter,
                    class: record.class,
                    origin: record.origin,
                    compiled,
                });
        }
        for f in audit.findings {
            let selected = select(&f);
            let status = f.result.and_then(|t| {
                let mut cases = BTreeMap::new();
                let factory = t.factory.as_ref().map(|(parameter, first, variants)| {
                    if selected {
                        for (value, variant) in variants {
                            if let Some(id) = lookup(variant.clone()) {
                                cases.insert(*value, id);
                            }
                        }
                    }
                    (parameter.clone(), *first)
                });
                let id = selected.then(|| lookup(t)).flatten();
                if let Some((parameter, first)) = factory {
                    if let Some(id) = id {
                        cases.insert(first, id);
                    }
                    bindings
                        .factories
                        .insert(f.name.clone(), (parameter, cases));
                }
                id.ok_or_else(|| {
                    if default_precision {
                        "source is new or changed, rebuild this project's extension".into()
                    } else {
                        "WP_FLOAT differs from this build, rebuild with the application's precision"
                            .into()
                    }
                })
            });
            use std::collections::btree_map::Entry;
            match bindings.registry.entry(f.name) {
                Entry::Occupied(mut duplicate) => {
                    bindings.choices.remove(duplicate.key());
                    let _ = duplicate.insert(Err("ambiguous kernel declaration".into()));
                }
                Entry::Vacant(slot) => {
                    slot.insert(status);
                }
            }
        }
        Self {
            bindings,
            dependencies: audit.dependencies,
            resolution: audit.resolution,
        }
    }

    pub fn snapshot(self, source: &str) -> Snapshot {
        Snapshot {
            source: Sha256::digest(source).into(),
            dependencies: self
                .dependencies
                .into_iter()
                .map(|d| (d.path, Sha256::digest(d.source).into()))
                .collect(),
            resolution: self.resolution,
            bindings: self.bindings,
        }
    }

    pub fn restore(bytes: &[u8], source: &str, roots: Option<&str>) -> Option<Self> {
        let data: Snapshot = serde_json::from_slice(bytes).ok()?;
        if data.source != <[u8; 32]>::from(Sha256::digest(source))
            || !data.resolution.current(roots)
        {
            return None;
        }
        let mut dependencies = Vec::with_capacity(data.dependencies.len());
        for (path, digest) in data.dependencies {
            let source = std::fs::read_to_string(&path).ok()?;
            if digest != <[u8; 32]>::from(Sha256::digest(&source)) {
                return None;
            }
            dependencies.push(Dependency { path, source });
        }
        Some(Self {
            bindings: data.bindings,
            dependencies,
            resolution: data.resolution,
        })
    }
}

impl Snapshot {
    /// Translate insertion positions to the final sorted registry indices.
    pub fn encode(mut self, ids: &[usize]) -> Result<Vec<u8>> {
        for id in self.bindings.registry.values_mut().flatten() {
            *id = ids[*id];
        }
        for choice in self.bindings.choices.values_mut().flatten() {
            if let Ok(id) = &mut choice.compiled {
                *id = ids[*id];
            }
        }
        for (_, cases) in self.bindings.factories.values_mut() {
            for id in cases.values_mut() {
                *id = ids[*id];
            }
        }
        serde_json::to_vec(&self).map_err(|e| e.to_string())
    }
}
