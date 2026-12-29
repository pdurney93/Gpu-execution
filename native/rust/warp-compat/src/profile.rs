// SPDX-License-Identifier: AGPL-3.0-only
//! Optional enqueue-side accounting. No stream waits or changes to fusion,
//! validation, compiled dispatch or predicate scheduling.
use super::*;
use gpu_execution::checked::{self, CompiledPath};
use gpu_execution::DeviceStats;
use std::time::Instant;

type Counts = HashMap<String, u64>;
type Samples = HashMap<String, Counts>;

thread_local! {
    static PROFILE: RefCell<Option<Samples>> = const { RefCell::new(None) };
}

#[pyfunction]
fn start_execution_profile() -> PyResult<()> {
    PROFILE.with_borrow_mut(|recording| {
        if recording.is_some() {
            return Err(value_error("already profiling execution"));
        }
        *recording = Some(HashMap::new());
        Device::time_execution(true);
        Ok(())
    })
}

#[pyfunction]
fn stop_execution_profile() -> PyResult<Samples> {
    Device::time_execution(false);
    checked::expansion::cancel();
    PROFILE
        .take()
        .ok_or_else(|| value_error("no execution profile"))
}

pub(crate) fn active() -> bool {
    PROFILE.with_borrow(Option::is_some)
}

#[cfg(feature = "vulkan")]
pub(crate) fn sequence(name: &str, n: usize, count: u64, issued: usize, gated: bool) {
    PROFILE.with_borrow_mut(|recording| {
        let Some(records) = recording else { return };
        let row = records.entry(format!("{name}/{n}")).or_default();
        for (key, value) in [
            ("calls", count),
            ("path_sequence", count),
            ("sequence_gated", if gated { count } else { 0 }),
            ("sequence_dispatches", issued as u64 * count),
            ("dispatches", issued as u64 * count),
            ("sequence_fused", if issued == 0 { count } else { 0 }),
        ] {
            *row.entry(key.into()).or_default() += value;
        }
    });
}

#[cfg(feature = "vulkan")]
pub(crate) fn boundary(name: &str, reason: &'static str) {
    PROFILE.with_borrow_mut(|recording| {
        if let Some(records) = recording {
            let row = records.entry(format!("@boundary/{name}")).or_default();
            for key in ["calls", reason] {
                *row.entry(key.into()).or_default() += 1;
            }
        }
    });
}

/// Count abandoned attempts separately. They consume resources but do not
/// represent additional logical launches or an interpreter fallback.
#[cfg(feature = "vulkan")]
pub(crate) struct TrialProfile(Option<Samples>);

#[cfg(feature = "vulkan")]
impl TrialProfile {
    pub(crate) fn start() -> Self {
        Self(PROFILE.with_borrow_mut(|profile| profile.as_mut().map(std::mem::take)))
    }

    pub(crate) fn finish(self, accepted: bool) {
        let Some(mut saved) = self.0 else { return };
        PROFILE.with_borrow_mut(|profile| {
            let Some(rows) = profile else { return };
            for (name, fields) in rows.drain() {
                let label = if accepted {
                    name
                } else {
                    format!("@discarded/{name}")
                };
                let row = saved.entry(label).or_default();
                for (key, value) in fields {
                    let peak = key.starts_with("max_");
                    let counter = row.entry(key).or_default();
                    if peak {
                        *counter = (*counter).max(value);
                    } else {
                        *counter += value;
                    }
                }
            }
            *rows = saved;
        });
    }
}

pub(super) struct Sample {
    start: Instant,
    before: DeviceStats,
    binding_ns: u64,
}
pub(super) fn begin(device: &Device) -> Option<Sample> {
    if !active() {
        return None;
    }
    checked::take_compiled_path();
    checked::take_device_retry();
    checked::take_skip_reason();
    checked::expansion::begin(device);
    Some(Sample {
        start: Instant::now(),
        before: device.stats(),
        binding_ns: 0,
    })
}
impl Sample {
    pub fn bound(&mut self) {
        self.binding_ns = self.start.elapsed().as_nanos() as u64;
    }

    pub fn finish(
        self,
        device: &Device,
        name: &str,
        n: usize,
        program: &checked::Program<'_>,
        sequence: Option<&'static str>,
    ) {
        let elapsed = self.start.elapsed().as_nanos() as u64;
        let after = device.stats();
        PROFILE.with_borrow_mut(|recording| {
            let Some(records) = recording else { return };
            let row = records.entry(format!("{name}/{n}")).or_default();
            for (key, value) in checked::expansion::finish(device) {
                *row.entry(key).or_default() += value;
            }
            if let Some(reason) = sequence {
                *row.entry(reason.into()).or_default() += 1;
            }
            let dims = program.profile_dimensions();
            for (key, size) in ["max_instructions", "max_registers", "max_window"]
                .into_iter()
                .zip(dims)
            {
                let high = row.entry(key.into()).or_default();
                *high = (*high).max(size);
            }
            let (compiled, retry, skipped) = checked::dispatch_evidence();
            let path = match compiled {
                _ if skipped.is_some() => "path_skipped",
                Some(CompiledPath::Queue(_)) => "path_queue",
                Some(CompiledPath::DirectQueue(_)) => "path_direct_queue",
                Some(CompiledPath::DeviceStructured) => "path_structured",
                Some(CompiledPath::StripedDots) => "path_striped_dots",
                Some(CompiledPath::Sparse) => "path_sparse",
                Some(CompiledPath::Stencil) => "path_stencil",
                Some(CompiledPath::Rows) => "path_rows",
                Some(CompiledPath::Range) => "path_range",
                None => "path_interpreted",
            };
            *row.entry(path.into()).or_default() += 1;
            if let Some(retry) = retry {
                *row.entry(retry.reason.into()).or_default() += 1;
            }
            *row.entry("calls".into()).or_default() += 1;
            *row.entry("binding_ns".into()).or_default() += self.binding_ns;
            *row.entry("host_ns".into()).or_default() += elapsed;
            macro_rules! count {
                ($($field:ident),*) => {
                    $(*row.entry(stringify!($field).into()).or_default() +=
                        (after.$field - self.before.$field) as u64;)*
                }
            }
            count!(
                dispatches,
                synchronizations,
                d2h_count,
                d2h_bytes,
                d2d_bytes,
                d2d_count,
                validation_dispatches,
                predicate_dispatches,
                indirect_submissions,
                replay_evictions,
                h2d_count,
                h2d_bytes,
                resident_hits,
                resident_misses,
                parameter_lookup_ns,
                parameter_upload_ns,
                proof_lookup_ns,
                checked_shader_ns,
                replay_hits,
                replay_misses,
                replay_dynamic_access,
                replay_unsupported_binding,
                replay_scatter_fallback
            );
        });
    }
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(start_execution_profile, module)?)?;
    module.add_function(wrap_pyfunction!(stop_execution_profile, module)?)?;
    Ok(())
}
