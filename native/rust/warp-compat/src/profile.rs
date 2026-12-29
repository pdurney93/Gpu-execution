// SPDX-License-Identifier: AGPL-3.0-only
//! Optional enqueue-side accounting. No stream waits or changes to fusion,
//! validation, compiled dispatch or predicate scheduling.
use super::*;
use gpu_execution::DeviceStats;
use std::time::Instant;

type Counts = HashMap<&'static str, u64>;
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
    PROFILE
        .take()
        .ok_or_else(|| value_error("no execution profile"))
}

pub(super) struct Sample {
    start: Instant,
    before: DeviceStats,
    binding_ns: u64,
}
pub(super) fn begin(device: &Device) -> Option<Sample> {
    if !PROFILE.with_borrow(Option::is_some) {
        return None;
    }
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

    pub fn finish(self, device: &Device, name: &str, n: usize) {
        let elapsed = self.start.elapsed().as_nanos() as u64;
        let after = device.stats();
        PROFILE.with_borrow_mut(|recording| {
            let Some(records) = recording else { return };
            let row = records.entry(format!("{name}/{n}")).or_default();
            *row.entry("calls").or_default() += 1;
            *row.entry("binding_ns").or_default() += self.binding_ns;
            *row.entry("host_ns").or_default() += elapsed;
            macro_rules! count {
                ($($field:ident),*) => {
                    $(*row.entry(stringify!($field)).or_default() +=
                        (after.$field - self.before.$field) as u64;)*
                }
            }
            count!(
                dispatches,
                synchronizations,
                d2h_count,
                d2h_bytes,
                d2d_bytes,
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
