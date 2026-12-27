// SPDX-License-Identifier: AGPL-3.0-only
//! Optional per-thread evidence of submitted, nonempty production kernel
//! invocations. A command merely recorded during capture is not a launch.
//! The caller synchronizes and validates numerical results separately.
use super::*;
use gpu_execution::checked::CompiledPath;
use pyo3::types::PyDict;
use std::time::{Duration, Instant};

struct Record {
    module: String,
    name: String,
    id: usize,
    generated: Option<String>,
    source: String,
    precision: &'static str,
    specialization: &'static str,
    launches: usize,
    skipped_launches: usize,
    skip_reason: Option<&'static str>,
    single_worker_launches: usize,
    cpu_blocks: bool,
    compiled: Option<CompiledPath>,
    retry: Option<gpu_execution::checked::DeviceRetry>,
    elapsed: Duration,
}
struct Trace {
    target: String,
    records: Vec<Record>,
    timing: bool,
}
thread_local! {
    static TRACE:RefCell<Option<Trace>>=const {RefCell::new(None)};
}

#[cfg(feature = "vulkan")]
pub(super) fn active() -> bool {
    let saved = TRACE.take();
    let enabled = saved.is_some();
    TRACE.set(saved);
    enabled
}

// Timing is deliberately opt-in. Waiting after each submission perturbs
// pipelining, so these samples belong in a separate diagnostic run.
pub(super) fn begin(contract: &binding::Contract, dims: &[usize]) -> Option<Instant> {
    begin_target(&contract.target, dims)
}

pub(super) fn begin_target(target: &str, dims: &[usize]) -> Option<Instant> {
    if !TRACE
        .try_with(|saved| saved.borrow().is_some())
        .unwrap_or(false)
    {
        return None;
    }
    gpu_execution::checked::take_compiled_path();
    gpu_execution::checked::take_device_retry();
    gpu_execution::checked::take_skip_reason();
    TRACE.with_borrow(|saved| {
        let trace = saved.as_ref()?;
        if trace.timing && trace.target == target && !dims.contains(&0) {
            Some(Instant::now())
        } else {
            None
        }
    })
}

pub(super) fn record(
    contract: &binding::Contract,
    dims: &[usize],
    precision: &'static str,
    specialization: &'static str,
    cpu_blocks: bool,
    elapsed: Option<Duration>,
) {
    record_program(
        &contract.target,
        &contract.meta,
        contract.id,
        None,
        dims,
        precision,
        specialization,
        cpu_blocks,
        elapsed,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record_program(
    target: &str,
    meta: &binding::KernelMeta,
    id: usize,
    generated: Option<&str>,
    dims: &[usize],
    precision: &'static str,
    specialization: &'static str,
    cpu_blocks: bool,
    elapsed: Option<Duration>,
) {
    let (module, key) = (meta.module.as_str(), meta.key.as_str());
    let Some(mut trace) = TRACE.take() else {
        return;
    };
    if trace.target == target && !dims.contains(&0) {
        let compiled = gpu_execution::checked::take_compiled_path();
        let retry = gpu_execution::checked::take_device_retry();
        let skip_reason = gpu_execution::checked::take_skip_reason();
        let launches = usize::from(skip_reason.is_none());
        let skipped_launches = usize::from(skip_reason.is_some());
        let single = usize::from(
            skip_reason.is_none()
                && dims.iter().all(|&n| n == 1)
                && !matches!(
                    compiled,
                    Some(CompiledPath::Queue(_) | CompiledPath::DirectQueue(_))
                ),
        );
        let mut found = false;
        for item in &mut trace.records {
            if item.id == id
                && item.generated.as_deref() == generated
                && item.module == module
                && item.skip_reason == skip_reason
                && item.compiled == compiled
                && item.retry == retry
                && item.name == key
                && item.specialization == specialization
                && item.source.as_str() == meta.source_path.as_str()
            {
                item.launches += launches;
                item.skipped_launches += skipped_launches;
                item.single_worker_launches += single;
                item.elapsed += elapsed.unwrap_or_default();
                found = true;
                break;
            }
        }
        if !found {
            trace.records.push(Record {
                module: module.into(),
                name: key.into(),
                id,
                generated: generated.map(str::to_owned),
                launches,
                skipped_launches,
                skip_reason,
                single_worker_launches: single,
                cpu_blocks,
                compiled,
                retry,
                elapsed: elapsed.unwrap_or_default(),
                source: meta.source_path.clone(),
                precision,
                specialization,
            });
        }
    }
    TRACE.set(Some(trace));
}

#[pyfunction(signature=(device=None, *, timing=false))]
fn start_kernel_trace(device: Option<&Bound<'_, PyAny>>, timing: bool) -> PyResult<()> {
    let target = device_name(device)?;
    let device = open(&target)?;
    if let Some(previous) = TRACE.take() {
        TRACE.set(Some(previous));
        return Err(value_error("a kernel trace is already active"));
    }
    if timing {
        device.synchronize().map_err(value_error)?;
    }
    TRACE.set(Some(Trace {
        target,
        timing,
        records: Vec::new(),
    }));
    Ok(())
}

#[pyfunction]
fn stop_kernel_trace(py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
    let Some(trace) = TRACE.take() else {
        return Err(value_error("no active kernel trace"));
    };
    // Completion is required for shader evidence. Recording a command
    // or creating a pipeline cannot by itself validate a dispatch.
    let device = open(&trace.target)?;
    device.synchronize().map_err(value_error)?;
    let backend = match device.target() {
        Target::Cpu => "cpu",
        Target::Cuda => "cuda",
        Target::Rocm => "rocm",
        _ => "vulkan",
    };
    let driver: Option<&str> = driver(&device);
    let mut sources: HashMap<String, Option<String>> = HashMap::new();
    let mut out = Vec::with_capacity(trace.records.len());
    for item in trace.records {
        let row = PyDict::new(py);
        if !sources.contains_key(&item.source) {
            let mut revision = warp_import::revision::source(std::path::Path::new(&item.source));
            let cache = MODULES
                .get_or_init(Default::default)
                .lock()
                .map_err(cache_error)?;
            if let (Some(unit), Ok(text)) = (
                cache.get(&item.source),
                std::fs::read_to_string(&item.source),
            ) {
                if !std::fs::canonicalize(&item.source).is_ok_and(|path| unit.current(&path, &text))
                {
                    revision = None;
                }
            } else {
                revision = None;
            }
            sources.insert(item.source.clone(), revision);
        }
        row.set_item("schema", 3)?;
        row.set_item("engine_commit", warp_import::ENGINE_REVISION)?;
        row.set_item(
            "source_commit",
            if item.generated.is_some() {
                None
            } else {
                sources[&item.source].as_deref()
            },
        )?;
        row.set_item("precision", item.precision)?;
        row.set_item("specialization", item.specialization)?;
        row.set_item("backend", backend)?;
        row.set_item("device", &trace.target)?;
        row.set_item("adapter", device.adapter())?;
        row.set_item("driver", driver)?;
        #[cfg(feature = "vulkan")]
        if let Some(adapter) = device.vulkan_adapter() {
            row.set_item("vendor_id", adapter.vendor_id)?;
            row.set_item("device_id", adapter.device_id)?;
            row.set_item("pci_bus_id", &adapter.pci_bus_id)?;
        }
        row.set_item("software", device.target() == Target::VulkanSoftware)?;
        if cfg!(cpu_reference_sums) {
            row.set_item("cpu_reference_sums", true)?;
        }
        row.set_item("completed", item.skip_reason.is_none())?;
        row.set_item("skipped_launches", item.skipped_launches)?;
        if let Some(reason) = item.skip_reason {
            row.set_item("outcome", "skipped")?;
            row.set_item("skip_reason", reason)?;
        } else {
            row.set_item("outcome", "completed")?;
        }
        row.set_item("module", item.module)?;
        row.set_item("name", item.name)?;
        row.set_item(
            "translation_id",
            item.generated
                .as_deref()
                .or_else(|| translation_stamp(item.id)),
        )?;
        if let Some(name) = super::requires_empty(item.id) {
            row.set_item("requires_empty", name)?;
        }
        let mode = if item.generated.is_some() || item.specialization == "adjoint" {
            "checked_parallel"
        } else {
            super::execution_mode(item.id)
        };
        if let Some(CompiledPath::Queue(width) | CompiledPath::DirectQueue(width)) = item.compiled {
            row.set_item("queue_workers", width)?;
        }
        if let Some(retry) = item.retry {
            row.set_item("retry_from", retry.schedule)?;
            row.set_item("retry_reason", retry.reason)?;
        }
        let path = match (mode, device.target()) {
            ("checked_parallel", _)
                if matches!(item.compiled, Some(CompiledPath::DirectQueue(_))) =>
            {
                "compiled_device_queue"
            }
            ("checked_parallel", _) if item.compiled == Some(CompiledPath::DeviceStructured) => {
                "compiled_device_structured"
            }
            ("checked_parallel", _) if matches!(item.compiled, Some(CompiledPath::Queue(_))) => {
                "checked_device_queue_interpreter"
            }
            ("ordered", _) => "ordered",
            ("standard", Target::Cpu) if item.compiled == Some(CompiledPath::StripedDots) => {
                "compiled_cpu_striped_dots"
            }
            (_, Target::Cpu) if item.compiled == Some(CompiledPath::Sparse) => {
                "compiled_cpu_sparse"
            }
            (_, Target::Cpu) if item.compiled == Some(CompiledPath::Stencil) => {
                "compiled_cpu_stencil"
            }
            (_, _) if item.compiled == Some(CompiledPath::Stencil) => "compiled_device_stencil",
            ("checked_parallel", Target::Cpu) if item.compiled == Some(CompiledPath::Rows) => {
                "compiled_cpu_rows"
            }
            ("checked_parallel", Target::Cpu) if item.compiled == Some(CompiledPath::Range) => {
                "compiled_cpu_range"
            }
            ("checked_parallel", Target::Cpu) if item.cpu_blocks => "checked_cpu_blocks",
            ("checked_parallel", Target::Cpu) => "checked_cpu_interpreter",
            ("checked_parallel", _) => "checked_device_interpreter",
            (_, Target::Cpu) => "compiled_cpu",
            _ => "compiled_device",
        };
        row.set_item("execution_mode", mode)?;
        let path = if item.skip_reason.is_some() {
            "skipped"
        } else {
            path
        };
        row.set_item("execution_path", path)?;
        row.set_item("single_worker_launches", item.single_worker_launches)?;
        if trace.timing {
            row.set_item("synchronized_wall_s", item.elapsed.as_secs_f64())?;
        }
        row.set_item("launches", item.launches)?;
        out.push(row.unbind());
    }
    Ok(out)
}
fn cache_error<T>(_: T) -> PyErr {
    value_error("module registry unavailable")
}
fn driver(device: &Device) -> Option<&str> {
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    if let Some(accel) = device.accelerator() {
        return accel.driver.as_deref();
    }
    let _ = device;
    None
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(start_kernel_trace, module)?)?;
    module.add_function(wrap_pyfunction!(stop_kernel_trace, module)?)?;
    Ok(())
}
