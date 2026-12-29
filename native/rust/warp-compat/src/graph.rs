// SPDX-License-Identifier: AGPL-3.0-only
//! Ordered replay of Rust dispatches. Callbacks are used only to record a
//! branch. Simple Vulkan branches use device-controlled indirect grids.
//! Other conditions use an explicit scalar read before executing one plan.
#[cfg(feature = "vulkan")]
#[path = "indirect.rs"]
mod indirect;
#[cfg(feature = "vulkan")]
#[path = "sequence.rs"]
mod sequence;
use super::*;
use pyo3::types::PyDict;
use std::{cell::RefCell, rc::Rc, time::Instant};

// Per recording thread. Counting a predicate read here avoids changing the
// dispatch path, unlike the exact kernel trace which expands fused commands.
#[derive(Default)]
struct Counters {
    captures: u64,
    capture_ns: u64,
    replays: u64,
    replay_ns: u64,
    condition_reads: u64,
    condition_ns: u64,
    indirect_branches: u64,
    skipped_conditions: u64,
    sequence_invalidations: u64,
    sequence_replays: u64,
    sequence_dispatches: u64,
    pointwise_recorded_savings: u64,
    pointwise_replay_savings: u64,
    sequence_captures: u64,
    transaction_batches: u64,
    transaction_launches: u64,
    transaction_retries: u64,
}
thread_local! {
    static COUNTERS: RefCell<Counters> = RefCell::default();
}
#[pyfunction]
fn graph_stats() -> HashMap<&'static str, u64> {
    COUNTERS.with_borrow(|c| HashMap::from([
        ("captures", c.captures),
        ("capture_ns", c.capture_ns),
        ("replays", c.replays),
        ("replay_ns", c.replay_ns),
        ("condition_reads", c.condition_reads),
        ("condition_ns", c.condition_ns),
        ("indirect_branches", c.indirect_branches),
        ("skipped_conditions", c.skipped_conditions),
        ("sequence_invalidations", c.sequence_invalidations),
        ("sequence_replays", c.sequence_replays),
        ("sequence_dispatches", c.sequence_dispatches),
        ("pointwise_recorded_savings", c.pointwise_recorded_savings),
        ("pointwise_replay_savings", c.pointwise_replay_savings),
        ("sequence_captures", c.sequence_captures),
        ("transaction_batches", c.transaction_batches),
        ("transaction_launches", c.transaction_launches),
        ("transaction_retries", c.transaction_retries),
    ]))
}

type Plan = Rc<[Op]>;
pub(super) fn transfer(op: records::Transfer) -> PyResult<()> {
    append(&op.target.clone(), Op::Transfer(Box::new(op)))
}
pub(super) fn generated(py: Python<'_>, cmd: generated::Command) -> PyResult<()> {
    let target = cmd.target.clone();
    let mut recording = RECORD.take().ok_or_else(no_capture)?;
    let result = (|| {
        if recording.target != target {
            return Err(value_error(
                "operation belongs to a different capture device",
            ));
        }
        let ops = &mut recording.operations;
        if let Some(Op::Generated(left)) = ops.last() {
            if std::env::var_os("GPU_EXECUTION_FUSION").is_none_or(|s| s != "0") {
                if let Some(joined) = left.fuse(py, &cmd)? {
                    let Some(Op::Generated(first)) = ops.pop() else {
                        unreachable!()
                    };
                    ops.push(Op::Pair(first, Box::new(cmd), Box::new(joined)));
                    return Ok(());
                }
            }
        }
        ops.push(Op::Generated(Box::new(cmd)));
        Ok(())
    })();
    RECORD.set(Some(recording));
    result
}
fn finalize(ops: Vec<Op>) -> Plan {
    #[cfg(feature = "vulkan")]
    if matches!(
        std::env::var("GPU_EXECUTION_SEQUENCES").as_deref(),
        Ok("auto" | "on") | Err(std::env::VarError::NotPresent)
    ) {
        return sequence::group(ops);
    }
    ops.into()
}

enum Op {
    #[cfg(feature = "vulkan")]
    Block(Box<sequence::Block>),
    Generated(Box<generated::Command>),
    Pair(
        Box<generated::Command>,
        Box<generated::Command>,
        Box<generated::Command>,
    ),
    Transfer(Box<records::Transfer>),
    Launch(Rc<Invocation>),
    Copy(Py<Array>, Py<Array>, usize, usize, Option<usize>),
    Fill(Py<Array>, Option<Py<PyAny>>),
    Reduction(utils::Reduction),
    Replay(Plan),
    Conditional(Py<Array>, Plan, Plan),
    While(Py<Array>, Plan),
}
struct Capture {
    target: String,
    operations: Vec<Op>,
}
thread_local! {
    static RECORD: RefCell<Option<Capture>>=const {RefCell::new(None)};
}
pub fn capturing(target: &str) -> bool {
    RECORD.with_borrow(|capture| capture.as_ref().is_some_and(|v| v.target == target))
}
pub fn active() -> bool {
    let current = RECORD.take();
    let yes = current.is_some();
    RECORD.set(current);
    yes
}
pub fn outside(label: &str) -> PyResult<()> {
    if active() {
        return Err(unsupported(format!(
            "{label} cannot run during graph capture"
        )));
    }
    Ok(())
}
fn append(device: &str, op: Op) -> PyResult<()> {
    let mut recording = RECORD.take().ok_or_else(no_capture)?;
    if device != recording.target {
        RECORD.set(Some(recording));
        return Err(value_error(
            "operation belongs to a different capture device",
        ));
    }
    recording.operations.push(op);
    RECORD.set(Some(recording));
    Ok(())
}
fn no_capture() -> PyErr {
    value_error("no active graph capture")
}
fn condition_target(py: Python<'_>, condition: &Py<Array>, operation: &str) -> PyResult<String> {
    let test = condition.bind(py).try_borrow()?;
    // Other views can change the active storage type between replays.
    if test.dtype_name != "int32"
        || test.size() != 1
        || matches!(*test.data()?, Storage::Annotation)
    {
        return Err(value_error(format!(
            "{operation} requires a one-element int32 array"
        )));
    }
    Ok(test.target.clone())
}

fn check_condition(py: Python<'_>, condition: &Py<Array>) -> PyResult<bool> {
    let array = condition.bind(py).try_borrow()?;
    array.prepare(py)?;
    let storage = array.data()?;
    match &*storage {
        Storage::I32(x) => {
            let start = Instant::now();
            let result = x.read().map_err(value_error)?[0] != 0;
            COUNTERS.with_borrow_mut(|c| {
                c.condition_reads += 1;
                c.condition_ns += start.elapsed().as_nanos() as u64;
            });
            Ok(result)
        }
        _ => Err(value_error("expected one int32 condition")),
    }
}

fn replay(py: Python<'_>, plan: &[Op]) -> PyResult<()> {
    // Only a run of empty, untaken branches can reuse a predicate snapshot.
    // Even a fill through an alias or a child graph ends that run.
    let mut inactive: Option<&Py<Array>> = None;
    #[cfg(feature = "vulkan")]
    let transactions = !trace::active()
        && std::env::var("GPU_EXECUTION_TRANSACTIONS").as_deref() == Ok("on");
    #[cfg(feature = "vulkan")]
    let mut retry_until = 0;
    let mut cursor = 0;
    while cursor < plan.len() {
        #[cfg(feature = "vulkan")]
        if transactions && cursor >= retry_until {
            let mut commands = Vec::new();
            for next in plan[cursor..].iter().take(16) {
                let Op::Generated(cmd) = next else { break };
                if !cmd.accepts_trial() { break; }
                commands.push(cmd.as_ref());
            }
            if commands.len() >= 2 {
                commands.truncate(generated::transactions::prefix(py, &commands)?);
            }
            if commands.len() >= 2 {
                let profile = profile::TrialProfile::start();
                let result = generated::transactions::run(py, &commands);
                profile.finish(matches!(result, Ok(true)));
                if result? {
                    COUNTERS.with_borrow_mut(|c| {
                        c.transaction_batches += 1;
                        c.transaction_launches += commands.len() as u64;
                    });
                    cursor += commands.len();
                    inactive = None;
                    continue;
                }
                // A failed trial published nothing. Replay the whole prefix
                // individually to preserve the original failure boundary.
                retry_until = cursor + commands.len();
                COUNTERS.with_borrow_mut(|c| c.transaction_retries += 1);
            }
        }
        let op = &plan[cursor];
        cursor += 1;
        if let (Some(previous), Op::Conditional(test, _, no)) = (inactive.take(), op) {
            if no.is_empty() && previous.is(test) {
                inactive = Some(test);
                COUNTERS.with_borrow_mut(|c| c.skipped_conditions += 1);
                continue;
            }
        }
        match op {
            #[cfg(feature = "vulkan")]
            Op::Block(block) => block.run(py)?,
            Op::Generated(cmd) => cmd.launch(py)?,
            Op::Pair(a, b, fused) => {
                if trace::active() {
                    a.launch(py)?;
                    b.launch(py)?;
                } else {
                    fused.launch(py)?;
                }
            }
            Op::Transfer(op) => op.run(py)?,
            Op::Launch(invocation) => invocation.run(py)?,
            Op::Reduction(op) => op.run(py)?,
            Op::Copy(dest, src, d, s, n) => {
                let mut dest = dest.bind(py).try_borrow_mut()?;
                let mut src = src.bind(py).try_borrow_mut()?;
                copy_with_grad(py, &mut dest, &mut src, *d, *s, *n)?;
            }
            Op::Fill(dest, value) => {
                let mut array = dest.bind(py).try_borrow_mut()?;
                match value {
                    Some(x) => array.fill_(x.bind(py))?,
                    None => array.zero_(py)?,
                }
            }
            Op::Replay(sub) => replay(py, sub)?,
            Op::While(test, body) => {
                #[cfg(feature = "vulkan")]
                if indirect::conditional(py, test, body, &[], true)? {
                    COUNTERS.with_borrow_mut(|c| c.indirect_branches += 1);
                    continue;
                }
                loop {
                    // Only a complete, previously checked body with a
                    // certified predicate writer can be batched.
                    #[cfg(feature = "vulkan")]
                    if let [Op::Block(block)] = &**body {
                        if block.gated(py, test, true)? {
                            py.check_signals()?;
                            if !check_condition(py, test)? {break;}
                            continue;
                        }
                    }
                    if !check_condition(py, test)? {break;}
                    py.check_signals()?;
                    replay(py, body)?;
                }
            }
            Op::Conditional(test, yes, no) => {
                #[cfg(feature = "vulkan")]
                if indirect::conditional(py, test, yes, no, false)? {
                    COUNTERS.with_borrow_mut(|c| c.indirect_branches += 1);
                    continue;
                }
                #[cfg(feature = "vulkan")]
                if let [Op::Block(block)] = &**yes {
                    if no.is_empty() && block.gated(py, test, false)? {continue;}
                }
                if check_condition(py, test)? {
                    replay(py, yes)?;
                } else if no.is_empty() {
                    inactive = Some(test);
                } else {
                    replay(py, no)?;
                }
            }
        }
    }
    Ok(())
}

#[pyclass(unsendable)]
struct Graph {
    target: String,
    commands: Plan,
}
#[pymethods]
impl Graph {
    #[getter]
    fn fused_pairs(&self) -> usize {
        fn count(ops: &[Op]) -> usize {
            let mut total = 0;
            for op in ops {
                match op {
                    Op::Pair(..) => total += 1,
                    #[cfg(feature = "vulkan")]
                    Op::Block(block) => total += count(&block.ops),
                    _ => {}
                }
            }
            total
        }
        count(&self.commands)
    }
}
#[pyclass(unsendable)]
struct ScopedCapture {
    target: String,
    started: Option<Instant>,
    graph: Option<Py<Graph>>,
}
#[pymethods]
impl ScopedCapture {
    #[new]
    #[pyo3(signature=(device=None,stream=None,force_module_load=false))]
    fn new(
        device: Option<&Bound<'_, PyAny>>,
        stream: Option<&events::Stream>,
        force_module_load: bool,
    ) -> PyResult<Self> {
        // Modules have already been statically registered by the extension.
        let _ = force_module_load;
        // Stream handles share the device's ordered queue. Check the
        // supplied device before beginning a recording on that queue.
        let target = if let Some(stream) = stream {
            check_device(&stream.target)?;
            if device.is_some() && device_name(device)? != stream.target {
                return Err(value_error("stream and capture devices differ"));
            }
            stream.target.clone()
        } else {
            device_name(device)?
        };
        open(&target)?;
        Ok(Self {
            target,
            started: None,
            graph: None,
        })
    }
    fn __enter__(mut slf: PyRefMut<'_, Self>) -> PyResult<PyRefMut<'_, Self>> {
        outside("nested ScopedCapture")?;
        slf.graph = None;
        slf.started = Some(Instant::now());
        RECORD.set(Some(Capture {
            target: slf.target.clone(),
            operations: Vec::new(),
        }));
        Ok(slf)
    }
    fn __exit__(
        &mut self,
        py: Python<'_>,
        ty: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _trace: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let started = self.started.take().ok_or_else(no_capture)?;
        let finished = RECORD.take().ok_or_else(no_capture)?;
        if ty.is_none() {
            self.graph = Some(Py::new(
                py,
                Graph {
                    target: finished.target,
                    commands: finalize(finished.operations),
                },
            )?);
            COUNTERS.with_borrow_mut(|c| {
                c.captures += 1;
                c.capture_ns += started.elapsed().as_nanos() as u64;
            });
        }
        Ok(false)
    }
    #[getter]
    fn graph(&self, py: Python<'_>) -> PyResult<Py<Graph>> {
        Ok(self.graph.as_ref().ok_or_else(no_capture)?.clone_ref(py))
    }
}
#[pyfunction(signature=(graph,stream=None))]
fn capture_launch(py: Python<'_>, graph: &Graph, stream: Option<&events::Stream>) -> PyResult<()> {
    check_device(&graph.target)?;
    if stream.is_some_and(|s| s.target != graph.target) {
        return Err(value_error("stream and graph devices differ"));
    }
    if active() {
        return append(&graph.target, Op::Replay(graph.commands.clone()));
    }
    let started = Instant::now();
    replay(py, &graph.commands)?;
    COUNTERS.with_borrow_mut(|c| {
        c.replays += 1;
        c.replay_ns += started.elapsed().as_nanos() as u64;
    });
    Ok(())
}
fn graph_body(
    target: &str,
    callback: &Bound<'_, PyAny>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Option<Plan>> {
    if let Ok(graph) = callback.extract::<PyRef<'_, Graph>>() {
        if graph.target != target {
            return Err(value_error("graph and condition are on different devices"));
        }
        if !args.is_empty() || kwargs.is_some_and(nonempty_dict) {
            return Err(value_error("a recorded graph does not take arguments"));
        }
        return Ok(Some(graph.commands.clone()));
    }
    Ok(None)
}
fn nonempty_dict(d: &Bound<'_, PyDict>) -> bool {
    !d.is_empty()
}

fn record_branch(
    target: &str,
    callback: Option<&Bound<'_, PyAny>>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Plan> {
    let Some(f) = callback else {
        return Ok(Rc::default());
    };
    if let Some(graph) = graph_body(target, f, args, kwargs)? {
        return Ok(graph);
    }
    let previous = RECORD.replace(Some(Capture {
        target: target.to_owned(),
        operations: Vec::new(),
    }));
    let result = f.call(args, kwargs);
    let complete = RECORD.replace(previous).ok_or_else(no_capture)?;
    result?;
    Ok(finalize(complete.operations))
}

#[pyfunction(signature=(condition,on_true=None,on_false=None,*args,**kwargs))]
fn capture_if(
    py: Python<'_>,
    condition: Py<Array>,
    on_true: Option<&Bound<'_, PyAny>>,
    on_false: Option<&Bound<'_, PyAny>>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let target = condition_target(py, &condition, "capture_if")?;
    if active() {
        let yes = record_branch(&target, on_true, args, kwargs)?;
        let no = record_branch(&target, on_false, args, kwargs)?;
        append(&target, Op::Conditional(condition, yes, no))
    } else {
        let branch = if check_condition(py, &condition)? {
            on_true
        } else {
            on_false
        };
        if let Some(f) = branch {
            if let Some(graph) = graph_body(&target, f, args, kwargs)? {
                return replay(py, &graph);
            }
            f.call(args, kwargs)?;
        }
        Ok(())
    }
}

#[pyfunction(signature=(condition,while_body,stream=None,**kwargs))]
fn capture_while(
    py: Python<'_>,
    condition: Py<Array>,
    while_body: &Bound<'_, PyAny>,
    stream: Option<&Bound<'_, PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    if stream.is_some() {
        return Err(unsupported("explicit CUDA streams are unavailable"));
    }
    let target = condition_target(py, &condition, "capture_while")?;
    let args = PyTuple::empty(py);
    if active() {
        let body = record_branch(&target, Some(while_body), &args, kwargs)?;
        return append(&target, Op::While(condition, body));
    }
    // Outside capture, callbacks can perform arbitrary host work on each
    // iteration. Only a recorded graph is replayed without Python callbacks.
    let plan = graph_body(&target, while_body, &args, kwargs)?;
    while check_condition(py, &condition)? {
        py.check_signals()?;
        if let Some(body) = &plan {
            replay(py, body)?;
        } else {
            while_body.call(&args, kwargs)?;
        }
    }
    Ok(())
}

pub(super) fn reduction(device: &str, op: utils::Reduction) -> PyResult<()> {
    append(device, Op::Reduction(op))
}
#[pyfunction(name="copy",signature=(dest,src,dest_offset=0,src_offset=0,count=None,stream=None))]
pub fn copy_bound(
    dest: &Bound<'_, Array>,
    src: &Bound<'_, Array>,
    dest_offset: usize,
    src_offset: usize,
    count: Option<usize>,
    stream: Option<&events::Stream>,
) -> PyResult<()> {
    if let Some(stream) = stream {
        outside("explicit stream copy")?;
        if stream.target != dest.try_borrow()?.target && stream.target != src.try_borrow()?.target {
            return Err(value_error("stream does not own either copy endpoint"));
        }
        check_device(&stream.target)?;
    }
    if active() {
        let dst = dest.try_borrow()?;
        let source = src.try_borrow()?;
        let target = if dst.target == source.target || source.is_staging() {
            dst.target.clone()
        } else if dst.is_staging() {
            source.target.clone()
        } else {
            return Err(unsupported("cross-device capture requires explicit host staging"));
        };
        return append(
            &target,
            Op::Copy(
                dest.clone().unbind(),
                src.clone().unbind(),
                dest_offset,
                src_offset,
                count,
            ),
        );
    }
    let mut d = dest.try_borrow_mut()?;
    let mut s = src.try_borrow_mut()?;
    copy_with_grad(dest.py(), &mut d, &mut s, dest_offset, src_offset, count)
}
pub fn fill(dest: &Bound<'_, Array>, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    if active() {
        let array = dest.try_borrow()?;
        // Capture by value, including mutable zero-dimensional NumPy inputs.
        let stored = match value {
            Some(x) => Some(binding::scalar(base(&array.dtype_name), x)?.unbind()),
            None => None,
        };
        return append(&array.target, Op::Fill(dest.clone().unbind(), stored));
    }
    let mut a = dest.try_borrow_mut()?;
    match value {
        Some(x) => a.fill_(x),
        None => a.zero_(dest.py()),
    }
}

// Captures retain the packed values, independent of subsequent edits to a
// command or to a Python structure. A mutable command retains its source
// structures and rebinds them each time it is launched, like Warp CPU.
struct Invocation {
    contract: Rc<binding::Contract>,
    dims: Vec<usize>,
    flat: Vec<Py<PyAny>>,
    storage: binding::StoragePlan,
}
fn bound_args<'py>(py: Python<'py>, args: &[Py<PyAny>]) -> Vec<Bound<'py, PyAny>> {
    let mut bound = Vec::with_capacity(args.len());
    for value in args {
        bound.push(value.bind(py).clone());
    }
    bound
}
impl Invocation {
    fn run(&self, py: Python<'_>) -> PyResult<()> {
        self.contract
            .run(&self.dims, &bound_args(py, &self.flat), &self.storage)
    }
}
pub(super) fn record(
    contract: Rc<binding::Contract>,
    dims: Vec<usize>,
    args: binding::Call<'_>,
) -> PyResult<()> {
    let flat = args.flat.into_iter().map(Bound::unbind).collect();
    let call = Rc::new(Invocation {
        contract: contract.clone(),
        dims,
        flat,
        storage: args.plan,
    });
    append(&contract.target, Op::Launch(call))
}

#[pyclass(unsendable)]
pub struct Launch {
    adjoint: Option<adjoint::Product>,
    contract: Rc<binding::Contract>,
    dims: Vec<usize>,
    args: Vec<Py<PyAny>>,
}
impl Launch {
    pub(super) fn new(
        contract: binding::Contract,
        dims: Vec<usize>,
        args: Vec<Bound<'_, PyAny>>,
    ) -> Self {
        Self {
            adjoint: None,
            contract: Rc::new(contract),
            dims,
            args: args.into_iter().map(Bound::unbind).collect(),
        }
    }
    pub(super) fn adjoint(contract: binding::Contract, dims: Vec<usize>, args: Vec<Bound<'_,PyAny>>, product: adjoint::Product) -> Self {
        Self { adjoint: Some(product), ..Self::new(contract, dims, args) }
    }
    fn replace(&mut self, py: Python<'_>, start: usize, values: Vec<Py<PyAny>>) -> PyResult<()> {
        let end = start.checked_add(values.len()).ok_or_else(bad_index)?;
        let mut candidate = bound_args(py, &self.args);
        let slots = candidate.get_mut(start..end).ok_or_else(bad_index)?;
        for (slot, value) in slots.iter_mut().zip(&values) {
            *slot = value.bind(py).clone();
        }
        self.contract.bind(&self.dims, &candidate)?;
        for (slot, value) in self.args[start..end].iter_mut().zip(values) {
            *slot = value;
        }
        Ok(())
    }
}
#[pymethods]
impl Launch {
    pub fn launch(&self, py: Python<'_>) -> PyResult<()> {
        let call = self
            .contract
            .bind(&self.dims, &bound_args(py, &self.args))?;
        if let Some(product) = &self.adjoint {
            return product.run(&self.contract, &self.dims, &call.flat);
        }
        if active() {
            return record(self.contract.clone(), self.dims.clone(), call);
        }
        self.contract.run(&self.dims, &call.flat, &call.plan)
    }
    fn set_param_at_index(
        &mut self,
        py: Python<'_>,
        index: usize,
        value: Py<PyAny>,
    ) -> PyResult<()> {
        self.replace(py, index, vec![value])
    }
    fn set_param_by_name(&mut self, py: Python<'_>, name: &str, value: Py<PyAny>) -> PyResult<()> {
        let index = parameter_index(self.contract.id, name).ok_or_else(bad_index)?;
        self.set_param_at_index(py, index, value)
    }
    fn set_params(&mut self, py: Python<'_>, values: Vec<Py<PyAny>>) -> PyResult<()> {
        self.replace(py, 0, values)
    }
    fn set_dim(&mut self, dim: &Bound<'_, PyAny>) -> PyResult<()> {
        let dims = shape(dim)?;
        self.contract
            .bind(&dims, &bound_args(dim.py(), &self.args))?;
        self.dims = dims;
        Ok(())
    }
}
fn bad_index() -> PyErr {
    value_error("invalid command parameter")
}

#[pyfunction(signature=(module=None,device=None,recursive=false,block_dim=None,max_workers=None))]
fn load_module(
    module: Option<&Bound<'_, PyAny>>,
    device: Option<&Bound<'_, PyAny>>,
    recursive: bool,
    block_dim: Option<usize>,
    max_workers: Option<usize>,
) -> PyResult<()> {
    // A preload hint has no effect on the launch geometry of a compiled entry.
    if block_dim == Some(0) {
        return Err(value_error("block_dim must be positive"));
    }
    // Builds register source modules ahead of time. This cannot load new code.
    let _ = (module, recursive, max_workers);
    if let Some(devices) = device.and_then(|item| item.cast::<pyo3::types::PyList>().ok()) {
        for item in devices.iter() {
            open(&device_name(Some(&item))?)?;
        }
    } else {
        open(&device_name(device)?)?;
    }
    Ok(())
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(graph_stats, m)?)?;
    m.add_class::<ScopedCapture>()?;
    m.add_class::<Graph>()?;
    m.add_class::<Launch>()?;
    m.add_function(wrap_pyfunction!(capture_launch, m)?)?;
    m.add_function(wrap_pyfunction!(capture_if, m)?)?;
    m.add_function(wrap_pyfunction!(capture_while, m)?)?;
    m.add_function(wrap_pyfunction!(copy_bound, m)?)?;
    m.add_function(wrap_pyfunction!(load_module, m)?)?;
    Ok(())
}
