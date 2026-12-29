# Running a Warp repository

Use a dedicated Python 3.10+ environment with the model's dependencies. Install
the bridge in that environment. Use a separate environment for optional
NVIDIA Warp reference runs. CPU and Vulkan need no CUDA installation.
Vulkan uses the installed driver. Running the entry point executes
the repository's Python code with your permissions.

```sh
python -m pip install .
gpu-execution devices
gpu-execution run . --entry platform/affine.py --preflight
gpu-execution run . --entry platform/affine.py --device vulkan-software --trace affine.json
gpu-execution run ../model --entry examples/run.py --device vulkan:0 --gpu-only --stats counters.json -- --steps 5
```

The installed runner builds the importer from bundled sources. Set
`GPU_EXECUTION_IMPORTER` to use a prebuilt native executable.
Use `--` before arguments for the
application. The runner changes to the repository root before starting the
entry point. Output paths for runner options are relative to the original
working directory and must be new files.

## What preflight checks

The runner follows ordinary local imports in the script directory, repository
root and `src`, including package initializers, relative imports and literal
calls to `importlib.import_module` and `__import__`. Direct Python scripts
use the same discovery on first import. Discovery infers
package roots, enables checked parallel translation and disables ordered
fallback. A single literal `WP_FLOAT = wp.float32` precision selects f32.
Mixed or dynamic aliases default to f64 for planning. Use `--precision f32`
or `--precision f64` to override the plan. At registration, the bridge
matches the live Python alias to a compiled variant.

`--preflight` invokes `warp-import plan` and reports unsupported selected
definitions, missing kernel names and parse errors before importing the
application. It does not compile shaders, check the adapter, validate host
APIs or predict data-dependent launches. The run command performs the same
check before building or loading the cached extension. To get the underlying
JSON for a set of files or a package, use e.g.

```sh
WARP_FLOAT=f64 WARP_CHECKED=1 WARP_ORDERED=0 warp-import plan platform/affine.py
```

Python imports can bring in unrelated solvers. The default plan conservatively
checks all definitions and record variants in imported modules, including
conditional imports. For a specific workload, repeat `--kernel NAME` to select
names across those modules. For dynamic imports or a smaller source set,
use `--source relative/file.py` or `--source src/package` to replace discovery.
Repeat this option for additional files or directories. The importer still
resolves the selected definitions' static helpers. Include any kernels used
only by accelerator branches. An excluded launch raises an error.

A reusable `--manifest FILE` supplies the same lists. For example, the
following manifest selects the affine kernel for the example above.

```json
{"sources": ["platform/affine.py"], "names": ["affine"]}
```

## Checked translations and launch constraints

The checked compiler resolves generic array helper arguments from the caller,
including scalar conversions through `array.dtype`. An array selected with
`wp.where` retains its own bounds. Only the selected array is accessed at
each subscript. The alternatives must have the same rank and element type.
The checked evaluator also supports `wp.cos`, `wp.atan`, `wp.tan`, `wp.tanh` and
`wp.cbrt` on floating scalars.

Checked `wp.int64` and `wp.uint64` arrays and scalars preserve all bits,
including identifiers above 2⁵³. Add, subtract and multiply wrap modulo 2⁶⁴.
Comparisons and right shifts respect signedness. Shift counts must be in
0–63. Use `wp.cast` to reinterpret FP64 bits and `wp.float64` for a numeric
conversion. Checked 64-bit operations require FP64 and Vulkan `shaderInt64`.
The runtime groups `atomic_add` contributions for either integer type and
`atomic_max` contributions for signed int64 when the result is unused.
A target cell must use one reduction operation throughout the launch.
A bounds error or conflicting access discards the staged updates.

Checked translation supports FP64 symmetric 3×3 matrices with `wp.eig3`
and matrix transposition. The Jacobi solver returns orthonormal columns
and the corresponding eigenvalues. Ordering, signs and bases within
repeated eigenspaces can vary. Compare reconstructed tensors or subspaces.

A terminal FP64 `tile_store` of a sum or maximum can use multiple lanes
when the destination follows the group index or a contiguous row of
group metrics. A single group can also use a fixed stride over the input.
The first contribution replaces the old destination. A final partial group
uses the launched lanes. Pass the matching `block_dim`. The reduction
order can change the low bits of sums.

A single 32-lane warp can have a barrier at the end of each iteration of a
uniform loop. Each phase executes in lane order and can skip inactive lanes
at the end of contiguous ranges. A complete block can collect 32-bit ballots
in shared rows. If the leader stores an OR-distributive mask, lanes reduce
their votes into a temporary buffer before publishing the result. Other
recognized ballot expressions execute in block order. The importer accepts
only specific native patterns.

The Python bridge recognizes direct one-parameter factories returning a
nested kernel. Literal integer and boolean calls and tuple-driven dictionary
comprehensions supply up to 32 static specializations. Launching an unknown
specialization fails. An imported kernel's `.func` can be registered as a
device helper through `wp.func`.

For one-element record handles allocated with `wp.empty`, a leading
lane-zero store to the final argument can publish a descriptor containing
arrays. A reader can load element zero immediately after binding its thread
index. The bridge retains array references and snapshots scalar fields,
publishes only after a successful nonempty launch, and resolves captured
reads on replay. Uninitialized reads and mutable launch commands for these
handles are unsupported.

Some kernels provide a scalar branch alongside a collective reduction. When
the compiler can trace the width to an immutable integer kernel argument,
it can compile the scalar branch, including calls through helpers. Preflight
reports the permitted width. In `plan` and `inventory`, the optional
`scalar_tile_minimum` object maps each such argument to its inclusive lower
bound. Its upper bound is always one. For example, `{"lanes": 1}` requires
exactly one lane. The generated entry rejects other widths before writing
any output. The caller still controls the width and launch dimensions.
A successful scalar translation gives no evidence for multi-lane execution.

Run `platform/test_translation.py` in the installed bridge environment
with `WARP_CHECKED=1 WARP_ORDERED=0`, setting `GPU_EXECUTION_DEVICE` and
`WARP_FLOAT` for each desired configuration.

The [repository guide](../docs/repositories.rst) describes the public
single-system BiCGStab and GMRES solvers, the int32 count scan, explicit
FP64 adjoint launches and optional serial CPU semantics. Automatic tape
recording and the private Warp GMRES helper kernels remain unsupported.

## Evidence and performance

For startup measurements, time `warp-import plan` (preflight translation)
and `warp-import inputs` (extension dependency discovery) separately, with
the same file list, import roots and precision. Both commands process up to
four modules concurrently and report results in source order. The development
profile optimizes the Python parser, which adds some initial build time.
The loader still resolves and hashes dependencies on each new process.

Use `--gpu-only` to require physical execution and at least one completed
launch on the selected device. The bridge rejects explicit CPU requests in
this mode. An application that checks `is_cuda` may still choose a different
algorithm. The runner leaves that logic intact.

Use `--trace trace.json` to record per-kernel paths, adapter identity and
synchronized wall times on the launching thread. `--stats stats.json` records
entry runtime, allocation high water mark, dispatch counts, host transfers
and synchronizations. Collect timings in a separate warm run without
`--trace` to avoid the extra per-launch waits. The entry time excludes the
initial extension build and includes Python imports and device completion.
Trace collection is exclusive with application-managed traces.

## External model gates

`platform/model_workflows.py` calls original solver code from an external
checkout. The candidate builds the complete model package, including kernels
on alternate device paths. The gravity workflow also loads its validation
module. No kernel name list or reference trace is needed. The optional
reference process uses NVIDIA Warp 1.17.0 on CPU. For DarcyWarp, run the
reference first to save heads for the numerical comparison. Use a fresh
output directory for each revision and target. Model dependencies
and test modules must be installed or available in the checkout.

```sh
"$WARP_REFERENCE_PYTHON" platform/model_workflows.py dw ../DarcyWarp results --reference
"$GPU_EXECUTION_PYTHON" platform/model_workflows.py dw ../DarcyWarp results --device vulkan:0
```

DarcyWarp's packed FGMRES graph requests pinned CPU buffers. The portable
runtime accepts explicit host staging for settings and reports in GPU-only
mode. The buffer exposes `is_staging=True` and `pinned=False`. It owns
ordinary host memory with a shared NumPy mirror. Device uploads are queued
and downloads complete before returning to the caller. CPU numerical
launches remain prohibited. Use `--no-cuda-graph` for the diagnostic control
and supply the same `--levels` cap in both runs (five by default).

Use [the matched graph benchmarks](../native/docs/vulkan-graph-execution.md)
for alternating CUDA and Vulkan runs. The Darcy harness verifies workspace
and graph reuse on persistent solves. The pressure and Hancock harnesses
also check the complete fields against the paired CUDA solution.

Add `--repeat 3` to a candidate command for synchronized wall timings.
After the trace checks, the runner performs one untraced warm-up and three
timed runs, including model setup and output checks. The per-model output
directory contains `timing.json` and a separate `trace.json`. Use separate
output directories for CPU and GPU comparisons with matching solver options.

| Case | External checkout and revision | Assertions |
|---|---|---|
| dw | Lincoln-Environmental/DarcyWarp 10ce6aef | Masked three-layer packed FGMRES, independent acceptance, residual targets, active heads against the reference |
| rw | Lincoln-Environmental/RichardsWarp c33641ce | BDF2 column solve, forced failure, rollback, capture and exact replay |
| fw | Lincoln-Environmental/floodwarp 702f1b1e | Hancock pressure, masked shoreline, disconnected pools and water budget |
| gravity | Lincoln-Environmental/floodwarp 702f1b1e | Still lake, dry guard and standing waves with and without multigrid |

Each case is an independent gate. A successful reference run establishes
the expected behavior for its particular test. A candidate must also pass
the original numerical checks and produce completed launch evidence.
Use `--device vulkan-software` for development. Repeat on physical adapters
before making portability or throughput claims.

### Numerical compatibility

The checked FP32 sum path applies each contribution to the previous rounded
destination. A single lane owns each key during replay, so very hot keys can
serialize. Constant-slot FP32 sums now require checked or ordered translation
when there is no safe direct write. The repository runner enables checked
translation. For manual builds use `WARP_CHECKED=1`. This can increase the
number of checked kernels and require FP64 on the adapter.
