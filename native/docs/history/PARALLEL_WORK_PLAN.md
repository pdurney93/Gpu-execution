# Two parallel projects for GPU execution

22 December 2026 · Planning baseline [a87eeebf](https://github.com/pdurney93/Gpu-execution/commit/a87eeebf347da7bd5fd3e532816d4ec2b5d877a8) · [Audit and reproducible checks](../../../native/docs/audits/2026-12-22/README.md)

## Decisions

| Stream | Working location | Deliverable | First acceptance test |
|---|---|---|---|
| A. Native solvers | Existing model repository development branches, beginning with the personal DarcyWarp `dev` implementation. Use `main` here for integration and existing native demonstrations. | Rust numerical cores with Python orchestration and explicit CPU or Vulkan selection | The same packed multilayer vertical-line cycle on Rust CPU and Vulkan, with independent physical acceptance |
| B. Standalone compute platform | [standalone-gpu-platform](https://github.com/pdurney93/Gpu-execution/tree/standalone-gpu-platform) in this repository | A Rust compute library and compiler with a native Rust kernel API and a Warp-compatible Python source frontend | Unmodified upstream Warp wave kernels and equivalent native Rust kernels agree on identical inputs, without a model checkout |

Start both now. A can use the existing runtime while B improves translation. A must remain usable if the importer disappears. B must be buildable, testable and useful if all four model repositories disappear. The hydrology applications remain demanding downstream regression tests.

### Keep the two branches from becoming two engines

- Pin the platform revision consumed by each solver. Keep one owner for shared runtime changes on the platform branch. Integrate tested changes into `main` in small, reviewable commits, then advance consumer pins explicitly. Pull urgent common fixes into both branches once. Avoid merging solver changes into the standalone distribution.
- Initially isolate by package and dependency graph. Preserve the existing `dw-*` crates on `main`. Before publishing the platform, assemble and test a workspace containing only `execution-ir`, `gpu-execution`, `gpu-execution-macros`, `warp-import` and `warp-compat`. Check build scripts, fixtures, packaging and examples for hidden model paths. Keep model drivers outside the platform build.
- Share typed buffers and views, device capabilities, kernel arguments, dispatch, reductions, graph replay, explicit transfers, synchronisation, profiling and error reporting. Keep mesh topology, physical equations, boundary packages, timestepping and solver convergence in the model repositories.
- A missing primitive goes to B as a small domain-independent example with expected outputs. No model names, kernel-name matching or application-specific solver selection in compiler or runtime code. A may use an explicit local implementation pending a general primitive.

## Baseline that changes the priorities

The hydrology inventory translated 1,247 of 1,388 discovered primary definitions, including 849 standard parallel definitions. A new strict scan of the 21 files matching `warp/examples/core/example_*.py` in the installed `warp-lang==1.17.0` distribution translated **0 of 50**. Nineteen files contained kernels. An independent Python syntax-tree count of decorated functions also found 50. There were no file errors. These are static translation results. Neither corpus measures execution time or correctness.

| First diagnostic | Kernels | Next experiment |
|---|---:|---|
| Explicit scalar type requested | 47 | Parse bracket annotations, default scalar widths, aliases and vector types, then report the next unsupported operation |
| Forward-only restriction | 3 | Inspect the FFT example separately and classify the decorator and operation requirements |
| Total | 50 | Keep the full denominator, including intentionally deferred features |

Checked execution was enabled and ordered execution disabled. Leaving `WARP_FLOAT` unset or setting it to `f32` or `f64` gave the same result. In a disposable copy of `example_wave.py`, changing only `wp.array[float]` to `wp.array(dtype=wp.float32)` let `wave_solve` translate. The other two kernels still stopped at `wp.sin` and a vector annotation. This diagnostic earns no compatibility credit.

Reproduce from the repository root with the pinned Warp distribution installed in the reference interpreter. Use the Cargo target directory configured for the checkout. The loop retains failures so all files are scanned.

```bash
cargo build --locked -p warp-import
core=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("warp").origin).parent / "examples/core")')
unset WARP_IMPORT_ROOTS WARP_FLOAT
export WARP_CHECKED=1 WARP_ORDERED=0
for file in "$core"/example_*.py; do
    printf '%s\n' "$file"
    "${CARGO_TARGET_DIR:-target}/debug/warp-import" audit "$file" --strict || printf 'Incomplete %s\n' "$file"
done
```

## First month of experiments

These dates are review points. Forecast subsequent work from completed comparisons, outstanding semantic gaps and access to physical hardware. Two days of initial progress give little evidence for the cost of complete Warp compatibility.

| Review | A. Native solvers | B. Standalone platform |
|---|---|---|
| First 48 hours | Pin the personal solver, export a small three-layer case and a representative larger case, and record the CPU hierarchy and residual history. | Turn the two silent errors into failing regressions. Fix them or reject affected inputs. Automate the 50-kernel baseline and isolate the five platform crates. |
| Day 7 | Compare one vertical factorisation, forward and backward sweep, restriction, prolongation and a full V-cycle on identical arrays. | Translate all three wave kernels unchanged. Compare one step and 100 steps against Warp CPU and handwritten Rust. Report any unsupported host, rendering or vector operations separately. |
| Day 14 | Run matched confined and convertible steady solves and a steady-to-transient restart. Begin the FloodWarp Hancock control when common primitives work. | Exercise a second workload with vectors, a reduction and replay. Produce a standalone install and run it in a clean environment. |
| Day 30 | Review DarcyWarp and FloodWarp with hardware measurements where available. Start RichardsWarp terrain operators and a minimal coupled exchange once their component tests pass. | Freeze a candidate, run unseen third-party applications and publish a feature matrix, timings and failure inventory. Decide which compiler changes the evidence warrants. |

### A. Native solver migration

1. **DarcyWarp.** Reuse the personal [packed implementation](https://github.com/pdurney93/DarcyWarp/tree/56359d689cfb3d30b9c66357e9f8bade69c1c899) as the reference. Establish which parts are already native before porting anything. Record per-level dimensions, active columns, vertical segments, smoother, precision, cycle count, preconditioner refreshes and Krylov method. Include irregular footprints, disconnected segments, anisotropy and dry cells. The 2D V-FCG fixture, layered CSR GMRES and upstream cell-by-cell packed smoother each answer a different question.
2. **FloodWarp.** Use FV2 Hancock with the default mixed Manning power and a separate FP64 control. Check depth, both momenta, cumulative infiltration, peak depth, wet/dry fronts, CFL decisions, rejected steps and reload. Progress from a pulse to the verified Orton wet window, then peak and full storm. Track spatial local timestepping separately.
3. **RichardsWarp.** Preserve terrain-following geometry, packed coarse operators, red-black line relaxation, nonlinear convergence and time history. Test hydrostatic rest on a slope, then infiltration, drainage, seepage, rollback and BDF2 restart. Keep Cartesian results separate.
4. **SHANZ.** Exercise both exchange directions, unequal meshes, finite storage at the contact threshold, complete momentum withdrawal, failed-interval rollback and fresh-process restart. Require local fluxes and separate surface and subsurface storage as well as total closure. Expand to real catchments only after both component solvers pass.
5. **Later packages.** Track SFR, transport, heat, sediment, particle tracking and adjoints explicitly. Preserve working reference paths while migrating each package. Keep an implementation selectable until its replacement passes the same public inputs, outputs and restart tests.

Correct the standalone demonstrations' sloping hydrostatic drift, contact switch and unequal-period budget averaging before using them as references. For new steady comparisons with MF6, initialise both runs from identical DEM heads. Label archived fixture comparisons separately. Freeze acceptance tolerances, masks, units and reference revisions before timing. Report maximum and RMS errors, component and local balances, histories and time-integrated volumes.

### B. Standalone platform

1. **Correctness first.** Include full argument paths and specialisations in binding identity. Reject stale builds. Make grouped returns exit only the current member or reject them. Cover capture-by-value, view dtypes, math domain handling, evaluation order and aliasing with differential tests. Distinguish skipped launches, actual dispatches and completed work.
2. **Two authoring routes.** Accept Python `@wp.kernel` source, including imported helpers, through the static importer. Keep native Rust `#[kernel]` as the second authoring API. Emit inspectable Rust crates for supported Python kernels and test that they build and run without Python. The generated Rust must never require hand edits. Scope Rust input to the documented kernel subset.
3. **Share semantics incrementally.** The current `execution-ir` represents checked programs. Start with a common typed signature, layout, numerical rules, control flow and capability requirements. Keep CubeCL and wgpu/SPIR-V working. Compare one directly generated kernel, one checked kernel and one native Rust counterpart before deciding whether to extend the IR or change code generation. Measure build time, memory, numerical results and warmed execution. Avoid a wholesale compiler rewrite without a measured reason.
4. **Separate library from compatibility layer.** Ship a Rust-only build without Python, Warp, CUDA or a model checkout. Offer an explicit Python compatibility environment with no global import modifications. Run original Warp in a separate environment as the oracle. Require precise file, line, unsupported operation and device capability errors. Never silently change precision, move work to CPU or treat checked interpretation as direct shader compilation.
5. **Generalisation.** Use the upstream core examples for development. Select and pin two independent downstream applications before further tuning, one particle or geometry workload and one unrelated scientific workload. Reserve them until the candidate is frozen. Allow device selection, input paths and headless configuration. Count source edits, missing host modules and skipped phases explicitly. Once used for fixes, move a case into regression and select another unseen case.
6. **Define the first release narrowly.** Target forward kernels, typed arrays and views, common vector and matrix operations, structs, helper functions, atomics, reductions and replay. Track automatic differentiation, tiles, sparse geometry, textures, external tensor interop and rendering independently. Publish which features work per device. Call an application supported only after unmodified numerical source and host workflow complete with verified outputs.

## Evidence and integration

- Run the [audit probes](../../../native/docs/audits/2026-12-22/checks/README.md) on every relevant change. Convert printed mismatches into assertions with a failing exit code. Maintain separate results for discovery, translation, CPU compilation, Vulkan type checking, shader creation, dispatch, numerical agreement, execution mode and application completion. Always compare fields even when a performance requirement fails.
- Publish denominators by source definition and additional specialised variants. Record unsupported input, skipped tests, checked interpreter use, single-worker execution and host fallbacks. Retain cold failures and warm retries. Verify tuning choices actually reached each launch.
- Test Rust CPU and software Vulkan continuously. Record physical NVIDIA, AMD and Intel results only on identified hardware. Check FP64, atomics, limits and buffer sizes before launch. Pair a traced validation run with an untraced timing run and verify the same accepted trajectory. Preserve device-resident state, batch reductions and remove unnecessary readbacks before tuning workgroup sizes.
- Separate translation, compilation, construction, upload, cold solve, warm solve, output and end-to-end time. Count synchronisations, transfers, dispatches and peak memory. Compare the same algorithm at the same accuracy. Start with the audited 100,000-cell PCG control, which recorded 3,747 synchronisations across 749 iterations on software Vulkan.
- At each review record revision, environment, case, original command, evidence path, open failures and next decision. Give frequent progress updates during long runs. Reuse verified checkpoints. Repeat only affected tests unless preparing a release. Keep the numerical oracle and hardware performance claims independent.

## Comparable work reviewed on 22 December 2026

| Project | Public evidence | Implication |
|---|---|---|
| [AMD Warp on ROCm](https://rocm.docs.amd.com/projects/warp/en/docs-26.10/index.html) and [MuJoCo Warp demonstration](https://rocm.blogs.amd.com/artificial-intelligence/mujoco-warp/README.html) | AMD documents HIP execution of Python Warp kernels on Instinct GPUs and a reinforcement-learning workload with 4,096 simulated robots. The [upstream discussion](https://github.com/NVIDIA/warp/discussions/1960) details maintenance and graph-capture failures in an earlier test run. | Study the compatibility tests and versioning. A HIP port still requires AMD's software stack. |
| [Innate warp-metal](https://github.com/innate-inc/warp-metal/blob/508beafae9213826b669f6298cf8b54dfc2c4417/README.md) | An add-on to stock Warp supports Apple Silicon. Its authors report tapes, graphs and MuJoCo Warp tests, and document missing FP64 and limits on atomic operations. | A compatible Python experience is feasible. Test each device capability and fail explicitly where semantics cannot be preserved. |
| [CubeCL](https://github.com/tracel-ai/cubecl) | Portable Rust compute with a Vulkan SPIR-V backend through wgpu. This project already pins CubeCL 0.11.4. | Reuse its compiler and runtime while measuring the work added by our frontend. |
| [Taichi](https://github.com/taichi-dev/taichi) | Python kernel compilation to CPU and Vulkan, with its own decorators and differentiable programming tools. | Compare developer experience and workload performance. It uses a different source language. |

These are project-reported capabilities. No independent benchmark against these implementations was run here. The search did not establish an existing general-purpose Vulkan backend accepting unmodified Warp source alongside native Rust kernels. Treat this as a specific hypothesis to test, without claiming exclusivity.

## Licence and provenance

[NVIDIA Warp](https://github.com/NVIDIA/warp#license) makes its own covered source available under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). This allows studying, copying, modifying, translating and distributing covered code, including for a competing backend, subject to the licence conditions. Reuse the parser semantics, test ideas, reference implementations and eligible tests where useful. A Rust translation of copied code still needs provenance.

1. For each imported component record the upstream repository, revision, file, copyright, SPDX identifier, modifications and destination. Check file-level terms and the [third-party licences](https://github.com/NVIDIA/warp/tree/main/licenses) before inclusion.
2. When distributing Apache-covered material, supply the licence, retain relevant notices, mark changed files prominently and carry forward applicable NOTICE attributions. The patent grant is limited to covered contributor claims and has a litigation termination condition. Use an independent product name and avoid implying NVIDIA endorsement.
3. Warp's [distribution notes](https://github.com/NVIDIA/warp/blob/main/README.md#license) identify separate terms for libmathdx, libdevice and bundled CUDA tooling. Keep these and prebuilt Warp binaries outside the standalone distribution unless separately reviewed. Install the reference package independently for differential testing.
4. The [existing Rust workspace](../../../Cargo.toml) declares AGPL-3.0-only, with [third-party notices](../../../native/THIRD_PARTY_NOTICES.md). The root Apache licence and Warp's terms do not relicense those files. Preserve existing licensing on both branches. Before offering a permissively licensed standalone platform, establish rights for every retained component, obtain any required permissions or replace affected code independently. Branch separation alone changes no rights.

## Next working sessions

**A starts with the personal DarcyWarp hierarchy.** Record the actual selected smoother and compare a single complete cycle, including intermediate arrays. Report the first divergent operation before attempting speed work.

**B starts with the standalone build and upstream wave example.** Reproduce the 0/50 baseline, protect against both silent failures, then implement general annotation and operation support. Keep edited examples out of acceptance totals. A passing solver benchmark cannot substitute for an unmodified upstream application.
