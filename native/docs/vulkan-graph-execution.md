# Checked Vulkan graph execution

## Same-card protocol

All hardware results here use one GeForce GTX 1050 (4 GiB, PCI
0000:01:00.0) on the i7-8750H host, driver 580.196.07. Native Warp
1.17.0 uses its CUDA backend with backward generation disabled. Vulkan
runs the standalone portable wheel in GPU-only mode with CUDA hidden.
The comparison process requires a matching host fingerprint and PCI
address. No clock lock or driver change was used.

DarcyWarp revision `10ce6aef` was also the head of `dev` when checked.
The production-depth comparison therefore uses the same source revision.
All cases use the same masked, three-layer FP64 system, seed 561, packed
FGMRES, restart 24, final relative tolerance 1e-11 and independent
acceptance. The requested K-cycle controls produce the saturated Galerkin
V-cycle with red/black smoothing on this problem. The native layouts
differ. CUDA selects direction-major storage and Vulkan selects cell-major
storage. A level cap is passed explicitly whether graphs are on or off.

| Cells | Cap | Actual free rows by level | Iterations | Reports on / off |
|---:|---:|---|---:|---:|
| 459 | 5 | 402, 80 | 31 | 6 / 43 |
| 6,435 | 5 | 6,234, 1,088, 144, 40 | 42 | 6 / 54 |
| 99,459 | 5 | 98,682, 16,640, 2,112, 544, 144 | 83 | 7 / 97 |
| 99,459 | 9 | 98,682, 16,640, 2,112, 544, 144, 40 | 64 | 7 / 78 |

`benchmark_darcy.py` alternates isolated workers. Each round checks the
true residual against its target for every linear solve, the model's
independent verdict, the complete iteration/restart path, hierarchy,
graph activity and every active head against the saved native CPU
solution (absolute tolerance 1e-8). CPU data are an accuracy oracle only.
Round zero is kept in the raw data and excluded from the warm medians.
Fresh samples rebuild the model and capture anew. Persistent samples
restore the original head in place and require workspace reuse. Graph
activity counts come from observing capture and launch calls separately
from the solver reports. Bridge predicate reads are additional transfers.

### Initial graph implementation

These are synchronized model.solve medians in milliseconds for the
first working graph bridge (`bbd20d2`). They include solver setup and
independent acceptance. Construction, teardown and the external head
comparison are outside the timer. Two reversed warm rounds per case give
screening estimates. The earlier [direct replay benchmark](vulkan-solver-performance.md)
used fresh models and disabled graphs.

| Cells | Cap | Model | CUDA off | CUDA on | Vulkan off | Vulkan on |
|---:|---:|---|---:|---:|---:|---:|
| 459 | 5 | Fresh | 87.07 | 141.11 | 83.41 | 119.55 |
| 6,435 | 5 | Fresh | 204.21 | 151.45 | 158.25 | 196.26 |
| 99,459 | 5 | Fresh | 748.13 | 555.56 | 946.18 | 1027.26 |
| 99,459 | 9 | Fresh | 505.61 | 531.64 | 876.05 | 925.16 |
| 459 | 5 | Persistent | 72.54 | 28.20 | 84.10 | 102.26 |
| 6,435 | 5 | Persistent | 175.78 | 37.84 | 117.98 | 160.33 |
| 99,459 | 5 | Persistent | 665.83 | 419.62 | 828.18 | 928.24 |
| 99,459 | 9 | Persistent | 422.54 | 381.58 | 736.40 | 759.77 |

The initial Vulkan implementation read 156, 156 and 182 predicates on
the three grids. Each warm graph solve reused its capture. The maximum
active-head error was 1.78e-15 at cap five and 4.80e-13 at cap nine
against the same cap-five oracle. A separate restart-three test on 459
cells exercised a second block in every one of six linear solves.

An Nsight Systems trace of a persistent five-level large solve measured
859.12 ms wall time, 536.03 ms GPU workload union, 300.92 ms of gaps
before subsequent submissions, 1,333 queue submissions and 3,587 command
buffers begun. Four gaps over 1 ms accounted for 140.91 ms. Of 491.67 ms
in semaphore waits, 456.13 ms overlapped GPU work. The remaining gaps
include model execution and independent verification. These are
diagnostic timings and overlap the phase measurements.

[Initial sample data](../../platform/results/graph-gtx1050/initial.csv)
includes every linear residual and target in order, with space-separated
vectors for iterations, restart counts and unknowns. `solve_s` is
synchronized model.solve time. The `numerical_solution_seconds` column
comes from DarcyWarp. Phase measurements can overlap. The model
constructor or reset is `setup_s`. `wall_s` spans setup through solve and
fresh-model context exit. Peak memory is a process high-water mark, using
CUDA pool usage or Vulkan logical buffer bytes, excluding driver memory.
These different accounting methods do not support a VRAM savings claim.

To reproduce from the repository root, set `dw` to the read-only checkout,
`ref` to native Warp's Python and `py` to the standalone wheel's Python.
Use a new output directory per grid. The example uses five levels.
Pass `--levels 9` to the comparison to test the production cap separately.

```sh
work=$(mktemp -d)
"$ref" -B platform/model_workflows.py dw "$dw" "$work/cpu" \
  --reference --device cpu --grid 129 257 --levels 5 --no-cuda-graph
"$py" -B platform/benchmark_darcy.py "$dw" --reference-python "$ref" \
  --grid 129 257 --levels 5 --heads "$work/cpu/heads.npy" \
  --repeat 2 --output "$work/comparison.json"
```
