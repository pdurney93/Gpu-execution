# GPU execution audit checks

The probes target pdurney93/Gpu-execution revision `8be14a4d01d1f9181bc5f7addfdfdc251dd57266`. They are independent of the full upstream modelling repositories. They print observed values so all mismatches remain visible in a single run. A zero shell exit status alone does not establish numerical agreement.

On Linux, install the Rust stable toolchain, a system linker and Mesa Vulkan with lavapipe. Use a reference Python environment with NumPy and warp-lang 1.17.0, plus a second environment with NumPy for the compiled bridge. Run from this directory with absolute paths.

```bash
bash run.sh /path/to/Gpu-execution /path/to/reference/bin/python /path/to/bridge/bin/python
```

The runner uses Cargo’s target directory for the engine. It generates the grouped Rust probe and the Python extension in a new temporary directory. Set CARGO_TARGET_DIR to the absolute path of the engine’s target directory to reuse dependencies for the grouped probe. It never writes to the engine source tree. It selects CPU and software Vulkan explicitly. The native checks can also be run alone with `python hydrology.py /path/to/dw cpu` or `python hydrology.py /path/to/dw vulkan-software`.

Two additional checks run independently after the engine build. The first compares strict kernel counts before and after adding an inert source comment. The second builds against the left field, edits a disposable copy to request the right field and launches in a fresh process. Use the bridge interpreter for the latter.

```bash
python discovery.py /absolute/path/to/target/debug/warp-import
/path/to/bridge/bin/python bridge/stale.py /absolute/path/to/target/debug/warp-import
```

## Expected results

| Check | Reference or invariant | Observed on the audited build |
|---|---|---|
| Nested fields | Left [21, 10], right [203, 101] | Both returned [203, 101] |
| Changed source | Reject a stale extension or execute the new right field | Returned the old left field |
| Comment-only edit | Two discovered definitions for each run | Changed from 1/1 to 2/2 |
| Two-worker update | Atomic total 2 for wp.where and 1 for ternary | Both totals 1 |
| acos just outside ±1 | 0 and π under Warp 1.17 | Both NaN |
| Graph fill, integer view | Replay 1.25 and accept an int32 view | 7 and a value error |
| Inferred full dtype | Preserve 16777217 as int32 and 1.000000000001 as FP64 | Both became FP32 |
| Manning power | Compare to Warp CPU over 100,000 positive depths | CPU identical. Mesa changed 68 direct results by one FP32 ULP. Introducing a temporary changed 77,651, up to 22 ULP |
| Cached masked scatter | No physical dispatch, with an explicit skipped outcome | One completed launch in trace despite zero dispatches |
| Grouped Rust | A negative first member skipped and a second contribution of 7 applied | CPU 7, Mesa 0 |
| Hydrostatic catchment | Pressure heads unchanged | 1.65 mm maximum change in one hour |
| Finite surface supply | At 100 mm supply, 75 mm remains ponded | Singular diagonal |
| Two unequal periods | Mean inflow 0.00100497236 m³/day | 0.00500276242 m³/day |

## Additional evidence

The results directory includes selected observations from the original audit. The million-cell and 50 × 50 native snapshots are point-in-time debug runs under shared load. The JSON timings are diagnostic. The million-cell parity file compares all active heads against each other and against the repository’s stored MODFLOW 6 heads. The source fixture and output arrays are excluded.

The tuner log used forced non-default scheduling on an isolated copy of a calibration profile. It checks whether a saved choice is applied. Timing conclusions cannot be drawn from it. The repeated CPU and Vulkan tests cover overlapping cases.

The coverage tables contain one row per source definition. Separate compiled record variants are outside that count. The first four packages are the Lincoln-Environmental translation corpus. The personal DarcyWarp scan is separate and was static only. The unsupported table includes the original diagnostic under the tested settings, FP64 alias, checked on, ordered off. Blank build counts mean that no successful aggregate result was recorded. For RichardsWarp, the compiler process received SIGKILL during the aggregate Vulkan check. The independent module checks all passed in 16 batches, summarised in richards-batches.log. No generated model source, original solver code or model datasets are included.

## Reading the results

- `suites.json` summarises raw Cargo test outcomes. An initial host assertion inherited checked execution, then passed in its intended configuration. The first cold SHANZ multiresolution case exceeded its solver deadline. The matching retry used the warm-up from the acceptance script. The report records both attempts.
- `external-scenarios.csv` lists the scenario JSON reports produced by the external tests and independent drivers. The filename identifies the original report. Counts exclude standalone reference runs. A missing entry may indicate a test that stopped before writing a report. Blank counters mean the driver supplied no corresponding value. The reported fields column uses an explicit field count or the number of top-level error or metric entries.
- `software-vulkan-traces.csv` groups completed trace records from passing software Vulkan reports by module, name, translation ID, execution mode, specialisation and precision. These keys can represent variants of the same definition. The separate cross-project test enables ordered execution. A completed trace can include a skipped launch. Use dispatch counters to check how much work reached the runtime.
- `selected-comparisons.json` retains field errors and selected physical diagnostics for several cases. The fields have different units and should be interpreted individually.

## Transient history diagnostic

After running the repository's `warp-import` history test with the pinned Lincoln-Environmental DarcyWarp checkout, the bridge Python environment needs NumPy, pytest and the original solver dependencies. The result directory must contain `history-extension` and the Warp CPU reference NPZ files produced by the test. The command below reads the trusted test driver from the specified engine checkout, adds one field snapshot before its original execution-mode assertion and runs the three affected comparisons in temporary directories. It prints the original return codes, the checked launch counts and every field difference. The audit retains the failing group in the Cargo summary.

```bash
/path/to/bridge/bin/python history_fields.py /path/to/Gpu-execution /path/to/DarcyWarp /path/to/model-results
```

The packed driver stops on the first CPU execution-mode assertion. After that run, use the same environment and its six Warp reference files to inspect each case independently. The diagnostic saves the candidate fields before the assertion and catches assertion failures per case so the remaining cases can run. It records the failures alongside numerical comparisons. The unmodified group’s outcome in `suites.json` remains failed.

```bash
/path/to/bridge/bin/python packed_fields.py /path/to/Gpu-execution /path/to/DarcyWarp /path/to/model-results
```
