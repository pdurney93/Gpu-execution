# Isolated Warp acceptance

The [7b15601 validation report](results/7b15601/validation.md) records all 50 isolated CPU and software Vulkan results, including the three resident spatial fixtures. Physical qualification is still open.

Use a clean checkout, the normal Rust and Python extension build prerequisites, and a separate Python environment with NumPy for the candidate. From the repository root prepare the importer, reference interpreter and source checkout once.

```sh
cargo build --locked -p warp-import
python -m venv ../warp-reference
../warp-reference/bin/python -m pip install warp-lang==1.17.0 numpy
git clone --branch v1.17.0 --depth 1 https://github.com/NVIDIA/warp.git ../warp117
test "$(git -C ../warp117 rev-parse HEAD)" = f4c57f26f1e3936a89afd283e39fcabf6d548dc7
```

Run the isolated suite with one command. Use a new output directory outside the checkout each time.

```sh
GPU_EXECUTION_GPU_ONLY=1 python platform/accept.py ../warp117/warp/examples/core ../run-cuda --reference "$PWD/../warp-reference/bin/python" --device cuda:0
```

Replace the selector and output directory for each separate run. Other physical selectors are `vulkan:0`, `arc` and `rocm`. For development use `cpu` or `vulkan-software`, which explicitly disable GPU-only enforcement. Pass `--importer` if the executable is outside target/debug. The driver runs NVIDIA Warp on CPU in isolated Python processes. The candidate imports the original source files with the standalone loader and separate processes for each module specialization. Optional host-only imports are stubbed for isolated loading. This does not exercise external application integrations.

The output directory holds the initial arrays, both sets of final arrays, diagnostic logs, per-process inventories and matrix.json and matrix.csv. Zero exit requires every fixture to pass. Inspect the JSON fields for error distributions. The measurement object's stats cover setup through readback, while launch_stats cover the traced launch and synchronization. Process peak bytes are cumulative allocator telemetry. Synchronized wall time includes host overhead. The evidence does not provide GPU timestamp queries, per-kernel compiler timing or allocator high-water marks reset per launch.

The harness uses exact integer, unchanged-input and transpose comparisons, FP32 relative and absolute thresholds of 1e-5 and 1e-6 and FP64 thresholds of 1e-12 and 1e-13. For unnormalised FFTs the preselected bound is eight binary32 epsilons per butterfly stage in relative row 2-norm against NumPy complex128. Pointwise counts remain visible. The work queue uses a single consumer and sufficient backing storage for exact diagnostic comparison. This does not establish arbitrary concurrent scheduling. FDTD runs three source specializations with grid sizes 9, 13 and 17. The loader takes WARP_GLOBALS as JSON mapping absolute source paths to dictionaries of decimal strings. Use a fresh interpreter for a new specialization. Unresolved mutable globals and stale bindings must fail.

Every result is specific to the tested inputs, adapter and engine revision. A new documentation or evidence commit changes HEAD. To reproduce an archived run, check out the recorded engine revision in a separate worktree and rebuild. Never pool results across devices.
