# Source and licence

This component is licensed under [AGPL-3.0-only](../../LICENSE).
It adapts the Rust orchestration, shader sources, build rules and tests
from [pdurney93/DarcyWarp at b057a7c](https://github.com/pdurney93/DarcyWarp/tree/b057a7c39c8f848f413b7e23cb7627b64393756e/vulkan).
The device context there was itself adapted from the
[GPU Execution Vulkan probe at f98bbdf](https://github.com/pdurney93/Gpu-execution/tree/f98bbdf/native/rust/vulkan-probe).
Keep source headers with redistributed files.

The GPU Execution adaptation separates the reusable plan from the CLI,
adds typed Cartesian field and exchange inputs, a common checked slice
and file decoder, structured results, explicit replay and endpoint access,
and makes the additional saturation, routing and directed plane kernels
optional. The source repository's Python scripts prepare and independently
audit compatible files. They are neither linked nor needed for Rust use.

The thermal reconstruction and linearization follow DarcyWarp dev
[_heat_tvd.py at 286b8a4](https://github.com/pdurney93/DarcyWarp/blob/286b8a474571ae62b1e7600250b68f6da203c538/DARCY_WARP_PACKAGE/_heat_tvd.py).

The kinematic equations follow DarcyWarp dev
[physics/sfr_kernels.py at 0feeecf](https://github.com/pdurney93/DarcyWarp/blob/0feeecff2977d2da7acd000efb38ecc398291d6b/DARCY_WARP_PACKAGE/physics/sfr_kernels.py),
including its adaptation of the MODFLOW 6 kinematic wave equations.
