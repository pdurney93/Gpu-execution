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

The explicit shallow-water shader adapts the contact-HLL flux, adaptive
MUSCL–Hancock reconstruction, split sources and CFL logic from
[FloodWarp 702f1b1](https://github.com/Lincoln-Environmental/floodwarp/tree/702f1b1e577822534adecbacc3862561b2f753ef/src/floodwarp)
in fv1_plus_kernels.py, fv2_kernels.py and full_swe_kernels.py.
Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
Distributed under AGPL-3.0-only. GPU Execution supplies the Vulkan
recording, data layout, checkpoint pool and application interface.
