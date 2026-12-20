# Execution engine development log

## Starting point

The fast-forward from `d54d8e6` to `37d28af` on main retained 21 commits.
The baseline importer generated 215 functions out of 1,370 top-level kernel
definitions with `WARP_FLOAT=f64` at the following dev revisions.

| Production package | Revision | Translated | Top-level kernels |
|---|---|---:|---:|
| DarcyWarp | 10ce6aef75b41f269d7f4dff00efab61d30a47b2 | 110 | 461 |
| RichardsWarp | c33641ce4f9fc1166476f0b906fe3c7b56762791 | 49 | 365 |
| floodwarp | 702f1b1e577822534adecbacc3862561b2f753ef | 55 | 513 |
| SHANZ | 45a41d0f4faad6367f81224555ad6398aaac9c81 | 1 | 31 |

These counts use the importable packages, excluding repository examples and
tests. Vendored copies count in their respective packages. All four generated
crates passed CPU type checking. Vulkan type checking failed on constant
receivers for floating-point maximum in two crates. The original DarcyWarp
confined PCG case (17 by 13 cells, 100 m spacing, T = 50, R = 0.00025)
converged in 39 iterations on Warp 1.17 CPU. The initial converted build
stopped at the NaN check during diagonal setup.

## Inventory

Run `WARP_FLOAT=f64 cargo run --locked -p warp-import -- inventory PACKAGE report.json --build cpu`.
Use a fresh path per build. The sibling `report.crate` contains generated
source and must remain with the original project's permitted users. The JSON
includes per-definition status, direct call dependencies, annotations,
registration sites and operation counts. Nested and custom kernel decorators
are reported separately from ordinary top-level declarations. Dynamic Python
can register more functions at runtime. Static detection cannot enumerate every
possible specialization. Null denotes unmeasured evidence. Compiling the
entire generated crate does not prove device dispatch or numerical agreement.
