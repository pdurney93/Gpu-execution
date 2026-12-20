# Native DarcyWarp and hydraulic coupling

This experimental path runs in the personal DarcyWarp fork. It needs the
Rust extension and NumPy for the solver. The coupled example also uses
DarcyWarp's existing transport package. No NVIDIA Warp import or installation
is needed in this process. An external producer may have its own dependencies.

## Run from a checkout

Use a current stable Rust toolchain and Python 3.12. Leave the checkout on
the Python path by running these commands in its root. The ordinary package
installation still includes the legacy Warp backend.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install 'maturin>=1.8,<2' numpy scipy pandas nvtx 'pytest>=9'
maturin develop --locked -m rust/dw-python/Cargo.toml --features vulkan
python -m examples.native_coupling --device cpu
python -m examples.native_coupling --device arc --output accepted.npz
bash rust/check-native.sh arc
```

Omit `--features vulkan` for a CPU-only build. See the [device guide](rust_gpu.md)
for other features, FP64 requirements and driver probes. A software Vulkan
adapter is explicitly selected with `vulkan-software`. No physical GPU has
been used to qualify this code. The Python tests skip when the native extension
is absent, so check the example as well.

## Which interfaces are covered

| Consumer or producer | Working interface | Limits |
| --- | --- | --- |
| DarcyWarp | `create_solver(dim=2, backend="rust-native", device=...)`, `build_from_fields`, `solve`, update methods, WEL, GHB, fixed-conductance DRN/RIV and accepted water receipts | Square uniform cells. No SFR routing on this path. |
| RichardsWarp | `richardswarp_interval` and the v1 grid and flow payloads. Native top-down arrays and integrated face volumes. | Orthogonal grids aligned to integer subdivisions of each groundwater cell. The theta-based conversion requires zero specific storage. |
| FloodWarp | `floodwarp_interval`, explicit or cumulative face volumes, finite-volume surface reservoir and returned depth | One co-located coarse layer. No SGS or structures. A predictor excludes the new groundwater exchange. |
| SHANZ | [Published DarcyWarp contact contract](https://github.com/pdurney93/DarcyWarp/blob/3fe45a5a70655c2936896448fbb075e9f2c324b7/DARCY_WARP_PACKAGE/solvers/SHANZ_COUPLING.md), production secant settings, bounded contact, accepted DRN/RIV rates and replay from previous heads | Native Picard iterations with an active set and a single backward Euler interval. The private scheduler, original Newton iteration, adaptive substeps and coastal hot start have not been reproduced. |

Only personal and public sources were used. The interfaces do not establish
end-to-end execution of private applications. Richards flow and surface
hydrodynamics remain producer responsibilities. Supplying integrated
volumes avoids reconstructing fluxes from endpoint rates.

## Direct groundwater calls

```python
import numpy as np
from DARCY_WARP_PACKAGE import create_solver

shape = (13, 17)
m = create_solver(dim=2, ny=shape[0], nx=shape[1], dx=1.,
                  backend="rust-native", device="cpu")
m.build_from_fields(10., .001, np.ones(shape), np.zeros(shape), 0.)
m.enable_water_receipts()
previous = np.full(shape, 2.)
head, info = m.solve(formulation="unconfined", K_field=1., zbot_field=0.,
                     ztop_field=5., sy=.25, ss=0., transient=True, dt=1.,
                     initial_head=previous, head_prev=previous)
receipt = m.accepted_water_receipt(head=head, info=info)
print(head.mean(), info["compute"], np.abs(receipt.cell_residual_rate).max())
```

Here time is in days, heads and widths in metres, recharge in m/day and
well entries in m³/day. Positive wells inject. Positive DRN, RIV and contact
discharge leaves groundwater. Unconfined Sy and Ss are scalar and use
current-Picard secant storage. Confined `storage_coeff` can be a field. The
accepted water receipt retains the physical storage change and separate
gross sources. An imposed contact is accounted as a reaction with storage,
separately from genuine constant-head cells.

For [layered 3D flow, channel coupling and adjoints](rust_gpu.md#layered-3d-darcywarp),
use the existing `build_from_layers` API with `dim=3`. The hydraulic packet
session in this guide currently couples to a 2D water table.

The native 2D solver uses V-FCG by default. Select `v`, `v-fcg`, `k` or
`k-fcg` explicitly if needed. The historical unconfined solver names select
the native Picard implementation. Check `solver_backend`, `requested_solver`
and `profile` in the returned information. Legacy scheduler defaults read
from `production_secant_sy_settings()` are listed in `warp_profile_defaults`.
The native solver rejects changes to those unsupported controls.

The [contact helper](../DARCY_WARP_PACKAGE/solvers/surface_contact_2d.py)
accepts the published argument names. For finite supply `b` it enforces
`h <= stage`, `q >= -b` and `(stage - h) * (q + b) = 0`. A dry cell
defaults to zero supply. Each active-set attempt starts from the same
physical history. The transient interval helper requires an explicit
`head_prev` equal to `initial_head`.

## Coupled transport

Use `CoupledTransportSolver(grids, backend="rust-native", device="arc")`
or another native device. The shared implicit solute matrix includes all
active domains and inter-domain donor links. Its [FP64 sparse solve](rust_gpu.md#general-sparse-equations)
runs through the same Rust backend. The host assembles the matrix, recovers
face fluxes, checks the mass ledger and handles rollback. The native path
accepts `auto` or `diagonal` preconditioning. The default NumPy transport
backend remains available. Without Warp its automatic preconditioner uses
diagonal scaling.

## Exchange and rollback

See [the runnable example](../examples/native_coupling.py) and
[transaction tests](../tests/test_native_hydraulic_coupling.py).

* Create a `HydraulicSession` with a built model, initial heads, start time
  and optional horizontal origin. Use seconds for every packet and the
  session clock. `trial` converts elapsed seconds to DarcyWarp days once.
* Give `trial` a `(grid, interval)` pair for each producer. Each member can
  also be its `transport_payload()` mapping. All packets must be continuous
  in time, geometry and water inventory. A changing sign on the same face
  requires separate chronological intervals.
* Richards bottom leakage is positive downward in native top-down order.
  Sum actual m³ per parent, divide by area and elapsed days for recharge.
  Opposing fine flows keep distinct solute donors. If baseline recharge is
  nonzero, choose `recharge_mode="add"` or `"replace"`.
* Surface predictors give available volumes after horizontal transport and
  other sources. On the contact mask, wet end volume equals
  `area * max(head - bed, 0)`. A dry surface can supply only the predictor's
  available water. The surface volume change enters groundwater with the
  opposite sign. Use `trial.surface_volume_end_m3 / dx**2` for corrected
  depth. The driver owns application of this field and any momentum change.
* If FloodWarp extraction and return already include Richards top exchange,
  set `link_soil_surface=True`. The session replaces these gross sources and
  the Richards top face with one set of shared links. Direct groundwater
  contact then requires an explicit mask. Remaining surface injections use
  the supplied external concentration.
* `accept(trial)` commits the head, clock and producer inventories.
  `reject(trial)` discards them. `checkpoint()` and `restore(state)` cover
  the hydraulic session. Checkpoint external solvers and transport separately
  when rolling back a previously committed interval. Stale trials are refused.
* `accept_with_transport` advances the coupled solute ledger before
  committing water. Supply actual mobile groundwater inventories in m³ with
  shape `(1, ny, nx)`. Their change must equal accepted storage. Their
  absolute values cannot in general be inferred from Sy or Ss. On failure
  the trial remains pending. Retry or reject it. To manage the solute
  step yourself, pass `trial.transport_intervals(...)` and `trial.exchanges`
  together to `CoupledTransportSolver.advance`.

## Check against a separate public FloodWarp installation

With [FloodWarp 0.3.0](https://github.com/Lincoln-Environmental/floodwarp/tree/5d1410dd4d3a2985ca587dcd7e5bcb051dcbaf6f)
installed in its own Python 3.14 environment, use its interpreter for the
first command only. Run the second with the native DarcyWarp environment.

```bash
/path/to/floodwarp-venv/bin/python examples/floodwarp_predictor.py surface.npz --method fv1_hancock
python -m examples.native_coupling --predictor surface.npz --device cpu --output accepted.npz
```

The producer runs one closed-domain step with a local depth perturbation,
no rain or infiltration. It snapshots cumulative diagnostic arrays before
the step because CPU arrays can share solver storage. The consumer reads
the numeric NPZ without pickle. It checks the water and solute budgets and
optionally saves corrected depths, heads and concentrations. This is a
single-step handoff. It leaves the evolved FloodWarp process untouched.

The public CPU producer was exercised with `fv1_hancock`, `fv1`, `li` and
`fv2`. The native consumer ran on Mesa software Vulkan. In all four tests
the absolute closed water error was below 6 × 10⁻¹⁵ m³. The tests use
synthetic Richards fields and the published DarcyWarp contact contract.
