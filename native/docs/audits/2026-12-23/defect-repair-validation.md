# Defect repair validation

## Source and scope

Validated on 2026-12-23 against the defect-repair changes ending at `58844cde43b8135b4ea229a5fab76765eddbc7cc` on `standalone-gpu-platform`.

- `086e04eaa1f92812773f8404c7ed7105d8457705` restores zero clamped-storage derivatives beyond aquifer bounds while separately allowing an inward return to anchor a component.
- `5bb26ddf33efc6a2afe80a5acfe5949bb2058ba0` adds typed Newton error provenance while preserving the existing string-error API.
- `426f79d0917806d3f3728a928847f57aaac89288` preactivates capacity-crossing contact states and restricts recovery to Newton's own recoverable variants.
- `fa2f32216401fe652925745cecd11dd0d93b7489` adds ambiguous backend-message regressions.
- `58844cde43b8135b4ea229a5fab76765eddbc7cc` pins the standalone Python build and test environment.

This record supplements, rather than replaces, the earlier scoped validation. It is not a full-workspace or hardware qualification.

## Executed numerical checks

The CPU numerical harness completed **24/24 tests**:

- Six core tests, including the original harmonic-flux/storage directional-Jacobian test and typed backend-provenance checks.
- Eighteen coupling, transport and contact tests, including capacity activation, the conductivity sweep, repeated cumulative inventories, and ambiguous backend failures.

The ambiguous-message regression injects each of these backend errors and requires unchanged propagation after exactly one backend call:

- `missing or singular CSR diagonal`
- `Newton line search stalled`
- `Newton iteration limit reached before physical acceptance`

The original directional-Jacobian test exposed and then verified correction of an above-top derivative regression. One-sided storage derivatives now apply only at exact storage contacts; beyond-bound anchoring is handled separately in component validation.

## Executed dependency check

A fresh Python 3.12 virtual environment installed `platform/requirements-validation.txt` with `--no-deps`. Runtime metadata confirmed exactly:

- NumPy 2.2.6
- mpmath 1.3.0
- setuptools 80.9.0
- wheel 0.45.1

The standalone script also disables build isolation and verifies these versions before running its Python suites.

## Still unexecuted

- Complete Cargo workspace and source-only export builds.
- End-to-end standalone Rust/Python/Mesa pipeline.
- A new 50-kernel CPU or software-Vulkan acceptance matrix.
- Physical-GPU execution.

No claim is made that these pending checks have passed.
