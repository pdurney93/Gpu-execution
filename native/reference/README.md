# Independent hydrology checks

This unpublished CPU fixture crate is outside both runtime workspaces.
Run its tests with cargo test --locked --manifest-path native/reference/Cargo.toml.
The local-inertia oracle retains the FloodWarp 0.3.0 rounding option,
donor limiter, lake-at-rest and dry-cell checks. The sparse transport
oracle preserves both donors on reversing flows and enforces local
inventory. Richards columns retain the soil balance tests.

Sources came from dw-core and dw-coupling at 5b04ed0. The complete
coupling example and command-line runner for catchment_100.json are
archived there. No application can dispatch here through the platform.
