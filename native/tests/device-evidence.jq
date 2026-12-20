# SPDX-License-Identifier: AGPL-3.0-only
# Each entry represents one translated definition. Several specializations
# and several scenarios can exercise that same definition on one device.
def passed($level):
    [.runs[] | select(.level == $level)] | length > 0 and all(.[]; .validated);

. as $package |
[.definitions[] | select(.kind == "kernel" or .kind == "custom_kernel") |
    . as $def |
    (.status.runs // [] | group_by([.device, .adapter, .driver]))[] |
    {device: .[0].device, adapter: .[0].adapter, driver: .[0].driver, backend: .[0].backend,
     software: .[0].software, runs: .,
     mode: (if $def.single_invocation then "single" else $def.execution_mode end)}
] | group_by([.device, .adapter, .driver])[] |
{
    package: $package.package, source_commit: $package.source_commit,
    engine_commit: $package.engine_commit, device: .[0].device, adapter: .[0].adapter,
    driver: .[0].driver, software: .[0].software,
    dispatched: length,
    shader: (if .[0].backend == "vulkan" then length else null end),
    parallel: (map(select(.mode == "standard")) | length),
    single: (map(select(.mode == "single")) | length),
    checked: (map(select(.mode == "checked_parallel")) | length),
    ordered: (map(select(.mode == "ordered")) | length),
    isolated: (map(select(passed("kernel"))) | length),
    sequence: (map(select(passed("sequence"))) | length),
    model: (map(select(passed("model"))) | length),
    failed: (map(select(any(.runs[]; .validated == false))) | length),
    scenarios: ([.[].runs[] | select(.level == "model")] | group_by(.scenario) |
        map({case: .[0].scenario, passed: all(.[]; .validated)}))
} | if .dispatched != (.parallel + .single + .checked) then error("unexpected execution mode") else . end
