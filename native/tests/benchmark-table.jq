# SPDX-License-Identifier: AGPL-3.0-only
# Preserve batch intervals. Counter snapshots are cumulative through
# setup, the first dispatch and other cases in this benchmark process.
def measurements:
    .hardware.selector as $device |
    .result.comparisons[] as $case |
    ("cpu", "generic", "selected") as $policy |
    $case[$policy] |
    . as $sample |
    {
        family: $case.workload.family, precision: $case.workload.precision,
        rank: $case.workload.rank, elements: $case.elements, workers: $case.workers,
        device: (if $policy == "cpu" then "cpu" else $device end), policy: $policy,
        repeats, setup_and_upload_s, first_dispatch_and_sync_s,
        read_and_check_s, end_to_end_s, effective_gb_s, useful_gflop_s,
        adjusted_launches, max_abs_error: $case.max_abs_error,
        peak_engine_bytes: .finished.peak_bytes
    } + .timing +
    (reduce ("dispatches","validation_dispatches","synchronizations","allocations",
             "scratch_hits","h2d_bytes","d2h_bytes","d2d_bytes","paired_readbacks") as $key
        ({}; .[$key] = (if $sample.finished | has($key)
                        then $sample.finished[$key] - $sample.initial[$key] else null end)));
[measurements] as $rows |
($rows[0] | keys_unsorted) as $columns |
($columns, ($rows[] as $row | $columns | map($row[.]))) | @tsv
