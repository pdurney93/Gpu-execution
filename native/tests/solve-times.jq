# SPDX-License-Identifier: AGPL-3.0-only
# Preserve the existing columns. Keep absent phases blank and retain zero
# measurements. A reported counter can cover more work than a solve.
["case","method","interval","layout","run","layers","subcase","validated","wall_s",
 "estimated_uncontended_s","process_cpu_s","estimated_lost_s","scheduler_wait_s",
 "vm_steal_fraction","cgroup_throttled_s","iterations","compilation_s","graph_capture_s",
 "construction_and_upload_s","process_maxrss","peak_engine_bytes"] as $fields |
["imports","session_imports","inputs_and_interpolation","construction",
 "assembly_and_upload","end_to_end"] as $phases |
["allocations","dispatches","validation_dispatches","synchronizations",
 "paired_readbacks","h2d_bytes","d2h_bytes","d2d_bytes"] as $counts |
($fields + ($phases | map(. + "_s")) + ["layout_construction_s","layout_initialization_s"] +
    ($counts | map("reported_" + .)) + ["warmup_and_restore_s", "warmup_compilation_s"],
 (.[] as $row |
    ($row.counters // $row.stats) as $stats |
    ($fields | map($row[.])) + ($phases | map($row.seconds[.])) +
    [$row.layout_setup.construction_s,$row.layout_setup.initialization_s] +
    ($counts | map($stats[.])) + [$row.warmup_and_restore_s, $row.warmup_compilation_s])) | @tsv
