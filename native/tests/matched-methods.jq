# SPDX-License-Identifier: AGPL-3.0-only
# Pair only equivalent intervals from one acceptance run. Keep missing
# measurements blank, including estimates unavailable for physical GPUs.
def interval_key:
    [.case, .interval, .layout, .run, .layers, .subcase];

def indexed:
    if (map(.scope) | map(select(. != null)) | unique | length) > 1 then
        error("conflicting timing scopes for " + .[0].case)
    else
        reduce .[] as $row ({};
            if has($row.method) then
                error("duplicate timing for " + $row.case + " on " + $row.method)
            else .[$row.method] = $row end)
    end;

["Warp CPU", "Rust CPU"] as $cpu |
($cpu + ((map(.method) | unique) - $cpu)) as $methods |
["validated","iterations","wall_s","estimated_uncontended_s","process_cpu_s","estimated_lost_s"] as $metrics |
(["case","interval","layout","run","layers","subcase","settings"] +
    [$methods[] as $method | $metrics[] | $method + " " + .],
 (group_by([interval_key, .settings])[] |
    indexed as $by_method |
    (.[0] | interval_key + [if .settings == null then null else (.settings | tojson) end]) +
    [$methods[] as $method | $metrics[] as $metric | $by_method[$method][$metric]])) | @csv
