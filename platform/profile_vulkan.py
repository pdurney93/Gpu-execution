# SPDX-License-Identifier: AGPL-3.0-only
"""Summarise an Nsight Systems SQLite export without instrumenting each launch."""
import argparse
from contextlib import closing
import ctypes
import json
from pathlib import Path
import sqlite3


class SolveRanges:
    """Optional NVTX ranges. There are no extra GPU waits."""

    def __init__(self, enabled):
        self.api = ctypes.CDLL("libnvToolsExt.so.1") if enabled else None
        self.count = 0

    def start(self):
        if self.api:
            self.api.nvtxRangePushA(b"measure" if self.count else b"first")

    def stop(self):
        if self.api:
            self.api.nvtxRangePop()
            self.count += 1


def merge(intervals):
    result = []
    for start, end, *_ in sorted(intervals):
        if not result or start > result[-1][1]:
            result.append([start, end])
        else:
            result[-1][1] = max(result[-1][1], end)
    return result


def duration(intervals):
    return sum(b - a for a, b in merge(intervals))


def analyse(db, start, end):
    sql = ("SELECT a.start, a.end, a.correlationId, a.endCorrelationId, s.value "
           "FROM VULKAN_API a JOIN StringIds s ON s.id = a.nameId "
           "WHERE a.start >= ? AND a.end <= ? ORDER BY a.start")
    api = {}
    for a, b, first, last, name in db.execute(sql, (start, end)):
        api.setdefault(name, []).append((a, b, first, last))
    report = dict(elapsed_ns=end - start, api={})
    for name in ("vkQueueSubmit", "vkQueueSubmit2", "vkWaitSemaphores", "vkBeginCommandBuffer",
                 "vkCreateComputePipelines", "vkCreateShaderModule", "vkCmdDispatch",
                 "vkCmdDispatchIndirect", "vkCmdCopyBuffer", "vkCmdPipelineBarrier"):
        spans = api.get(name, [])
        report["api"][name] = dict(count=len(spans), host_union_ns=duration(spans))
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='VULKAN_WORKLOAD'").fetchone():
        report["unavailable"] = "missing VULKAN_WORKLOAD"
        return report
    work = list(db.execute("SELECT start,end,correlationId FROM VULKAN_WORKLOAD "
                           "WHERE start >= ? AND end <= ? ORDER BY start", (start, end)))
    submits = api.get("vkQueueSubmit", []) + api.get("vkQueueSubmit2", [])
    frame = {}
    for a, b, first, last in submits:
        if last is None or first is None or last < first or last - first >= len(work):
            report["unavailable"] = "incomplete submit range"
            return report
        for key in range(first, last + 1):
            if key in frame:
                report["unavailable"] = "ambiguous queue correlation"
                return report
            frame[key] = a, b
    if not work or frame.keys() != {k for _, _, k in work}:
        report["unavailable"] = "incomplete Vulkan workload correlations"
        return report
    frontier = start
    gaps = []
    for a, b, key in work:
        entered, returned = frame[key]
        if a > frontier:
            gaps.append((a - frontier, max(0, min(entered, a) - frontier),
                         max(0, a - max(returned, frontier))))
        frontier = max(frontier, b)
    waits = api.get("vkWaitSemaphores", [])
    active = duration(work)
    overlap = duration(waits) + active - duration(waits + work)
    report.update(gpu_union_ns=active, wait_overlap_ns=overlap, tail_ns=end - frontier)
    for identifier, threshold in (("gaps", 0), ("over_1ms", 1_000_000)):
        group = [g for g in gaps if g[0] > threshold]
        report[identifier] = dict(count=len(group), total_ns=sum(g[0] for g in group),
                                  before_submit_ns=sum(g[1] for g in group),
                                  after_submit_ns=sum(g[2] for g in group))
    return report


def read(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        spans = list(db.execute("SELECT text,start,end FROM NVTX_EVENTS "
                                "WHERE text IN ('first','measure') AND end > start ORDER BY start"))
        if not spans:
            raise ValueError("no solve ranges found in " + path.name)
        result = []
        if spans[0][0] == "measure":
            spans.insert(0, ("before_measure", 0, spans[0][1]))
        for tag, start, end in spans:
            result.append(dict(range=tag, **analyse(db, start, end)))
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({path.stem: read(path) for path in args.traces}, indent=2))
