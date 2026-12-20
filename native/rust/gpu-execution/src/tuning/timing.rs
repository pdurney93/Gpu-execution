// SPDX-License-Identifier: AGPL-3.0-only
//! Keep raw duration and scheduler counters. Never adjust physical device time.
use serde::Serialize;
use std::{collections::BTreeMap, fs, path::Path, time::Instant};

// The process clock includes work done by threads that exit mid-window.
// Task snapshots alone cannot account for those threads.
#[cfg(target_os = "linux")]
fn process_ns() -> Option<u64> {
    use rustix::time::{clock_gettime, ClockId};
    let t = clock_gettime(ClockId::ProcessCPUTime);
    u64::try_from(t.tv_sec)
        .ok()?
        .checked_mul(1_000_000_000)?
        .checked_add(u64::try_from(t.tv_nsec).ok()?)
}
#[cfg(not(target_os = "linux"))]
fn process_ns() -> Option<u64> {
    None
}

#[derive(Default)]
struct Snapshot {
    ticks: Option<(u64, u64)>,
    throttle: Option<u64>,
    threads: BTreeMap<u32, (u64, u64)>,
}

fn ticks() -> Option<(u64, u64)> {
    let data = fs::read_to_string("/proc/stat").ok()?;
    let mut fields = data.lines().next()?.split_whitespace().skip(1);
    let mut sum = 0u64;
    let mut value = 0;
    for _ in 0..8 {
        value = fields.next()?.parse().ok()?;
        sum = sum.checked_add(value)?;
    }
    Some((sum, value))
}
fn counter(path: &Path, key: &str) -> Option<u64> {
    for line in fs::read_to_string(path).ok()?.lines() {
        let mut fields = line.split_whitespace();
        if fields.next() == Some(key) {
            return fields.next()?.parse().ok();
        }
    }
    None
}
fn thread(path: &Path) -> Option<(u32, (u64, u64))> {
    let id = path.file_name()?.to_str()?.parse().ok()?;
    let values = fs::read_to_string(path.join("schedstat")).ok()?;
    let mut fields = values.split_whitespace();
    Some((
        id,
        (fields.next()?.parse().ok()?, fields.next()?.parse().ok()?),
    ))
}

impl Snapshot {
    fn now() -> Self {
        let mut threads = BTreeMap::new();
        if let Ok(tasks) = fs::read_dir("/proc/self/task") {
            for entry in tasks.flatten() {
                if let Some((id, values)) = thread(&entry.path()) {
                    threads.insert(id, values);
                }
            }
        }
        Self {
            ticks: ticks(),
            threads,
            throttle: counter(Path::new("/sys/fs/cgroup/cpu.stat"), "throttled_usec"),
        }
    }
    fn difference(
        &self,
        before: &Self,
        wall_s: f64,
        process_cpu_s: Option<f64>,
        cpu: bool,
    ) -> Timing {
        let mut run = 0u64;
        let mut wait = 0u64;
        let mut observed = 0;
        for (id, &(r, w)) in &self.threads {
            if let Some(&(old_r, old_w)) = before.threads.get(id) {
                if r >= old_r && w >= old_w {
                    run = run.saturating_add(r - old_r);
                    wait = wait.saturating_add(w - old_w);
                    observed += 1;
                }
            }
        }
        let share = match (before.ticks, self.ticks) {
            (Some((t0, s0)), Some((t, s))) if t > t0 && s >= s0 && s - s0 <= t - t0 => {
                Some((s - s0) as f64 / (t - t0) as f64)
            }
            _ => None,
        };
        let throttled = match (before.throttle, self.throttle) {
            (Some(a), Some(b)) if b >= a => Some((b - a) as f64 * 1e-6),
            _ => None,
        };
        let run = run as f64 * 1e-9;
        let wait = wait as f64 * 1e-9;
        // Weight overlapping worker waits by runnable exposure. Global
        // cgroup throttling may overlap task delay and is diagnostic only.
        let adjusted = match share {
            Some(steal) if cpu && run > 0. => {
                let service = (process_cpu_s.unwrap_or(run) / observed as f64).min(wall_s);
                let loss = wall_s.min(run + wait) * (1. - run / (run + wait) * (1. - steal));
                Some((wall_s - loss).max(service))
            }
            _ => None,
        };
        Timing {
            wall_s,
            process_cpu_s,
            estimated_lost_s: adjusted.map(|time| wall_s - time),
            observed_threads: observed,
            scheduler_run_s: (observed > 0).then_some(run),
            scheduler_wait_s: (observed > 0).then_some(wait),
            vm_steal_fraction: share,
            cgroup_throttled_s: throttled,
            estimated_uncontended_s: adjusted,
            peak_host_kib: counter(Path::new("/proc/self/status"), "VmHWM:"),
        }
    }
}

pub struct Window {
    before: Snapshot,
    process: Option<u64>,
    start: Instant,
}
impl Window {
    pub fn start() -> Self {
        Self {
            before: Snapshot::now(),
            process: process_ns(),
            start: Instant::now(),
        }
    }
    pub fn finish(self, cpu: bool) -> Timing {
        let elapsed = self.start.elapsed().as_secs_f64();
        let process = match (self.process, process_ns()) {
            (Some(a), Some(b)) => b.checked_sub(a).map(|ns| ns as f64 * 1e-9),
            _ => None,
        };
        Snapshot::now().difference(&self.before, elapsed, process, cpu)
    }
}
#[derive(Serialize, Debug)]
pub struct Timing {
    pub wall_s: f64,
    /// Aggregate process service time, which can exceed elapsed time.
    pub process_cpu_s: Option<f64>,
    pub estimated_lost_s: Option<f64>,
    pub observed_threads: usize,
    pub scheduler_run_s: Option<f64>,
    pub scheduler_wait_s: Option<f64>,
    pub vm_steal_fraction: Option<f64>,
    pub cgroup_throttled_s: Option<f64>,
    pub estimated_uncontended_s: Option<f64>,
    pub peak_host_kib: Option<u64>,
}
#[test]
fn delays_overlap_and_physical_durations_are_unadjusted() {
    let a = Snapshot {
        ticks: Some((100, 0)),
        threads: BTreeMap::from([(0, (0, 0)), (1, (0, 0))]),
        throttle: Some(0),
    };
    let b = Snapshot {
        ticks: Some((200, 10)),
        threads: BTreeMap::from([
            (0, (500_000_000, 500_000_000)),
            (1, (500_000_000, 500_000_000)),
        ]),
        throttle: Some(100_000),
    };
    let cpu = b.difference(&a, 1., None, true);
    assert!((cpu.estimated_uncontended_s.unwrap() - 0.5).abs() < 1e-12);
    assert_eq!(cpu.scheduler_wait_s, Some(1.));
    let host = b.difference(&a, 1., Some(1.5), true);
    assert_eq!(host.estimated_lost_s, Some(0.25));
    assert_eq!(host.estimated_uncontended_s, Some(0.75));
    let gpu = b.difference(&a, 1., Some(1.5), false);
    assert_eq!(gpu.process_cpu_s, Some(1.5));
    assert_eq!(gpu.estimated_lost_s, None);
    assert_eq!(gpu.estimated_uncontended_s, None);
    assert_eq!(
        b.difference(&b, 1., None, true).estimated_uncontended_s,
        None
    );
}
