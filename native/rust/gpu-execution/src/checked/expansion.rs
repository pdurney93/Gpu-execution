// SPDX-License-Identifier: AGPL-3.0-only
//! Optional per-launch accounting. Sample the existing counters at phase
//! boundaries. Never wait for a submission or change dispatch policy.
use crate::Device;
use std::{cell::RefCell, collections::HashMap, sync::atomic::Ordering::Relaxed, time::Instant};

thread_local! {
    static CURRENT: RefCell<Option<Expansion>> = const { RefCell::new(None) };
}

struct Expansion {
    dispatches: usize,
    reads: usize,
    last: Instant,
    phase: &'static str,
    counts: HashMap<String, u64>,
}

impl Expansion {
    fn close(&mut self, device: &Device) {
        let now = Instant::now();
        let m = &device.0.metrics;
        let end = m.dispatches.load(Relaxed);
        let reads = m.d2h_count.load(Relaxed);
        for (kind, delta) in [
            ("dispatches", end - self.dispatches),
            ("readbacks", reads - self.reads),
            ("host_ns", now.duration_since(self.last).as_nanos() as usize),
        ] {
            if delta > 0 {
                *self
                    .counts
                    .entry(format!("{}_{}", self.phase, kind))
                    .or_default() += delta as u64;
            }
        }
        self.dispatches = end;
        self.reads = reads;
        self.last = now;
    }
}

pub fn begin(device: &Device) {
    CURRENT.replace(Some(Expansion {
        dispatches: device.0.metrics.dispatches.load(Relaxed),
        reads: device.0.metrics.d2h_count.load(Relaxed),
        last: Instant::now(),
        phase: "binding",
        counts: HashMap::new(),
    }));
}

pub fn finish(device: &Device) -> HashMap<String, u64> {
    let Some(mut record) = CURRENT.take() else {
        return HashMap::new();
    };
    record.close(device);
    record.counts
}

pub fn cancel() {
    CURRENT.take();
}

pub(super) fn phase(device: &Device, name: &'static str) {
    CURRENT.with_borrow_mut(|active| {
        if let Some(record) = active {
            record.close(device);
            record.phase = name;
        }
    });
}

pub(super) fn note(reason: &'static str) {
    CURRENT.with_borrow_mut(|active| {
        if let Some(record) = active {
            *record.counts.entry(reason.into()).or_default() += 1;
        }
    });
}
