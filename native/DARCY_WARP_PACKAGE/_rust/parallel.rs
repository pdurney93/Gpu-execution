// SPDX-License-Identifier: AGPL-3.0-or-later
// Shared C ABI with dw-python/src/kernels.rs. The opaque owner never moves,
// and its Python handle stays live until the last worker has returned.
type Task = unsafe extern "C" fn(usize, usize) -> bool;
type Broadcast = unsafe extern "C" fn(usize, Task, usize, usize, usize) -> bool;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Team {
    threads: usize,
    minimum: usize,
    workers: usize,
    broadcast: Broadcast,
}

thread_local! {
    static GRAPH_TEAM: std::cell::Cell<*const Team> = const { std::cell::Cell::new(std::ptr::null()) };
}

#[no_mangle]
pub extern "C" fn dw_graph_team(team: *const Team) -> *const Team {
    GRAPH_TEAM.with(|slot| slot.replace(team))
}

// A kernel can use the parallel path only when every writable argument
// has a proven owner per lane or is journalled, and the actual buffers
// do not introduce a dependency the kernel definition cannot see.
struct Region {
    start: usize,
    end: usize,
    writes: bool,
    owner: u16,
    item: usize,
    shape: [i32; 4],
    ndim: u16,
}

impl<T: Copy> Array<T> {
    fn region(self, writes: bool, owner: u16) -> Option<Region> {
        if self.data.is_null() {
            return Some(Region {
                start: 0,
                end: 0,
                writes,
                owner,
                item: 0,
                shape: [0; 4],
                ndim: 0,
            });
        }
        let mut bytes = size_of::<T>();
        for axis in (0..self.ndim as usize).rev() {
            let n = self.shape[axis] as usize;
            if n > 1 && self.strides[axis] as usize != bytes {
                return None; // A non-contiguous view keeps serial semantics.
            }
            bytes = bytes.checked_mul(n)?;
        }
        let start = self.data as usize;
        Some(Region {
            start,
            end: start.checked_add(bytes)?,
            writes,
            owner,
            item: size_of::<T>(),
            shape: self.shape,
            ndim: self.ndim,
        })
    }
}

impl Array<i32> {
    fn outside(self, count: i32, offset: i32) -> bool {
        if self.ndim != 1 || self.data.is_null() || self.shape[0] < count || offset < 0 {
            return false;
        }
        let Some(end) = offset.checked_add(count) else {
            return false;
        };
        (0..count).all(|i| !(offset..end).contains(&self.get([i])))
    }
}

#[inline(never)]
fn independent(regions: &[Option<Region>]) -> bool {
    for (i, a) in regions.iter().enumerate() {
        let Some(a) = a else { return false };
        if !a.writes || a.start == a.end {
            continue;
        }
        for (j, b) in regions.iter().enumerate() {
            let Some(b) = b else { return false };
            if i == j
                || (b.writes && j < i)
                || b.start == b.end
                || b.end <= a.start
                || a.end <= b.start
            {
                continue;
            }
            // Exact aliases are legal only if the same logical lane owns
            // all accesses, including reads from the alias.
            if a.owner == 0
                || a.owner != b.owner
                || a.start != b.start
                || a.item != b.item
                || a.shape != b.shape
                || a.ndim != b.ndim
            {
                return false;
            }
        }
    }
    true
}

// Partition flattened indices, keeping the original row-major order.
// Decode coordinates once per row, never in the hot inner loop.
#[inline]
fn rows<const R: usize>(
    shape: &[i32; 4],
    mut first: usize,
    end: usize,
    mut lane: impl FnMut([i32; 4]),
) {
    let width = shape[R - 1] as usize;
    while first < end {
        let mut tid = [0; 4];
        let mut row = first / width;
        for axis in (0..R - 1).rev() {
            let n = shape[axis] as usize;
            tid[axis] = (row % n) as i32;
            row /= n;
        }
        let left = first % width;
        let right = width.min(left + (end - first));
        for i in left..right {
            tid[R - 1] = i as i32;
            lane(tid);
        }
        first += right - left;
    }
}

unsafe extern "C" fn invoke<F: Fn(usize)>(cookie: usize, worker: usize) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: broadcast is synchronous and the closure stays on the
        // caller's stack until all worker invocations have finished.
        let work = unsafe { &*(cookie as *const F) };
        work(worker);
    }))
    .is_ok()
}

// SAFETY: the caller must prove that simultaneous work(i) calls for
// distinct worker indices never race, including through raw array aliases.
unsafe fn run<F: Fn(usize)>(team: &Team, lanes: usize, mode: usize, work: F) -> bool {
    unsafe {
        (team.broadcast)(
            team.workers,
            invoke::<F>,
            &work as *const F as usize,
            lanes,
            mode,
        )
    }
}

// SAFETY: generated code supplies a matching rank and an ownership check.
// No array data reference spans the barrier. Each worker owns one interval
// and one private log. Only the coordinator commits effects, in original
// lane order, with a bounded number of lanes in flight.
unsafe fn execute<const R: usize, T>(
    shape: &[i32; 4],
    team: *const Team,
    mode: usize,
    safe: impl FnOnce() -> bool,
    kernel: impl Fn([i32; 4], Option<&mut Vec<T>>),
    apply: impl Fn(T),
) -> i32 {
    let Some(team) = (unsafe { team.as_ref() }) else {
        return launch(shape, |tid| kernel(tid, None));
    };
    let lanes = shape
        .iter()
        .try_fold(1usize, |p, &n| p.checked_mul(n as usize));
    let Some(lanes) = lanes else { return 1 };
    if lanes < team.minimum || shape[R..].iter().any(|&n| n != 1) || !safe() {
        return launch(shape, |tid| kernel(tid, None));
    }
    catch_unwind(AssertUnwindSafe(|| {
        let workers = team.threads;
        let mut logs: Vec<Vec<T>> = if mode != 0 {
            (0..workers).map(|_| Vec::new()).collect()
        } else {
            Vec::new()
        };
        let mut first = 0;
        while first < lanes {
            let n = if mode == 0 {
                lanes
            } else {
                (lanes - first).min(65536)
            };
            let base = logs.as_mut_ptr();
            // SAFETY: broadcast calls each worker exactly once. The vectors
            // in logs are distinct and logs itself cannot reallocate here.
            let ok = unsafe {
                run(team, n, mode, |worker| {
                    let width = n / workers;
                    let tail = n % workers;
                    let lo = first + width * worker + worker.min(tail);
                    let hi = lo + width + usize::from(worker < tail);
                    let mut log = if mode == 0 {
                        None
                    } else {
                        Some(&mut *base.add(worker))
                    };
                    rows::<R>(shape, lo, hi, |tid| kernel(tid, log.as_deref_mut()));
                })
            };
            assert!(ok, "Rust kernel worker failed");
            for log in &mut logs {
                log.drain(..).for_each(&apply);
            }
            first += n;
        }
    }))
    .is_err() as i32
}
