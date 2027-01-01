// SPDX-License-Identifier: AGPL-3.0-only
//! Static topology. Numerical Galerkin sums, diagonal checks and solves run on the device.
use crate::{schedule::Schedule, sensitivity::Sensitivity, Result};

// Read directly into aligned storage. Never allocate a second byte copy
// of a multi-step derivative history. On failure the caller drops the model.
pub(crate) fn append_f64(
    file: &mut impl crate::Source,
    values: &mut Vec<f64>,
    count: usize,
) -> Result<()> {
    let start = values.len();
    values.resize(start + count, 0.);
    read_field(file, &mut values[start..])
}

pub(super) fn read_field(file: &mut impl crate::Source, tail: &mut [f64]) -> Result<()> {
    // SAFETY: a mutable f64 slice is initialized, contiguous with no
    // padding, and all possible byte sequences are valid f64 values.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(tail.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(tail))
    };
    file.read_exact(bytes)?;
    if cfg!(target_endian = "big") {
        for x in tail {
            *x = f64::from_bits(u64::from_le(x.to_bits()));
        }
    }
    Ok(())
}

pub type Params = [i32; 32];
/// State retained from decoding the immutable finite-volume grid.
/// Revalidating a new forcing must cover the same connected components.
pub(super) struct PeriodGrid {
    pub version: u8,
    pub doubles: usize,
    pub indices: usize,
    pub unrestrained: Vec<Vec<usize>>,
}

impl Schedule {
    pub(super) fn check_grounding(&mut self, n: usize, unrestrained: &[Vec<usize>]) -> Result<()> {
        let s = self;
        // A common displacement bound applies to a connected component
        // without prescribed heads. Only share a device reduction when
        // every free row belongs to one permanent component.
        let confined = !s.convertible
            || s.forcing[2 * n + s.fixed..3 * n + s.fixed]
                .iter()
                .all(|&height| height < 0.);
        s.shared_restraint = confined && unrestrained.len() == 1 && unrestrained[0].len() == n;
        for step in &s.steps {
            let transfer = step.ghb as usize - s.upload;
            let storage = step.storage as usize - s.upload;
            for rows in unrestrained {
                let mut anchored = false;
                for &r in rows {
                    // A convertible cell can dry. Never count its capacity,
                    // yield or a switching exchange as a permanent datum.
                    let confined = !s.convertible || s.forcing[2 * n + s.fixed + r] < 0.;
                    if s.forcing[transfer + r] > 0.
                        || (step.transient && confined && s.forcing[storage + r] > 0.)
                    {
                        anchored = true;
                        break;
                    }
                }
                if !anchored && !s.river_restraint(step, rows, n) {
                    return Err("ungrounded free component with singular diagonal".into());
                }
            }
        }
        Ok(())
    }
}

pub struct Model {
    pub(super) period_grid: Option<PeriodGrid>,
    pub levels: Vec<Params>,
    pub planes: bool,
    pub indices: Vec<i32>,
    pub input: Vec<f64>,
    // Lattice owners of positive and incoming faces, in fine solver order.
    pub face_owners: Vec<[u32; 4]>,
    pub doubles: usize,
    pub z_size: usize,
    pub rows: usize,
    pub cells: usize,
    pub restart: usize,
    pub schedule: Option<Schedule>,
    pub sensitivity: Option<Sensitivity>,
}

fn offset(size: &mut usize, count: usize) -> i32 {
    let start = *size;
    *size += count;
    start as i32
}

// Host-only geometry. The loader caps the lattice at 16 million cells.
// Precompute boundary bits once to avoid a division on every face.
#[derive(Clone, Copy, Default)]
struct Site {
    id: u32,
    edges: u8,
}

fn order_sites(slots: &[i32], count: usize, shape: [usize; 3], lines: bool) -> (Vec<Site>, usize) {
    let mut order = vec![Site::default(); count];
    let mut red = 0;
    let mut black = count;
    for (id, &slot) in slots.iter().enumerate() {
        if slot < 0 {
            continue;
        }
        let [x, y, z] = coords(id, shape);
        let mut edges = 0u8;
        for (axis, q) in [x, y, z].into_iter().enumerate() {
            if q + 1 < shape[axis] {
                edges |= 1 << axis;
            }
            if q > 0 {
                edges |= 1 << (axis + 3);
            }
        }
        let site = Site {
            id: id as u32,
            edges,
        };
        if (x + y + if lines { 0 } else { z }) % 2 == 0 {
            order[red] = site;
            red += 1;
        } else {
            black -= 1;
            order[black] = site;
        }
    }
    debug_assert_eq!(red, black);
    // Preserve ascending DIS order within each colour and child corner.
    order[red..].reverse();
    (order, red)
}

// DIS pass-through cells carry no unknown or hydraulic resistance.
// Only the vertical face from one owning cell to the next crosses a gap.
pub(crate) fn vertical_owner(state: &[u8], id: usize, stride: usize, down: bool) -> Option<usize> {
    let mut next = id;
    loop {
        next = if down {
            next.checked_add(stride)?
        } else {
            next.checked_sub(stride)?
        };
        if *state.get(next)? != 3 {
            return Some(next);
        }
    }
}

// Horizontal coarsening can combine columns with different gaps. Keep
// a Galerkin level only if every aggregate still has at most one upper
// and one lower neighbour. Never invent a connection at the skipped z.
fn vertical_parents(parents: &[(u32, u8)], down: &[i32], total: usize) -> Option<Vec<[i32; 2]>> {
    let mut links = vec![[-1; 2]; total];
    for (i, &j) in down.iter().enumerate() {
        if j < 0 {
            continue;
        }
        let top = parents[i].0 as usize;
        let bottom = parents[j as usize].0 as usize;
        if (links[top][0] >= 0 && links[top][0] != bottom as i32)
            || (links[bottom][1] >= 0 && links[bottom][1] != top as i32)
        {
            return None;
        }
        links[top][0] = bottom as i32;
        links[bottom][1] = top as i32;
    }
    Some(links)
}

fn coords(i: usize, shape: [usize; 3]) -> [usize; 3] {
    [
        i % shape[0],
        (i / shape[0]) % shape[1],
        i / (shape[0] * shape[1]),
    ]
}

impl Model {
    pub fn directed(&self) -> bool {
        self.schedule.as_ref().is_some_and(|s| s.directed)
    }

    pub(super) fn low_offset(&self) -> usize {
        if self.directed() {
            self.levels[0][19] as usize
        } else {
            self.levels[0][18] as usize - 5 * self.rows
        }
    }

    pub fn load(path: &str, restart: usize, lines: bool) -> Result<Self> {
        Self::decode(std::fs::File::open(path)?, restart, lines)
    }
    pub fn decode(file: impl crate::Source, restart: usize, lines: bool) -> Result<Self> {
        Self::decode_for(file, restart, lines, None)
    }

    pub fn decode_for(
        mut file: impl crate::Source,
        restart: usize,
        lines: bool,
        bound_model: Option<&Self>,
    ) -> Result<Self> {
        let mut header = [0; 20];
        file.read_exact(&mut header)?;
        let wet_series = matches!(&header[..8], b"DWVK000A" | b"DWVK000B");
        let timeline = wet_series || matches!(&header[..8], b"DWVK0008" | b"DWVK0009");
        let derivatives = timeline || &header[..8] == b"DWVK0004";
        let directed = &header[..8] == b"DWVK0006";
        let storage_lakes = matches!(
            &header[..8],
            b"DWVK000J" | b"DWVK000K" | b"DWVK000L" | b"DWVK000M"
        );
        let routed = matches!(
            &header[..8],
            b"DWVK0007"
                | b"DWVK000C"
                | b"DWVK000D"
                | b"DWVK000E"
                | b"DWVK000F"
                | b"DWVK000G"
                | b"DWVK000H"
                | b"DWVK000I"
        );
        let convertible =
            storage_lakes || wet_series || routed || directed || &header[..8] == b"DWVK0005";
        if convertible && !cfg!(feature = "hydrology") {
            return Err(
                "nonlinear mobility, directed planes and routing require the hydrology feature"
                    .into(),
            );
        }
        let periods = timeline || convertible || &header[..8] == b"DWVK0003";
        let scheduled = periods || &header[..8] == b"DWVK0002";
        if (!scheduled && !derivatives && &header[..8] != b"DWVK0001")
            || !(1..=64).contains(&restart)
        {
            return Err("invalid fixture or restart".into());
        }
        let mut shape = [0; 3];
        for (s, bytes) in shape.iter_mut().zip(header[8..].as_chunks::<4>().0) {
            *s = u32::from_le_bytes(*bytes) as usize;
        }
        if directed && shape[2] != 1 {
            return Err("directed drain schedule must be a single plane".into());
        }
        if lines && directed {
            return Err("directed schedules require the plane hierarchy".into());
        }
        if lines && scheduled && !periods {
            return Err("re-export scheduled lines with explicit period types".into());
        }
        if lines && shape[2] < 2 {
            return Err("vertical lines require a multilayer fixture".into());
        }
        let cells = shape
            .iter()
            .try_fold(1usize, |a, b| a.checked_mul(*b))
            .ok_or("size overflow")?;
        if cells == 0
            || cells > 16_000_000
            || (!scheduled && !derivatives && file.size()? != 20 + 49 * cells as u64)
            || file.size()? < 20 + 49 * cells as u64
        {
            return Err("invalid dimensions or payload size".into());
        }
        let mut state = vec![0u8; cells];
        file.read_exact(&mut state)?;
        // Equal free masks imply fixed offsets between all three
        // layers within either colour. Horizontal aggregation preserves
        // that invariant even when the two colours have different sizes.
        let gaps = state.contains(&3);
        if gaps && !lines {
            return Err("vertical pass-through requires line relaxation".into());
        }
        let planes = lines
            && !gaps
            && shape[2] == 3
            && state.chunks_exact(cells / 3).skip(1).all(|plane| {
                plane
                    .iter()
                    .zip(&state)
                    .all(|(&a, &b)| (a == 1) == (b == 1))
            });
        // Stream one plane at a time. The six packed face arrays use
        // both orientations of the same canonical positive conductance.
        let mut data = vec![0.; cells];
        read_field(&mut file, &mut data)?;
        let mut fixed = vec![0.];
        let mut slots = vec![-1; cells];
        let mut n = 0usize;
        for (i, &kind) in state.iter().enumerate() {
            if !data[i].is_finite() || data[i].abs() >= 1e20 {
                return Err("invalid initial or source data".into());
            }
            match kind {
                0 | 3 => (),
                1 => {
                    slots[i] = n as i32;
                    n += 1;
                }
                2 => {
                    slots[i] = -1 - fixed.len() as i32;
                    fixed.push(data[i]);
                }
                _ => return Err("invalid cell state".into()),
            }
        }
        if !gaps {
            state = Vec::new();
        }
        let mut vertical = Vec::<[i32; 2]>::new();
        if n == 0 || (fixed.len() == 1 && !scheduled) {
            return Err("requires free rows and prescribed heads".into());
        }
        // Two maps, six faces, parent and child tables, and coarse links.
        let mut indices = Vec::with_capacity(12 * n);
        indices.resize(2 * n, 0i32);
        let mut input = vec![0.; 3 * n + fixed.len()];
        input[n..n + fixed.len()].copy_from_slice(&fixed);
        let source = n + fixed.len();
        let scale = source + n;
        let mut doubles = input.len()
            + if directed {
                2 * (n + fixed.len() - 1)
            } else {
                6 * n
            };
        // The directed plane uses h0 as the low head. Transient routing
        // needs separate immutable seed, previous and trial low fields.
        // Leave the four C0 face planes immediately before the high head.
        let linearized = std::env::var("DW_VK_LINEARIZE").as_deref() == Ok("1");
        let routed_pair =
            routed && !linearized && std::env::var("DW_VK_HEAD_PAIR").as_deref() == Ok("1");
        if routed_pair {
            doubles += (if lines && convertible { 3 } else { 7 }) * n;
        }
        if lines && convertible {
            // Preserve C0 before the heads. Each trial replaces only the
            // four horizontal fine weights with the current conductances.
            doubles += 4 * n;
        }
        let h = offset(&mut doubles, n + fixed.len());
        let rhs = offset(&mut doubles, n);
        let delta = offset(&mut doubles, n);
        let work = offset(&mut doubles, n);
        let partials = offset(&mut doubles, n.div_ceil(256) * 11); // two extra IMS reductions per workgroup
        let mut z_size = restart * n;
        let mut unrestrained = Vec::new();
        let mut levels: Vec<Params> = Vec::new();
        let mut face_owners = if linearized && !routed && !directed && cells <= 2_000_000 {
            vec![[u32::MAX; 4]; n]
        } else {
            Vec::new()
        };
        let mut previous: Vec<(u32, u8)> = Vec::new();
        let mut count = n;
        let base = scale + n;
        input.resize(base + 6 * n, 0.);
        loop {
            let fine = levels.is_empty();
            let (order, red) = order_sites(&slots, count, shape, lines);
            for (t, site) in order.iter().enumerate() {
                let id = site.id as usize;
                if fine {
                    let dis = slots[id] as usize;
                    indices[dis] = t as i32;
                    indices[n + t] = dis as i32;
                    input[t] = data[id];
                }
                slots[id] = t as i32;
            }
            if fine {
                read_field(&mut file, &mut data)?;
                for &value in &data {
                    if !value.is_finite() {
                        return Err("invalid initial or source data".into());
                    }
                }
                for (t, site) in order.iter().enumerate() {
                    input[source + t] = data[site.id as usize];
                }
                read_field(&mut file, &mut data)?;
                for (t, site) in order.iter().enumerate() {
                    let diagonal = data[site.id as usize];
                    if !diagonal.is_finite() || diagonal < 0. || (!scheduled && diagonal == 0.) {
                        return Err("nonpositive principal diagonal".into());
                    }
                    input[scale + t] = diagonal;
                }
            }
            let adj = indices.len() as i32;
            indices.resize(indices.len() + 6 * count, -1);
            for (axis, stride) in [1, shape[0], shape[0] * shape[1]].into_iter().enumerate() {
                if fine {
                    read_field(&mut file, &mut data)?;
                }
                let plus = axis * count;
                let minus = (axis + 3) * count;
                for (t, site) in order.iter().enumerate() {
                    let id = site.id as usize;
                    let has_next = site.edges & (1 << axis) != 0;
                    let has_prev = site.edges & (1 << (axis + 3)) != 0;
                    let (next, prev) = if gaps && axis == 2 {
                        if fine {
                            (
                                vertical_owner(&state, id, stride, true),
                                vertical_owner(&state, id, stride, false),
                            )
                        } else {
                            let [down, up] = vertical[id];
                            (usize::try_from(down).ok(), usize::try_from(up).ok())
                        }
                    } else {
                        (
                            has_next.then_some(id + stride),
                            has_prev.then_some(id.wrapping_sub(stride)),
                        )
                    };
                    let a = next.map_or(-1, |j| slots[j]);
                    let b = prev.map_or(-1, |j| slots[j]);
                    indices[adj as usize + plus + t] = a;
                    indices[adj as usize + minus + t] = b;
                    if fine {
                        if let Some(owners) = face_owners.get_mut(t) {
                            owners[0] = site.id;
                            if let Some(j) = prev {
                                owners[axis + 1] = j as u32;
                            }
                        }
                        let ca = data[id];
                        let cb = prev.map_or(0., |j| data[j]);
                        if !ca.is_finite()
                            || ca < 0.
                            || (a == -1 && ca != 0.)
                            || !cb.is_finite()
                            || cb < 0.
                            || (b == -1 && cb != 0.)
                        {
                            return Err("invalid or masked face conductance".into());
                        }
                        input[base + plus + t] = ca;
                        input[base + minus + t] = cb;
                    }
                }
            }
            if fine {
                data = Vec::new();
                // Follow only positive faces. A prescribed cell in a different
                // connected component is not a hydraulic restraint.
                let check_ground = !directed && !routed;
                let mut grounded = vec![false; if check_ground { count } else { 0 }];
                let mut frontier = Vec::new();
                for t in 0..count {
                    let mut diagonal = 0.;
                    for k in [0, 3, 1, 4, 2, 5] {
                        let slot = k * count + t;
                        let c = input[base + slot];
                        diagonal += c;
                        if check_ground && c > 0. && indices[adj as usize + slot] < -1 {
                            grounded[t] = true;
                        }
                    }
                    if !diagonal.is_finite()
                        || (!scheduled && diagonal == 0.)
                        || (diagonal - input[scale + t]).abs() > 8. * f64::EPSILON * diagonal
                    {
                        return Err("inconsistent principal diagonal".into());
                    }
                    if check_ground && grounded[t] {
                        frontier.push(t);
                    }
                }
                // First flood from all prescribed neighbours together. Only
                // components left over need a per-period restraint check.
                // Directed and routed plans have separate grounding proofs.
                for root in 0..=grounded.len() {
                    if root > 0 {
                        if grounded[root - 1] {
                            continue;
                        }
                        if !scheduled {
                            return Err("ungrounded free component".into());
                        }
                        grounded[root - 1] = true;
                        frontier.push(root - 1);
                    }
                    let mut rows = Vec::new();
                    while let Some(t) = frontier.pop() {
                        if root > 0 {
                            rows.push(indices[n + t] as usize);
                        }
                        for k in 0..6 {
                            let slot = k * count + t;
                            let j = indices[adj as usize + slot];
                            if j >= 0 && !grounded[j as usize] && input[base + slot] > 0. {
                                grounded[j as usize] = true;
                                frontier.push(j as usize);
                            }
                        }
                    }
                    if !rows.is_empty() {
                        unrestrained.push(rows);
                    }
                }
            }
            if directed {
                // Only +x and +y saturated conductances are required.
                // Keep +/- x,y indices, packed as x+,y+,x-,y-. Do this
                // after validating all six directions (including z=0).
                let begin = adj as usize;
                indices.copy_within(begin + 3 * count..begin + 5 * count, begin + 2 * count);
                indices.truncate(begin + 4 * count);
                if fine {
                    // Negative faces normally read their neighbour's +x/y
                    // slot. A prescribed owner has no free row. Give it two
                    // compact slots, addressed by the same signed link.
                    let mut prescribed = vec![0.; 2 * (fixed.len() - 1)];
                    if !prescribed.is_empty() {
                        for axis in 0..2 {
                            for i in 0..n {
                                let j = indices[begin + (2 + axis) * n + i];
                                if j < -1 {
                                    prescribed[2 * (-2 - j) as usize + axis] =
                                        input[scale + (4 + axis) * n + i];
                                }
                            }
                        }
                    }
                    input.truncate(scale + 3 * n);
                    input.extend_from_slice(&prescribed);
                    debug_assert_eq!(input.len(), h as usize);
                }
            }
            let weight = if fine && !directed {
                (scale + n) as i32
            } else {
                offset(&mut doubles, 6 * count)
            };
            // The fine directed diagonal is also the physical row scale.
            let diag = if fine && directed {
                scale as i32
            } else {
                offset(&mut doubles, count)
            };
            let inv = offset(&mut doubles, count);
            let anchor = offset(&mut doubles, count);
            // Anchor sums are dead once the Galerkin coefficients have
            // been built. Every cycle then replaces the complete RHS.
            let b = anchor;
            let x = if fine { 0 } else { offset(&mut z_size, count) };
            if let Some(prev) = levels.last_mut() {
                prev[9] = indices.len() as i32;
                for &(parent, _) in &previous {
                    indices.push(slots[parent as usize]);
                }
                let kids = indices.len();
                indices.resize(kids + if lines || directed { 4 } else { 8 } * count, -1);
                for (child, &(parent, slot)) in previous.iter().enumerate() {
                    indices[kids + slot as usize * count + slots[parent as usize] as usize] =
                        child as i32;
                }
                prev[10..16].copy_from_slice(&[kids as i32, count as i32, x, b, anchor, weight]);
            }
            // Vertical links already encode the successive free rows. A
            // negative upward link starts a segment, including after CHDs
            // or holes. Stable colour order partitions this compact list.
            let mut starts = 0;
            let mut red_lines = 0;
            let mut nlines = 0;
            if lines {
                starts = indices.len() as i32;
                for i in 0..count {
                    if indices[adj as usize + 5 * count + i] < 0 {
                        indices.push(i as i32);
                        nlines += 1;
                        red_lines += i32::from(i < red);
                    }
                }
            }
            levels.push([
                count as i32,
                red as i32,
                adj,
                weight,
                diag,
                inv,
                anchor,
                b,
                x,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                n as i32,
                h,
                0,
                source as i32,
                scale as i32,
                rhs,
                delta,
                work,
                partials,
                0,
                starts,
                red_lines,
                restart as i32,
                nlines,
                0,
            ]);
            if count < 128
                || levels.len() == if directed { 8 } else { 9 }
                || (lines && shape[..2] == [1, 1])
            {
                break;
            }
            let mut coarse = shape.map(|v| v.div_ceil(2));
            if lines {
                coarse[2] = shape[2];
            }
            let total = coarse.iter().product();
            slots = vec![-1; total];
            previous.clear();
            previous.reserve(count);
            count = 0;
            for site in &order {
                let [x, y, z] = coords(site.id as usize, shape);
                let layer = if lines { z } else { z / 2 };
                let parent = x / 2 + coarse[0] * (y / 2 + coarse[1] * layer);
                let slot = (x & 1) + 2 * (y & 1) + if lines { 0 } else { 4 * (z & 1) };
                previous.push((parent as u32, slot as u8));
                count += usize::from(slots[parent] < 0);
                slots[parent] = 0;
            }
            if gaps {
                let size = order.len();
                let down = adj as usize + 2 * size;
                let Some(links) = vertical_parents(&previous, &indices[down..down + size], total)
                else {
                    break;
                };
                vertical = links;
            }
            shape = coarse;
        }
        if routed_pair {
            input.resize(
                input.len() + (if lines && convertible { 3 } else { 7 }) * n,
                0.,
            );
        }
        if lines && convertible {
            let base = scale + n;
            input.extend_from_within(base..base + 2 * n);
            input.extend_from_within(base + 3 * n..base + 5 * n);
            debug_assert_eq!(input.len(), h as usize);
        }
        let sensitivity = if derivatives {
            Some(Sensitivity::read(
                &mut file,
                levels[0],
                &mut doubles,
                &indices,
                &input,
                header[7],
            )?)
        } else {
            None
        };
        let grid_doubles = doubles;
        let mut schedule = if scheduled {
            let layout = if let Some(old) = bound_model {
                if n != old.rows || cells != old.cells {
                    return Err("input layout changed, build a new plan".into());
                }
                old.schedule.as_ref()
            } else {
                None
            };
            Some(Schedule::read(
                &mut file,
                (&mut levels[0], &mut indices),
                &mut doubles,
                &input[scale..scale + n],
                fixed.len() - 1,
                header[7],
                (layout, None),
            )?)
        } else {
            None
        };
        if let Some(s) = &mut schedule {
            s.check_grounding(n, &unrestrained)?;
        }
        let period_grid =
            if !linearized && matches!(header[7], b'3' | b'5' | b'J' | b'K' | b'L' | b'M') {
                Some(PeriodGrid {
                    version: header[7],
                    doubles: grid_doubles,
                    indices: indices.len(),
                    unrestrained,
                })
            } else {
                None
            };
        if storage_lakes {
            if linearized {
                return Err("lake history differentiation is unsupported".into());
            }
            crate::lakes::bind(schedule.as_mut().unwrap(), n, &mut indices, &mut doubles)?;
        }
        if routed {
            crate::streams::bind(schedule.as_mut().unwrap(), &levels[0], &mut indices, &input)?;
        }
        if directed {
            let s = schedule.as_ref().unwrap();
            let start = s.steps[0].source as usize - s.upload;
            let offsets = s.steps[0].offsets as usize - s.upload;
            // A steady, convertible plane with prescribed heads and no
            // switching stresses uses the same directed face derivative.
            // Dynamic component checks still precede every shifted solve
            // and certify the unshifted endpoint on the device.
            let ghb = s.steps[0].ghb as usize - s.upload;
            let mut fixed_plane = s.fixed > 0 && s.forcing[offsets + n] == 0. && !linearized;
            if fixed_plane {
                for row in 0..n {
                    if s.forcing[start + row] < 0. || s.forcing[ghb + row] != 0. {
                        fixed_plane = false;
                        break;
                    }
                }
            }
            let mut inflow = false;
            for (r, &t) in indices[..n].iter().enumerate() {
                let level = input[t as usize];
                let bottom = s.forcing[n + r];
                if (level <= bottom && !(fixed_plane && s.forcing[start + r] == 0.))
                    || s.forcing[2 * n + s.fixed + r] <= 0.
                {
                    return Err("directed drain start must be wet and convertible".into());
                }
                let entries = &s.forcing[offsets..=offsets + n];
                for k in entries[r] as usize..entries[r + 1] as usize {
                    let pos = offsets + n + 1 + 4 * k;
                    if s.forcing[pos + 3] != 0. || s.forcing[pos + 1] != level {
                        return Err("expected a drain at the initial head".into());
                    }
                    inflow |= s.forcing[pos] > 0. && s.forcing[start + r] > 0.;
                }
            }
            if !inflow && !fixed_plane {
                return Err("missing positive source on drain switch".into());
            }
        }
        if let (Some(data), Some(plan)) = (&sensitivity, &schedule) {
            if (data.shared_k && data.pairs != plan.steps.len())
                || !data.pairs.is_multiple_of(plan.steps.len())
            {
                return Err(
                    "expected one derivative input per scheduled endpoint and direction set".into(),
                );
            }
        }
        let sensitivity = if linearized {
            if derivatives || !scheduled {
                return Err("linearization requires a physical schedule".into());
            }
            let history = schedule.as_ref().unwrap();
            let sensitivity = Sensitivity::linearized(&mut doubles, n, history.steps.len())?;
            // Keep temporal derivatives separate from the spatial action.
            doubles = doubles
                .checked_add(
                    crate::streams::derivative_width(history.wave)
                        * history.reaches
                        * history.steps.len(),
                )
                .ok_or("channel derivative overflow")?;
            i32::try_from(doubles)?;
            Some(sensitivity)
        } else {
            sensitivity
        };
        if routed_pair {
            let count = schedule.as_ref().unwrap().steps.len();
            if count > 1 {
                doubles = doubles
                    .checked_add(n * count)
                    .ok_or("low history overflow")?;
                i32::try_from(doubles)?;
            }
        }
        Ok(Self {
            period_grid,
            sensitivity,
            schedule,
            levels,
            planes,
            indices,
            input,
            face_owners,
            doubles,
            z_size,
            rows: n,
            cells,
            restart,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skip_only_explicit_vertical_gaps() {
        let states = [1, 3, 3, 2, 3, 0, 1];
        assert_eq!(vertical_owner(&states, 0, 1, true), Some(3));
        assert_eq!(vertical_owner(&states, 3, 1, false), Some(0));
        assert_eq!(vertical_owner(&states, 3, 1, true), Some(5));
        let parents = [(0, 0), (0, 1), (2, 0), (1, 1)];
        assert!(vertical_parents(&parents, &[2, 3, -1, -1], 3).is_none());
        assert_eq!(
            vertical_parents(&parents, &[2, -1, -1, -1], 3).unwrap()[2],
            [-1, 0]
        );
    }

    #[test]
    fn masked_layer_colours_and_face_boundaries() {
        // Keep an entire row empty, one CHD and irregular axis lengths.
        let mut slots = [0; 30];
        slots[5..10].fill(-1);
        slots[4] = -2;
        for lines in [false, true] {
            let (order, red) = order_sites(&slots, 24, [5, 3, 2], lines);
            let mut expected = Vec::new();
            for colour in 0..2 {
                if colour == 1 {
                    assert_eq!(expected.len(), red);
                }
                for z in 0..2 {
                    for y in 0..3 {
                        for x in 0..5 {
                            let id = x + 5 * y + 15 * z;
                            if slots[id] < 0 || (x + y + usize::from(!lines) * z) % 2 != colour {
                                continue;
                            }
                            expected.push(id as u32);
                            let site = order[expected.len() - 1];
                            assert_eq!(site.id, id as u32);
                            let mut mask = 0;
                            for (dir, exists) in [x < 4, y < 2, z < 1, x > 0, y > 0, z > 0]
                                .into_iter()
                                .enumerate()
                            {
                                mask |= u8::from(exists) << dir;
                            }
                            assert_eq!(site.edges, mask);
                        }
                    }
                }
            }
            assert_eq!(expected.len(), order.len());
        }
    }

    #[test]
    fn colour_map_and_component_checks() -> Result<()> {
        // Four cells in a row. The first is fixed. Removing the central
        // face leaves a positive diagonal but no datum on the far pair.
        let path = std::env::temp_dir().join(format!("dw-fixture-{}.bin", std::process::id()));
        let path = path.to_str().unwrap();
        for connected in [true, false] {
            let mut payload = b"DWVK0001".to_vec();
            for n in [4u32, 1, 1] {
                payload.extend(n.to_le_bytes());
            }
            payload.extend([2, 1, 1, 1]);
            let mid = f64::from(connected);
            for plane in [
                [1.; 4],
                [0.; 4],
                [1., 1. + mid, 1. + mid, 1.],
                [1., mid, 1., 0.],
                [0.; 4],
                [0.; 4],
            ] {
                for x in plane {
                    payload.extend(x.to_le_bytes());
                }
            }
            std::fs::write(path, payload)?;
            let result = Model::load(path, 24, false);
            if connected {
                let m = result?;
                assert_eq!(m.indices[..m.rows], [1, 0, 2]);
                assert_eq!(m.levels[0][1], 1);
                assert_eq!(&m.indices[6..9], &[2, 0, -1]);
            } else {
                assert_eq!(
                    result.err().unwrap().to_string(),
                    "ungrounded free component"
                );
            }
        }
        std::fs::remove_file(path)?;
        Ok(())
    }
}
