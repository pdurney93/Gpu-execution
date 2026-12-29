// SPDX-License-Identifier: AGPL-3.0-only
//! Build the static diffusion hierarchy from a Cartesian field. Layout
//! and operation order follow DarcyWarp's AGPL-3.0-only reference at
//! 09d6bbf, vulkan/src/model.rs and vulkan/shaders/multigrid.comp.
//! This host preparation has no dependency on a GPU or a solved model.
use crate::support::{field, indices, Result};
use std::{
    fs::File,
    io::{BufReader, Read},
};

pub struct Grid {
    pub order: Vec<i32>,
    pub links: Vec<i32>,
    pub fields: Vec<f64>,
    pub initial: Vec<f64>,
    pub inputs: Vec<f64>,
    pub levels: Vec<Level>,
}

pub struct Level {
    pub red: usize,
    pub links: Vec<i32>,
    pub weights: Vec<f64>,
    pub diagonal: Vec<f64>,
    pub children: Vec<i32>,
}

struct Lattice {
    shape: [usize; 3],
    packed: Vec<usize>,
    red: usize,
    slots: Vec<i32>,
}

fn coords(i: usize, [nx, ny, _]: [usize; 3]) -> [usize; 3] {
    [i % nx, i / nx % ny, i / (nx * ny)]
}

impl Lattice {
    // Nonnegative slots identify free sites. Keep linear order within
    // each colour and distinguish every prescribed value from missing.
    fn new(shape: [usize; 3], mut slots: Vec<i32>) -> Self {
        let mut packed = Vec::new();
        let mut black = Vec::new();
        for (i, &slot) in slots.iter().enumerate() {
            if slot >= 0 {
                let [x, y, z] = coords(i, shape);
                if (x + y + z) % 2 == 0 {
                    packed.push(i);
                } else {
                    black.push(i);
                }
            }
        }
        let red = packed.len();
        packed.extend(black);
        for (t, &i) in packed.iter().enumerate() {
            slots[i] = t as i32;
        }
        Self {
            shape,
            packed,
            red,
            slots,
        }
    }

    fn links(&self) -> Vec<i32> {
        let n = self.packed.len();
        let mut links = vec![-1; 6 * n];
        let [nx, ny, _] = self.shape;
        for (t, &i) in self.packed.iter().enumerate() {
            let xyz = coords(i, self.shape);
            for (k, stride) in [1, nx, nx * ny].into_iter().enumerate() {
                if xyz[k] + 1 < self.shape[k] {
                    links[k * n + t] = self.slots[i + stride];
                }
                if xyz[k] > 0 {
                    links[(k + 3) * n + t] = self.slots[i - stride];
                }
            }
        }
        links
    }

    fn aggregate(&self, level: &mut Level, anchor: &[f64]) -> (Self, Vec<f64>, Vec<f64>) {
        let [nx, ny, nz] = self.shape;
        let shape = [nx.div_ceil(2), ny.div_ceil(2), nz.div_ceil(2)];
        let mut slots = vec![-1; shape.iter().product()];
        let n = self.packed.len();
        let mut parent = Vec::with_capacity(n);
        let mut corner = Vec::with_capacity(n);
        for &i in &self.packed {
            let [x, y, z] = coords(i, self.shape);
            let p = x / 2 + shape[0] * (y / 2 + shape[1] * (z / 2));
            slots[p] = 0;
            parent.push(p);
            corner.push(x % 2 + 2 * (y % 2) + 4 * (z % 2));
        }
        let next = Lattice::new(shape, slots);
        let m = next.packed.len();
        let mut kids = vec![-1; 8 * m];
        for (t, p) in parent.iter_mut().enumerate() {
            *p = next.slots[*p] as usize;
            kids[corner[t] * m + *p] = t as i32;
        }
        let mut coarse = vec![0.; 6 * m];
        let mut anchors = vec![0.; m];
        // Galerkin sums use all eight corners. Residual restriction
        // after red then black smoothing only needs the four red ones.
        for j in 0..8 {
            for i in 0..m {
                let child = kids[j * m + i];
                if child < 0 {
                    continue;
                }
                let t = child as usize;
                anchors[i] += anchor[t];
                for k in 0..3 {
                    let q = level.links[k * n + t];
                    if q >= 0 && parent[q as usize] != i {
                        let c = level.weights[k * n + t];
                        coarse[k * m + i] += c;
                        coarse[(k + 3) * m + parent[q as usize]] += c;
                    }
                }
            }
        }
        for j in [0, 3, 5, 6] {
            level.children.extend_from_slice(&kids[j * m..(j + 1) * m]);
        }
        (next, coarse, anchors)
    }
}

fn verify(n: usize, links: &[i32], fields: &[f64], scale: &[f64]) -> Result<Vec<f64>> {
    let mut frontier = Vec::new();
    let mut grounded = vec![false; n];
    let mut anchor = vec![0.; n];
    for t in 0..n {
        let mut diag = 0.;
        for k in 0..6 {
            let s = k * n + t;
            let c = fields[s];
            if c < 0. || (links[s] == -1 && c != 0.) {
                return Err("invalid or masked conductance".into());
            }
            diag += c;
            if links[s] < -1 {
                anchor[t] += c;
            }
        }
        if diag <= 0. || !diag.is_finite() || (scale[t] - diag).abs() > 8. * f64::EPSILON * diag {
            return Err("inconsistent principal diagonal".into());
        }
        if anchor[t] > 0. {
            grounded[t] = true;
            frontier.push(t);
        }
    }
    while let Some(i) = frontier.pop() {
        for k in 0..6 {
            let s = k * n + i;
            let j = links[s];
            if j >= 0 && fields[s] > 0. && !grounded[j as usize] {
                grounded[j as usize] = true;
                frontier.push(j as usize);
            }
        }
    }
    if grounded.contains(&false) {
        return Err("unrestrained diffusion component".into());
    }
    Ok(anchor)
}

pub fn read(file: File) -> Result<Grid> {
    let bytes = file.metadata()?.len();
    let mut input = BufReader::new(file);
    let mut magic = [0; 8];
    input.read_exact(&mut magic)?;
    let dims = indices(&mut input, 3)?;
    let mut total = 1usize;
    for &dim in &dims {
        if dim <= 0 || dim as usize > 16_000_000 / total {
            return Err("invalid Cartesian dimensions".into());
        }
        total *= dim as usize;
    }
    if &magic != b"DWVK0001" || bytes != 20 + 49 * total as u64 {
        return Err("invalid diffusion payload".into());
    }
    let shape = [dims[0] as usize, dims[1] as usize, dims[2] as usize];
    let mut state = vec![0; total];
    input.read_exact(&mut state)?;
    let h = field(&mut input, total)?;
    let mut fixed = Vec::new();
    let mut slots = Vec::with_capacity(total);
    for (&kind, &value) in state.iter().zip(&h) {
        if value.abs() >= 1e20 {
            return Err("invalid initial value".into());
        }
        slots.push(match kind {
            0 => -1,
            1 => 0,
            2 => {
                fixed.push(value);
                -1 - fixed.len() as i32
            }
            _ => return Err("invalid cell type".into()),
        });
    }
    let mut lattice = Lattice::new(shape, slots);
    let n = lattice.packed.len();
    if n == 0 {
        return Err("empty domain".into());
    }
    let mut initial = vec![0.; n];
    let mut order = Vec::with_capacity(n);
    for (i, &t) in lattice.slots.iter().enumerate() {
        if t >= 0 {
            order.push(t);
            initial[t as usize] = h[i];
        }
    }
    drop(h);
    let mut inputs = Vec::with_capacity(n + fixed.len());
    let q = field(&mut input, total)?;
    for &i in &lattice.packed {
        inputs.push(q[i]);
    }
    inputs.extend(fixed);
    drop(q);
    let mut fields = vec![0.; 8 * n];
    let scale = field(&mut input, total)?;
    for (t, &i) in lattice.packed.iter().enumerate() {
        fields[7 * n + t] = scale[i];
    }
    drop(scale);
    let mut adjacent = lattice.links();
    // Physical and correction faces alternate positive and negative
    // orientations. Smoothing groups the three positive directions.
    let mut links = Vec::with_capacity(6 * n);
    for k in [0, 3, 1, 4, 2, 5] {
        links.extend_from_slice(&adjacent[k * n..(k + 1) * n]);
    }
    for j in &mut adjacent {
        *j = (*j).max(-1);
    }
    let mut weights = vec![0.; 6 * n];
    for (k, stride) in [1, shape[0], shape[0] * shape[1]].into_iter().enumerate() {
        let face = field(&mut input, total)?;
        for (t, &i) in lattice.packed.iter().enumerate() {
            let f = face[i];
            let r = if links[(2 * k + 1) * n + t] == -1 {
                0.
            } else {
                face[i - stride]
            };
            fields[2 * k * n + t] = f;
            fields[(2 * k + 1) * n + t] = r;
            weights[k * n + t] = f;
            weights[(k + 3) * n + t] = r;
        }
    }
    let mut anchor = verify(n, &links, &fields, &fields[7 * n..])?;
    let mut levels = Vec::new();
    loop {
        let count = lattice.packed.len();
        let mut diagonal = anchor.clone();
        for (i, diag) in diagonal.iter_mut().enumerate() {
            for k in 0..3 {
                let a = k * count + i;
                let b = a + 3 * count;
                let f = if adjacent[a] < 0 { 0. } else { weights[a] };
                let r = if adjacent[b] < 0 { 0. } else { weights[b] };
                *diag += f + r;
            }
            if *diag <= 0. || !diag.is_finite() {
                return Err("invalid Galerkin diagonal".into());
            }
        }
        let mut level = Level {
            red: lattice.red,
            links: adjacent,
            weights,
            diagonal,
            children: Vec::new(),
        };
        if count < 128 || levels.len() == 8 {
            levels.push(level);
            break;
        }
        (lattice, weights, anchor) = lattice.aggregate(&mut level, &anchor);
        adjacent = lattice.links();
        levels.push(level);
    }
    Ok(Grid {
        order,
        links,
        fields,
        initial,
        inputs,
        levels,
    })
}
