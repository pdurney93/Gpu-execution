// SPDX-License-Identifier: AGPL-3.0-only
//! Frozen two-colour Galerkin V-cycle. Every row and parent is validated
//! at construction. No atomics, convergence decisions or host staging.
use crate::{Buffer, Device, Result, Target};
#[cfg(feature = "vulkan")]
mod gpu;

/// A preassembled bipartite operator. Pack red rows first, black rows
/// second. For each row t, the equation is diagonal[t]*x[t] minus the
/// sum of weights times adjacent x. Links and weights are direction-major.
/// -1 omits a neighbour. Boundary contributions belong in the diagonal.
/// The next level is supplied by the caller. Its child planes list precisely
/// the red residuals, in summation order, with -1 padding.
pub struct TwoColourLevel<'a> {
    pub red: usize,
    pub links: &'a [i32],
    pub weights: &'a [f64],
    pub diagonal: &'a [f64],
    pub children: &'a [i32],
    pub gain: f64,
}

struct Operator {
    n: usize,
    red: usize,
    width: usize,
    links: Buffer<i32>,
    // Direction weights followed by the diagonal and its reciprocal.
    fields: Buffer<f64>,
}

struct Transfer {
    children: Buffer<i32>,
    parent: Buffer<i32>,
    gain: f64,
    residual: Buffer<f64>,
    rhs: Buffer<f64>,
    correction: Buffer<f64>,
}

/// Persistent FP64 preconditioner with caller-supplied bottom sweep count.
/// A frozen plan owns its coefficients. Rebuild when any coefficient or
/// transfer changes. The right hand side can change on every application.
pub struct TwoColourCycle {
    levels: Vec<(Operator, Option<Transfer>)>,
    bottom_pairs: usize,
}

fn width(len: usize, n: usize) -> Result<usize> {
    if n == 0
        || !len.is_multiple_of(n)
        || !(1..=16).contains(&(len / n))
        || len + 2 * n > i32::MAX as usize
    {
        return Err("expected one to sixteen planes with i32 addressing".into());
    }
    Ok(len / n)
}

impl TwoColourCycle {
    pub fn new(d: &Device, levels: &[TwoColourLevel<'_>], bottom_pairs: usize) -> Result<Self> {
        if !(1..=64).contains(&levels.len()) || !(1..=1024).contains(&bottom_pairs) {
            return Err("expected 1..64 levels and 1..1024 bottom sweep pairs".into());
        }
        match d.target() {
            Target::Cpu => {}
            #[cfg(feature = "vulkan")]
            Target::Vulkan | Target::VulkanIndex(_) | Target::Arc => {
                let gpu = d.accelerator().ok_or("missing Vulkan session")?;
                gpu.require_f64()?;
                if gpu.storage_bindings < 5 {
                    return Err("two-colour cycle needs five storage bindings".into());
                }
            }
            _ => return Err("two-colour cycles require CPU or physical Vulkan".into()),
        }
        let mut plan = Vec::new();
        for (depth, l) in levels.iter().enumerate() {
            let n = l.diagonal.len();
            let red = l.red;
            let k = width(l.links.len(), n)?;
            if red > n || l.weights.len() != k * n || !l.gain.is_finite() {
                return Err("invalid two-colour level".into());
            }
            for (index, &j) in l.links.iter().enumerate() {
                if j < -1 || j >= n as i32 || (j >= 0 && (index % n < red) == ((j as usize) < red))
                {
                    return Err("edge must connect opposite colours or be absent".into());
                }
                if !l.weights[index].is_finite() {
                    return Err("nonfinite weight".into());
                }
            }
            let mut fields = Vec::with_capacity((k + 2) * n);
            fields.extend_from_slice(l.weights);
            fields.extend_from_slice(l.diagonal);
            for &a in l.diagonal {
                let inv = 1. / a;
                if !a.is_finite() || a <= 0. || !inv.is_finite() {
                    return Err("expected finite positive diagonal and inverse".into());
                }
                fields.push(inv);
            }
            let transfer = if let Some(coarse) = levels.get(depth + 1) {
                let nc = coarse.diagonal.len();
                width(l.children.len(), nc)?;
                // Invert the gather once. Each red row has one parent.
                let mut parent = vec![-1; red.max(1)];
                for (p, &child) in l.children.iter().enumerate() {
                    if child == -1 {
                        continue;
                    }
                    if child < 0 || child >= red as i32 || parent[child as usize] != -1 {
                        return Err("invalid or repeated red child".into());
                    }
                    parent[child as usize] = (p % nc) as i32;
                }
                if parent[..red].contains(&-1) {
                    return Err("missing red child".into());
                }
                Some(Transfer {
                    children: d.upload(l.children)?,
                    parent: d.upload(&parent)?,
                    gain: l.gain,
                    residual: d.empty(red.max(1))?,
                    rhs: d.empty(nc)?,
                    correction: d.empty(nc)?,
                })
            } else {
                if !l.children.is_empty() {
                    return Err("bottom level has no children".into());
                }
                None
            };
            plan.push((
                Operator {
                    n,
                    red,
                    width: k,
                    links: d.upload(l.links)?,
                    fields: d.upload(&fields)?,
                },
                transfer,
            ));
        }
        Ok(Self {
            levels: plan,
            bottom_pairs,
        })
    }

    /// Overwrite x from a zero initial correction. The previous contents
    /// of x and every internal scratch buffer are dead at entry.
    pub fn apply(&mut self, rhs: &Buffer<f64>, x: &mut Buffer<f64>) -> Result<()> {
        let first = &self.levels[0].0;
        rhs.check(first.links.device(), first.n, true, "fine RHS")?;
        x.check(first.links.device(), first.n, true, "fine correction")?;
        #[cfg(feature = "vulkan")]
        if rhs.device().target() != Target::Cpu {
            return gpu::visit(&mut self.levels, self.bottom_pairs, rhs, x);
        }
        visit(
            &mut self.levels,
            self.bottom_pairs,
            rhs.host(),
            x.host_mut(),
        );
        Ok(())
    }
}

impl Operator {
    fn adjacent(&self, t: usize, x: &[f64]) -> f64 {
        let mut sum = 0.;
        // Match the four-term grouping of the packed point operator.
        for start in (0..self.width).step_by(4) {
            let mut partial = 0.;
            for k in start..self.width.min(start + 4) {
                let index = k * self.n + t;
                let j = self.links.host()[index];
                if j >= 0 {
                    partial += self.fields.host()[index] * x[j as usize];
                }
            }
            sum += partial;
        }
        sum
    }
    fn sweep(&self, rhs: &[f64], x: &mut [f64], red: bool, first: bool) {
        let range = if red { 0..self.red } else { self.red..self.n };
        for t in range {
            let b = if first {
                rhs[t]
            } else {
                rhs[t] + self.adjacent(t, x)
            };
            x[t] = b * self.fields.host()[(self.width + 1) * self.n + t];
        }
    }
}

fn visit(levels: &mut [(Operator, Option<Transfer>)], pairs: usize, b: &[f64], x: &mut [f64]) {
    let ((op, transfer), rest) = levels.split_first_mut().unwrap();
    op.sweep(b, x, true, true);
    if let Some(plan) = transfer {
        op.sweep(b, x, false, false);
        let residual = plan.residual.host_mut();
        for i in 0..op.red {
            residual[i] = b[i] + op.adjacent(i, x) - op.fields.host()[op.width * op.n + i] * x[i];
        }
        let n = plan.rhs.len();
        for (i, r) in plan.rhs.host_mut().iter_mut().enumerate() {
            *r = 0.;
            for row in plan.children.host().chunks_exact(n) {
                if row[i] >= 0 {
                    *r += residual[row[i] as usize];
                }
            }
        }
        visit(rest, pairs, plan.rhs.host(), plan.correction.host_mut());
        for (i, value) in x[..op.red].iter_mut().enumerate() {
            *value += plan.gain * plan.correction.host()[plan.parent.host()[i] as usize];
        }
        op.sweep(b, x, false, false);
        op.sweep(b, x, true, false);
    } else {
        for _ in 0..pairs {
            op.sweep(b, x, false, false);
            op.sweep(b, x, true, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_level(d: &Device) -> Result<()> {
        let mut layers = [
            TwoColourLevel {
                red: 2,
                links: &[2, 3, 0, 1],
                weights: &[1.; 4],
                diagonal: &[2.; 4],
                children: &[0, 1],
                gain: 1.,
            },
            TwoColourLevel {
                red: 1,
                links: &[-1],
                weights: &[0.],
                diagonal: &[2.],
                children: &[],
                gain: 1.,
            },
        ];
        let mut plan = TwoColourCycle::new(d, &layers, 2)?;
        layers[0].children = &[0, 0];
        assert!(TwoColourCycle::new(d, &layers, 2).is_err());
        layers[0].children = &[0, -1];
        assert!(TwoColourCycle::new(d, &layers, 2).is_err());
        layers[0].children = &[0, 1];
        layers[0].links = &[1, 3, 0, 1];
        assert!(TwoColourCycle::new(d, &layers, 2).is_err());
        let mut rhs = d.upload(&[2., 4., 0., 0.])?;
        let mut x = d.upload(&[f64::NAN; 4])?;
        let before = d.stats();
        plan.apply(&rhs, &mut x)?;
        let after = d.stats();
        assert_eq!(after.allocations, before.allocations);
        assert_eq!(after.d2h_count, before.d2h_count);
        assert_eq!(x.read()?, [1.4375, 2.6875, 0.875, 1.375]);
        rhs.write(&[0.; 4])?;
        plan.apply(&rhs, &mut x)?;
        assert_eq!(x.read()?, [0.; 4]);
        Ok(())
    }

    fn mirrored_bottom(d: &Device) -> Result<()> {
        // Couple opposite lanes across workgroup boundaries and use
        // dyadic data to check every colour transition exactly.
        for red in [63, 128, 129] {
            let n = 2 * red;
            let mut links = Vec::new();
            let mut b = Vec::new();
            for i in 0..n {
                links.push((n - 1 - i) as i32);
                b.push((i % 17) as f64);
            }
            let one = [TwoColourLevel {
                red,
                links: &links,
                weights: &vec![1.; n],
                diagonal: &vec![2.; n],
                children: &[],
                gain: 1.,
            }];
            let mut plan = TwoColourCycle::new(d, &one, 7)?;
            let mut x = d.upload(&vec![f64::NAN; n])?;
            let rhs = d.upload(&b)?;
            plan.apply(&rhs, &mut x)?;
            let got = x.read()?;
            for t in 0..red {
                let mut a = b[t] * 0.5;
                let mut c = 0.;
                for _ in 0..7 {
                    c = (b[n - 1 - t] + a) * 0.5;
                    a = (b[t] + c) * 0.5;
                }
                assert_eq!([got[t], got[n - 1 - t]], [a, c]);
            }
        }
        Ok(())
    }

    #[test]
    fn topology_and_transfer_guards() -> Result<()> {
        two_level(&Device::cpu())?;
        mirrored_bottom(&Device::cpu())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a physical Vulkan adapter"]
    fn replay_overwrites_all_live_rows() -> Result<()> {
        let d = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
        assert_ne!(d.target(), Target::Cpu);
        two_level(&d)?;
        mirrored_bottom(&d)
    }
}
