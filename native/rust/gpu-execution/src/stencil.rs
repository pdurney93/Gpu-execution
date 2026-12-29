// SPDX-License-Identifier: AGPL-3.0-only
//! Static, direction-major graph Laplacian and diagonal shift. The topology
//! is immutable. The caller supplies current coefficients on every launch.
use crate::{reduction::TiledDot, Buffer, Device, Result, Target};

/// A compact row permutation and up to sixteen directed links per row.
/// Input vectors and coefficients use packed order. Output and dot partners
/// use logical order. No symmetry of opposite edge weights is required.
pub struct PackedStencil {
    order: Buffer<i32>,
    links: Buffer<i32>,
    width: usize,
}

enum Product<'a> {
    Project(&'a Buffer<f64>),
    Residual(&'a Buffer<f64>),
}

impl PackedStencil {
    /// Validate at upload. `order[i]` is the packed row for logical row i.
    /// `links[k*n+t]` is the packed neighbour of t in direction k.
    /// -1 omits the face, -2 imposes a zero exterior correction.
    pub fn new(device: &Device, order: &[i32], links: &[i32]) -> Result<Self> {
        Self::with_prescribed(device, order, links, 1)
    }

    /// Keep distinct exterior indices for physical evaluations that share
    /// this correction topology. Index p in 0..prescribed is encoded as
    /// -2-p. All prescribed sites have zero correction. With prescribed=0
    /// only free neighbours and absent faces (-1) are allowed.
    pub fn with_prescribed(
        device: &Device,
        order: &[i32],
        links: &[i32],
        prescribed: usize,
    ) -> Result<Self> {
        let n = order.len();
        if prescribed > i32::MAX as usize {
            return Err("too many prescribed sites".into());
        }
        let count = prescribed as i32;
        if n == 0
            || !links.len().is_multiple_of(n)
            || !(1..=16).contains(&(links.len() / n))
            || links.len() + 2 * n > i32::MAX as usize
        {
            return Err("expected 1 to 16 full link planes and a nonempty i32 row map".into());
        }
        match device.target() {
            Target::Cpu => {}
            #[cfg(feature = "vulkan")]
            Target::Vulkan | Target::VulkanIndex(_) | Target::Arc => {
                let gpu = device.accelerator().ok_or("missing Vulkan session")?;
                gpu.require_f64()?;
                if gpu.storage_bindings < 7 {
                    return Err("fused stencil needs seven storage bindings".into());
                }
            }
            _ => return Err("packed stencils require CPU or physical Vulkan".into()),
        }
        let mut visited = vec![false; n];
        for &row in order {
            if row < 0 || row as usize >= n || visited[row as usize] {
                return Err("packed row map must be a permutation".into());
            }
            visited[row as usize] = true;
        }
        for &j in links {
            if j < -1 - count || j >= n as i32 {
                return Err("invalid packed neighbour".into());
            }
        }
        Ok(Self {
            order: device.upload(order)?,
            links: device.upload(links)?,
            width: links.len() / n,
        })
    }

    /// Immutable logical-to-packed map for dependent kernels on this device.
    pub fn order(&self) -> &Buffer<i32> {
        &self.order
    }

    /// Immutable direction planes, including original signed exterior indices.
    pub fn links(&self) -> &Buffer<i32> {
        &self.links
    }

    fn check(&self, fields: &Buffer<f64>, x: &Buffer<f64>, out: &Buffer<f64>) -> Result<()> {
        let n = self.order.len();
        let d = self.order.device();
        fields.check(d, (self.width + 2) * n, true, "stencil coefficients")?;
        x.check(d, n, true, "packed vector")?;
        out.check(d, n, true, "logical result")
    }

    /// Evaluate sum_k c[k,t]*(x[t]-x[j]) plus shift[t]*x[t], divided
    /// by scale[t]. Supply direction planes, then shift, then scale.
    /// Each active face uses two ordered FMAs (one at a zero boundary).
    /// Coefficients are numerical inputs. Callers own finite and nonzero
    /// scale checks and physical acceptance, including after parameter updates.
    pub fn apply(
        &self,
        fields: &Buffer<f64>,
        x: &Buffer<f64>,
        out: &mut Buffer<f64>,
    ) -> Result<()> {
        self.check(fields, x, out)?;
        #[cfg(feature = "vulkan")]
        if x.device().target() != Target::Cpu {
            return gpu::run(self, fields, x, out, None);
        }
        let n = self.order.len();
        let c = fields.host();
        let x = x.host();
        let links = self.links.host();
        let y = out.host_mut();
        for (i, &t) in self.order.host().iter().enumerate() {
            let t = t as usize;
            let mut a = 0.;
            for k in 0..self.width {
                let slot = k * n + t;
                let j = links[slot];
                if j != -1 {
                    a = c[slot].mul_add(x[t], a);
                    if j >= 0 {
                        a = (-c[slot]).mul_add(x[j as usize], a);
                    }
                }
            }
            y[i] = c[self.width * n + t].mul_add(x[t], a) / c[(self.width + 1) * n + t];
        }
        Ok(())
    }

    /// Apply and form the first projection against a logical vector without
    /// reading the result back from global memory. Same order as TiledDot.
    /// The product goes to element zero. Extra slots can hold later projections.
    pub fn apply_dot(
        &self,
        fields: &Buffer<f64>,
        x: &Buffer<f64>,
        out: &mut Buffer<f64>,
        basis: &Buffer<f64>,
        work: &mut TiledDot,
        scalar: &mut Buffer<f64>,
    ) -> Result<()> {
        self.product(fields, x, out, Product::Project(basis), work, scalar)
    }

    /// Form the true logical residual `rhs - A*x` and its squared norm.
    /// Only the first element of `square` changes. The operator uses the
    /// same row and scaling as `apply`, and the sum uses the TiledDot tree.
    /// No projected residual estimate or host decision enters this operation.
    pub fn residual_norm_squared(
        &self,
        fields: &Buffer<f64>,
        x: &Buffer<f64>,
        residual: &mut Buffer<f64>,
        rhs: &Buffer<f64>,
        work: &mut TiledDot,
        square: &mut Buffer<f64>,
    ) -> Result<()> {
        self.product(fields, x, residual, Product::Residual(rhs), work, square)
    }

    fn product(
        &self,
        fields: &Buffer<f64>,
        x: &Buffer<f64>,
        out: &mut Buffer<f64>,
        operation: Product<'_>,
        work: &mut TiledDot,
        scalar: &mut Buffer<f64>,
    ) -> Result<()> {
        self.check(fields, x, out)?;
        let n = self.order.len();
        if work.len != n {
            return Err("stencil and reduction lengths differ".into());
        }
        let d = work.partials.device();
        x.check(d, n, true, "projection input")?;
        let partner = match operation {
            Product::Project(basis) => basis,
            Product::Residual(rhs) => rhs,
        };
        partner.check(d, n, true, "logical operand")?;
        scalar.check(d, 1, false, "projection result")?;
        #[cfg(feature = "vulkan")]
        if d.target() != Target::Cpu {
            return gpu::run(self, fields, x, out, Some((operation, work, scalar)));
        }
        self.apply(fields, x, out)?;
        match operation {
            Product::Project(basis) => work.dot(out, basis, scalar),
            Product::Residual(rhs) => {
                for (value, b) in out.host_mut().iter_mut().zip(rhs.host()) {
                    *value = b - *value;
                }
                work.dot(out, out, scalar)
            }
        }
    }
}

#[cfg(feature = "vulkan")]
mod gpu {
    use super::{Buffer, PackedStencil, Product, Result, TiledDot};
    use crate::reduction::projection::gpu::{complete, lane, tree};
    use cubecl::prelude::*;

    #[cube]
    fn row(t: usize, links: &[i32], c: &[f64], x: &[f64], #[comptime] width: usize) -> f64 {
        let n = x.len();
        let h = x[t];
        let mut a = 0.0f64;
        #[unroll]
        for k in 0usize..width {
            let slot = k * n + t;
            let j = links[slot];
            if j != -1i32 {
                let weight = c[slot];
                a = fma(weight, h, a);
                if j >= 0i32 {
                    a = fma(-weight, x[j as usize], a);
                }
            }
        }
        fma(c[width * n + t], h, a) / c[(width + 1usize) * n + t]
    }

    #[cube(launch)]
    fn apply(
        order: &[i32],
        links: &[i32],
        c: &[f64],
        x: &[f64],
        out: &mut [f64],
        #[comptime] width: usize,
    ) {
        let i = ABSOLUTE_POS;
        if i < order.len() {
            out[i] = row(order[i] as usize, links, c, x, width);
        }
    }

    #[cube(launch)]
    fn apply_dot(
        order: &[i32],
        links: &[i32],
        c: &[f64],
        x: &[f64],
        out: &mut [f64],
        partner: &[f64],
        partials: &mut [f64],
        #[comptime] width: usize,
        #[comptime] shuffle: bool,
        #[comptime] residual: bool,
    ) {
        let local = lane(shuffle);
        let i = CUBE_POS * 256usize + local;
        let mut term = 0.0f64;
        if i < order.len() {
            let value = row(order[i] as usize, links, c, x, width);
            if comptime!(residual) {
                let r = partner[i] - value;
                out[i] = r;
                term = r * r;
            } else {
                out[i] = value;
                term = value * partner[i];
            }
        }
        let total = tree(term, local, shuffle);
        if local % 32usize == 0usize && i / 32usize < partials.len() {
            partials[i / 32usize] = total;
        }
    }

    type Projection<'a> = (Product<'a>, &'a mut TiledDot, &'a mut Buffer<f64>);

    pub(super) fn run(
        s: &PackedStencil,
        fields: &Buffer<f64>,
        x: &Buffer<f64>,
        out: &mut Buffer<f64>,
        dot: Option<Projection<'_>>,
    ) -> Result<()> {
        let d = x.device();
        let gpu = d.accelerator().ok_or("missing Vulkan session")?;
        out.invalidate();
        if let Some((operation, work, scalar)) = dot {
            let (partner, residual) = match operation {
                Product::Project(basis) => (basis, false),
                Product::Residual(rhs) => (rhs, true),
            };
            work.partials.invalidate();
            apply_dot::launch(
                &gpu.client,
                crate::accelerator::count(work.len.div_ceil(256) * crate::LANES as usize),
                CubeDim::new_1d(256),
                s.order.arg(),
                s.links.arg(),
                fields.arg(),
                x.arg(),
                out.arg(),
                partner.arg(),
                work.partials.arg(),
                s.width,
                work.uses_shuffle(),
                residual,
            );
            d.submitted();
            complete(work, scalar)
        } else {
            apply::launch(
                &gpu.client,
                crate::accelerator::count(x.len()),
                CubeDim::new_1d(crate::LANES),
                s.order.arg(),
                s.links.arg(),
                fields.arg(),
                x.arg(),
                out.arg(),
                s.width,
            );
            d.submitted();
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_boundaries_and_failed_requests() -> Result<()> {
        let d = Device::cpu();
        for (order, links) in [
            ([0, 0], [0, 1]),
            ([2, 1], [0, 1]),
            ([0, 1], [-3, 0]),
            ([0, 1], [0, 2]),
        ] {
            assert!(PackedStencil::new(&d, &order, &links).is_err());
        }
        let a = PackedStencil::new(&d, &[2, 0, 1], &[1, 0, 1, -2, 2, -1])?;
        let links = [1, 0, 1, -4, 2, -1];
        assert!(PackedStencil::with_prescribed(&d, &[2, 0, 1], &links, 2).is_err());
        assert!(PackedStencil::with_prescribed(&d, &[0], &[-2], 0).is_err());
        assert!(PackedStencil::with_prescribed(&d, &[0], &[-1], usize::MAX).is_err());
        let indexed = PackedStencil::with_prescribed(&d, &[2, 0, 1], &links, 3)?;
        assert_eq!(indexed.links().read()?, links);
        assert_eq!(indexed.order().read()?, [2, 0, 1]);
        let mut c = d.upload(&[1., 3., 4., 2., 4., 6., 4., 1., 2., 2., 1., 2.])?;
        let x = d.upload(&[1., 2., 4.])?;
        let v = d.upload(&[1., 2., 3.])?;
        let mut y = d.zeros(3)?;
        let mut work = TiledDot::new(&d, 3)?;
        let mut dot = d.zeros(1)?;
        a.apply_dot(&c, &x, &mut y, &v, &mut work, &mut dot)?;
        assert_eq!(y.read()?, [8., 2.5, -3.]);
        assert_eq!(dot.read()?, [4.]);
        indexed.apply(&c, &x, &mut y)?;
        assert_eq!(y.read()?, [8., 2.5, -3.]);
        let foreign = Device::cpu().zeros(1)?;
        let mut wrong = TiledDot::new(&d, 2)?;
        assert!(a
            .apply_dot(&c, &x, &mut y, &v, &mut wrong, &mut dot)
            .is_err());
        assert!(a.apply(&foreign, &x, &mut y).is_err());
        assert_eq!(y.read()?, [8., 2.5, -3.]);
        c.write(&[1., 3., 4., 2., 4., 6., 0., 0., 0., 1., 1., 1.])?;
        a.apply(&c, &x, &mut y)?;
        assert_eq!(y.read()?, [8., 1., -5.]);
        let mut norms = d.upload(&[-1., 77.])?;
        a.residual_norm_squared(&c, &x, &mut y, &v, &mut work, &mut norms)?;
        assert_eq!(y.read()?, [-7., 1., 8.]);
        assert_eq!(norms.read()?, [114., 77.]);
        let other = Device::cpu().zeros(3)?;
        assert!(a
            .residual_norm_squared(&c, &x, &mut y, &other, &mut work, &mut norms)
            .is_err());
        assert_eq!(y.read()?, [-7., 1., 8.]);
        assert_eq!(norms.read()?, [114., 77.]);
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a physical Vulkan adapter"]
    fn packed_products_match_cpu_and_standalone_dot() -> Result<()> {
        let device = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
        assert_ne!(device.target(), Target::Cpu);
        for (n, k) in [(1, 1), (33, 4), (259, 16), (65537, 6)] {
            let order: Vec<_> = (0..n as i32).rev().collect();
            let mut links = Vec::new();
            let mut fields = Vec::new();
            let mut x = Vec::new();
            for i in 0..n * k {
                links.push(match i % 19 {
                    0 => -1,
                    1 => -2,
                    2 => -5,
                    _ => ((i * 31 + 3) % n) as i32,
                });
                fields.push((i % 73) as f64 / 53.);
            }
            for i in 0..n {
                x.push((i % 43) as f64 / 7. - 3.);
                fields.push((i % 71) as f64 / 173.);
            }
            for i in 0..n {
                fields.push((1 + (i % 17)) as f64);
            }
            let mut expected = Vec::new();
            for d in [&Device::cpu(), &device] {
                let a = PackedStencil::with_prescribed(d, &order, &links, 4)?;
                let c = d.upload(&fields)?;
                let x = d.upload(&x)?;
                let mut work = TiledDot::new(d, n)?;
                let mut y = d.empty(n)?;
                let mut scalar = d.empty(1)?;
                let before = d.stats();
                a.apply_dot(&c, &x, &mut y, &x, &mut work, &mut scalar)?;
                let after = d.stats();
                if d.target() != Target::Cpu {
                    assert_eq!(after.dispatches - before.dispatches, 2);
                    assert_eq!(after.d2h_count, before.d2h_count);
                    assert_eq!(after.allocations, before.allocations);
                }
                let mut result = y.read()?;
                result.push(scalar.read()?[0]);
                if d.target() == Target::Cpu {
                    expected = result;
                } else {
                    for (i, (a, b)) in expected.iter().zip(result).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "row {i} for {n}x{k}");
                    }
                }
                a.apply(&c, &x, &mut y)?;
                work.dot(&y, &x, &mut scalar)?;
                assert_eq!(y.read()?, expected[..n]);
                assert_eq!(scalar.read()?[0], expected[n]);
                let residual: Vec<_> = x.read()?.iter().zip(&expected).map(difference).collect();
                let separate = d.upload(&residual)?;
                work.dot(&separate, &separate, &mut scalar)?;
                let norm = scalar.read()?[0];
                let before = d.stats();
                a.residual_norm_squared(&c, &x, &mut y, &x, &mut work, &mut scalar)?;
                let after = d.stats();
                if d.target() != Target::Cpu {
                    assert_eq!(after.dispatches - before.dispatches, 2);
                    assert_eq!(after.d2h_count, before.d2h_count);
                    assert_eq!(after.allocations, before.allocations);
                }
                assert_eq!(y.read()?, residual);
                assert_eq!(scalar.read()?[0].to_bits(), norm.to_bits());
            }
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    fn difference((a, b): (&f64, &f64)) -> f64 {
        a - b
    }
}
