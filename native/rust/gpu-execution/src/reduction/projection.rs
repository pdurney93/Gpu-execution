// SPDX-License-Identifier: AGPL-3.0-only
//! A fixed FP64 tree for dot products and modified Gram-Schmidt.
//!
//! This order differs from both [super::Reduce] and the checked packet
//! evaluator. Callers explicitly select it by constructing [TiledDot].
//! The two dispatches match the 256-element reduction in DarcyWarp's
//! native Vulkan experiment. No graph or application kernel recognition.
use crate::{Buffer, Device, Result, Target};

/// Scratch for repeated products of vectors with the same positive length.
/// Only the scalar and the projected vector are observable outputs.
pub struct TiledDot {
    pub(crate) len: usize,
    pub(crate) partials: Buffer<f64>,
    #[cfg(feature = "vulkan")]
    shuffle: bool,
}

impl TiledDot {
    /// Allocate eight FP64 partials per 256 entries, including the tail.
    /// Supported on the CPU and physical Vulkan adapters with shaderFloat64.
    pub fn new(device: &Device, len: usize) -> Result<Self> {
        if len == 0 || len > i32::MAX as usize {
            return Err("expected a positive projection length within i32".into());
        }
        #[cfg(feature = "vulkan")]
        let mut shuffle = false;
        match device.target() {
            Target::Cpu => {}
            #[cfg(feature = "vulkan")]
            Target::Vulkan | Target::VulkanIndex(_) | Target::Arc => {
                let gpu = device.accelerator().ok_or("missing Vulkan session")?;
                gpu.require_f64()?;
                let limits = &gpu.adapter.as_ref().ok_or("missing Vulkan adapter")?.limits;
                if limits.max_invocations < 256
                    || limits.workgroup_size[0] < 256
                    || limits.workgroup_storage_bytes < 2112
                    || gpu.storage_bindings < 5
                {
                    return Err("unsupported projection workgroup or storage limits".into());
                }
                shuffle = limits.subgroup && limits.subgroup_sizes == [32, 32];
            }
            _ => return Err("tiled products require CPU or physical Vulkan".into()),
        }
        Ok(Self {
            len,
            partials: device.empty(8 * len.div_ceil(256))?,
            #[cfg(feature = "vulkan")]
            shuffle,
        })
    }

    /// True only on a device exposing fixed 32-wide compute subgroups.
    pub fn uses_shuffle(&self) -> bool {
        #[cfg(feature = "vulkan")]
        {
            self.shuffle
        }
        #[cfg(not(feature = "vulkan"))]
        {
            false
        }
    }

    /// Replace the first element with dot(x, y). Pass the same input
    /// twice for a squared norm. No readback or implicit host fence.
    pub fn dot(
        &mut self,
        x: &Buffer<f64>,
        y: &Buffer<f64>,
        scalar: &mut Buffer<f64>,
    ) -> Result<()> {
        let d = self.partials.device();
        x.check(d, self.len, true, "left vector")?;
        y.check(d, self.len, true, "right vector")?;
        scalar.check(d, 1, false, "dot result")?;
        #[cfg(feature = "vulkan")]
        if d.target() != Target::Cpu {
            return gpu::run(self, None, x, Some(y), scalar);
        }
        scalar.host_mut()[0] = self.cpu_product(x, y);
        Ok(())
    }

    fn cpu_product(&mut self, x: &Buffer<f64>, y: &Buffer<f64>) -> f64 {
        let mut terms = [0.; 32];
        for ((a, b), out) in x
            .host()
            .chunks(32)
            .zip(y.host().chunks(32))
            .zip(self.partials.host_mut())
        {
            terms.fill(0.);
            for i in 0..a.len() {
                terms[i] = a[i] * b[i];
            }
            *out = tree(terms);
        }
        self.finish()
    }

    /// Update w with fma(-coefficient, basis, w), then replace scalar with
    /// dot(w, next), or dot(w, w) if next is None. All buffers are checked
    /// before any update. The caller owns Hessenberg entries, stopping
    /// criteria and any additional orthogonalisation passes.
    pub fn project(
        &mut self,
        w: &mut Buffer<f64>,
        basis: &Buffer<f64>,
        next: Option<&Buffer<f64>>,
        coefficient: &Buffer<f64>,
        scalar: &mut Buffer<f64>,
    ) -> Result<()> {
        let d = self.partials.device();
        w.check(d, self.len, true, "projected vector")?;
        basis.check(d, self.len, true, "basis vector")?;
        if let Some(y) = next {
            y.check(d, self.len, true, "next vector")?;
        }
        coefficient.check(d, 1, true, "projection coefficient")?;
        scalar.check(d, 1, true, "projection result")?;
        #[cfg(feature = "vulkan")]
        if d.target() != Target::Cpu {
            return gpu::run(self, Some((w, coefficient)), basis, next, scalar);
        }
        let a = -coefficient.host()[0];
        for (x, b) in w.host_mut().iter_mut().zip(basis.host()) {
            *x = a.mul_add(*b, *x);
        }
        self.dot(w, next.unwrap_or(w), scalar)
    }

    /// Run ordered modified Gram-Schmidt passes. Seed products[0]
    /// with dot(w, basis[0]) first, e.g. using a fused operator.
    /// Each pass records one coefficient per vector, in basis order.
    /// The last slot after the coefficients receives the squared norm of
    /// the final vector. Any remaining slots are unchanged. No host fence.
    pub fn project_passes(
        &mut self,
        w: &mut Buffer<f64>,
        basis: &[Buffer<f64>],
        passes: usize,
        products: &mut Buffer<f64>,
    ) -> Result<()> {
        let d = self.partials.device().clone();
        let count = passes
            .checked_mul(basis.len())
            .ok_or("projection size overflow")?;
        if count == 0 || count >= i32::MAX as usize {
            return Err("expected a positive projection count with i32 slots".into());
        }
        products.check(&d, count + 1, false, "projection products")?;
        w.check(&d, self.len, true, "projected vector")?;
        for v in basis {
            v.check(&d, self.len, true, "basis vector")?;
        }
        for index in 0..count {
            let x = &basis[index % basis.len()];
            let next = if index + 1 < count {
                Some(&basis[(index + 1) % basis.len()])
            } else {
                None
            };
            #[cfg(feature = "vulkan")]
            if d.target() != Target::Cpu {
                gpu::update(self, w, x, next, products, index as u32)?;
                gpu::complete_at(self, products, index as u32 + 1)?;
                continue;
            }
            let a = -products.host()[index];
            for (y, b) in w.host_mut().iter_mut().zip(x.host()) {
                *y = a.mul_add(*b, *y);
            }
            products.host_mut()[index + 1] = self.cpu_product(w, next.unwrap_or(w));
        }
        Ok(())
    }

    fn finish(&mut self) -> f64 {
        self.partials.host_mut()[self.len.div_ceil(32)..].fill(0.);
        let mut totals = [0.; 256];
        for (k, block) in self.partials.host().chunks_exact(8).enumerate() {
            totals[k % 256] += serial(block);
        }
        let mut leaders = [0.; 8];
        for (terms, out) in totals.chunks_exact(32).zip(&mut leaders) {
            *out = tree(terms.try_into().unwrap());
        }
        serial(&leaders)
    }
}

fn serial(x: &[f64]) -> f64 {
    let mut total = x[0];
    for term in &x[1..] {
        total += *term;
    }
    total
}

fn tree(mut terms: [f64; 32]) -> f64 {
    for step in [16, 8, 4, 2, 1] {
        for j in 0..step {
            terms[j] += terms[j + step];
        }
    }
    terms[0]
}

#[cfg(feature = "vulkan")]
pub(crate) mod gpu {
    use super::{Buffer, Result, TiledDot};
    use cubecl::prelude::*;

    // CubeCL 0.11.4 emits SubgroupId as a member decoration, which
    // fails SPIR-V validation. Derive rank by integer scan instead.
    // Each full 32-wide subgroup claims one disjoint logical block.
    // Claim order need not be deterministic. Every block still reads
    // the same rows and stores the same ordered partial at its own index.
    #[cube]
    pub fn lane(#[comptime] shuffle: bool) -> usize {
        if comptime!(shuffle) {
            let counter = Shared::<[Atomic<u32>]>::new_slice(1usize);
            if UNIT_POS == 0u32 {
                counter[0usize].store(0u32);
            }
            sync_cube();
            let rank = plane_exclusive_sum(1u32);
            let mut start = 0u32;
            if rank == 0u32 {
                start = counter[0usize].fetch_add(32u32);
            }
            (plane_shuffle(start, 0u32) + rank) as usize
        } else {
            UNIT_POS as usize
        }
    }

    #[cube]
    pub(crate) fn tree(term: f64, local: usize, #[comptime] shuffle: bool) -> f64 {
        let mut value = term;
        if comptime!(shuffle) {
            #[unroll]
            for power in 0u32..5u32 {
                value += plane_shuffle_down(value, 16u32 >> power);
            }
        } else {
            let mut scratch: Shared<[f64]> = Shared::new_slice(256usize);
            scratch[local] = term;
            #[unroll]
            for power in 0u32..5u32 {
                sync_cube();
                let step = 16usize >> power;
                if local % 32usize < step {
                    value += scratch[local + step];
                    scratch[local] = value;
                }
            }
        }
        value
    }

    #[cube(launch)]
    fn dot(x: &[f64], y: &[f64], partials: &mut [f64], #[comptime] shuffle: bool) {
        let local = lane(shuffle);
        let i = CUBE_POS * 256usize + local;
        let mut term = 0.0f64;
        if i < x.len() {
            term = x[i] * y[i];
        }
        let total = tree(term, local, shuffle);
        if local % 32usize == 0usize && i / 32usize < partials.len() {
            partials[i / 32usize] = total;
        }
    }

    #[cube(launch)]
    fn project(
        w: &mut [f64],
        basis: &[f64],
        next: &[f64],
        scalar: &[f64],
        index: u32,
        partials: &mut [f64],
        #[comptime] norm: bool,
        #[comptime] shuffle: bool,
    ) {
        let local = lane(shuffle);
        let i = CUBE_POS * 256usize + local;
        let mut term = 0.0f64;
        if i < w.len() {
            let value = fma(-scalar[index as usize], basis[i], w[i]);
            w[i] = value;
            if comptime!(norm) {
                term = value * value;
            } else {
                term = value * next[i];
            }
        }
        let total = tree(term, local, shuffle);
        if local % 32usize == 0usize && i / 32usize < partials.len() {
            partials[i / 32usize] = total;
        }
    }

    #[cube(launch)]
    fn finish(partials: &[f64], scalar: &mut [f64], index: u32, #[comptime] shuffle: bool) {
        let local = lane(shuffle);
        let mut leaders: Shared<[f64]> = Shared::new_slice(8usize);
        let mut k = local * 8usize;
        let mut sum = 0.0f64;
        while k < partials.len() {
            let mut block = partials[k];
            #[unroll]
            for j in 1usize..8usize {
                block += partials[k + j];
            }
            sum += block;
            k += 2048usize;
        }
        let total = tree(sum, local, shuffle);
        if local % 32usize == 0usize {
            leaders[local / 32usize] = total;
        }
        sync_cube();
        if local == 0usize {
            let mut result = leaders[0usize];
            #[unroll]
            for j in 1usize..8usize {
                result += leaders[j];
            }
            scalar[index as usize] = result;
        }
    }

    pub(super) fn update(
        work: &mut TiledDot,
        w: &mut Buffer<f64>,
        x: &Buffer<f64>,
        next: Option<&Buffer<f64>>,
        coefficient: &Buffer<f64>,
        index: u32,
    ) -> Result<()> {
        let d = x.device();
        let gpu = d.accelerator().ok_or("missing accelerator")?;
        let blocks = crate::accelerator::count(work.len.div_ceil(256) * crate::LANES as usize);
        let lanes = CubeDim::new_1d(256);
        work.partials.invalidate();
        w.invalidate();
        project::launch(
            &gpu.client,
            blocks,
            lanes,
            w.arg(),
            x.arg(),
            next.unwrap_or(x).arg(),
            coefficient.arg(),
            index,
            work.partials.arg(),
            next.is_none(),
            work.shuffle,
        );
        d.submitted();
        Ok(())
    }

    pub(super) fn run(
        work: &mut TiledDot,
        update: Option<(&mut Buffer<f64>, &Buffer<f64>)>,
        x: &Buffer<f64>,
        next: Option<&Buffer<f64>>,
        scalar: &mut Buffer<f64>,
    ) -> Result<()> {
        if let Some((w, coefficient)) = update {
            self::update(work, w, x, next, coefficient, 0)?;
            return complete(work, scalar);
        }
        let d = x.device();
        let gpu = d.accelerator().ok_or("missing accelerator")?;
        let blocks = crate::accelerator::count(work.len.div_ceil(256) * crate::LANES as usize);
        let lanes = CubeDim::new_1d(256);
        work.partials.invalidate();
        dot::launch(
            &gpu.client,
            blocks,
            lanes,
            x.arg(),
            next.unwrap_or(x).arg(),
            work.partials.arg(),
            work.shuffle,
        );
        d.submitted();
        complete(work, scalar)
    }

    pub(crate) fn complete(work: &TiledDot, scalar: &mut Buffer<f64>) -> Result<()> {
        complete_at(work, scalar, 0)
    }
    pub(super) fn complete_at(work: &TiledDot, scalar: &mut Buffer<f64>, index: u32) -> Result<()> {
        let d = work.partials.device();
        let gpu = d.accelerator().ok_or("missing accelerator")?;
        scalar.invalidate();
        finish::launch(
            &gpu.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            work.partials.arg(),
            scalar.arg(),
            index,
            work.shuffle,
        );
        d.submitted();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_pass(d: &Device) -> Result<()> {
        let mut op = TiledDot::new(d, 3)?;
        let basis = [d.upload(&[1., 0., 0.])?, d.upload(&[0.5, 0.5, 0.])?];
        let mut w = d.upload(&[2., 4., 3.])?;
        let mut h = d.upload(&[99.; 6])?;
        op.dot(&w, &basis[0], &mut h)?;
        assert!(op.project_passes(&mut w, &basis, 3, &mut h).is_err());
        assert!(op.project_passes(&mut w, &basis, 0, &mut h).is_err());
        assert_eq!(w.read()?, [2., 4., 3.]);
        let before = d.stats();
        op.project_passes(&mut w, &basis, 2, &mut h)?;
        let after = d.stats();
        assert_eq!(after.allocations, before.allocations);
        assert_eq!(after.d2h_count, before.d2h_count);
        assert_eq!(w.read()?, [-0.75, 2.25, 3.]);
        assert_eq!(h.read()?, [2., 2., -1., 1.5, 14.625, 99.]);
        Ok(())
    }

    #[test]
    fn ordered_coefficients() -> Result<()> {
        two_pass(&Device::cpu())
    }

    #[test]
    fn cancellation_and_invalid_shape() -> Result<()> {
        let d = Device::cpu();
        let mut work = TiledDot::new(&d, 33)?;
        let mut terms = [0.; 33];
        terms[0] = 1e18;
        terms[1] = -1e18;
        terms[2] = 1.;
        terms[32] = 2.;
        let basis = d.upload(&[1.; 33])?;
        let mut w = d.upload(&terms)?;
        let mut scalar = d.upload(&[99.])?;
        work.dot(&w, &basis, &mut scalar)?;
        // 1 is added to 1e18 before cancellation. The tail is a
        // separate partial, added after the first 32-lane reduction.
        assert_eq!(scalar.read()?, [2.]);
        let other = Device::cpu().upload(&[0.5])?;
        let bad = d.upload(&terms[..32])?;
        assert!(work
            .project(&mut w, &basis, None, &other, &mut scalar)
            .is_err());
        assert!(work
            .project(&mut w, &basis, Some(&bad), &d.upload(&[0.5])?, &mut scalar)
            .is_err());
        assert_eq!(w.read()?, terms);
        assert_eq!(scalar.read()?, [2.]);
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a physical Vulkan device"]
    fn projection_matches_cpu_including_short_and_multi_pass_tails() -> Result<()> {
        let d = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
        assert_ne!(d.target(), Target::Cpu);
        two_pass(&d)?;
        let cpu = Device::cpu();
        for n in [1, 31, 32, 33, 255, 256, 257, 65535, 65536, 65537, 590202] {
            let mut x = Vec::new();
            let mut y = Vec::new();
            for i in 0..n {
                let mut a = (i % 71) as f64 / 13. - 3.;
                let mut b = (i % 67) as f64 / 23. - 1.;
                if i % 509 < 3 {
                    a = 1.;
                    b = [1e18, 1., -1e18][i % 509];
                }
                x.push(a);
                y.push(b);
            }
            let mut work = TiledDot::new(&d, n)?;
            let hardware = work.shuffle;
            let mut reference = TiledDot::new(&cpu, n)?;
            let mut expected = Vec::new();
            for session in [&cpu, &d, &d] {
                let suite = if session.target() == Target::Cpu {
                    &mut reference
                } else {
                    &mut work
                };
                let basis = session.upload(&x)?;
                let other = session.upload(&y)?;
                let mut w = session.upload(&x)?;
                let coefficient = session.upload(&[0.123456789])?;
                let mut result = session.upload(&[0.])?;
                let before = session.stats();
                suite.dot(&basis, &other, &mut result)?;
                let mut values = result.read()?;
                suite.project(&mut w, &basis, Some(&other), &coefficient, &mut result)?;
                values.push(result.read()?[0]);
                suite.project(&mut w, &basis, None, &coefficient, &mut result)?;
                values.push(result.read()?[0]);
                values.extend(w.read()?);
                if session.target() == Target::Cpu {
                    expected = values;
                } else {
                    let after = session.stats();
                    assert_eq!(after.dispatches - before.dispatches, 6);
                    assert_eq!(after.d2h_count - before.d2h_count, 4);
                    for (i, (a, b)) in values.iter().zip(&expected).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "length {n} result {i} shuffle {}",
                            suite.shuffle
                        );
                    }
                    if !hardware {
                        break;
                    }
                    suite.shuffle = false;
                }
            }
        }
        Ok(())
    }
}
