// SPDX-License-Identifier: AGPL-3.0-only
//! Sparse Krylov operations for layered and coupled problems.
type Buffer = gpu_execution::accelerator::RawBuffer<f64>;
type Indices = gpu_execution::accelerator::RawBuffer<i32>;
use crate::{kernels::*, Gpu};
use cubecl::prelude::{Client, CubeCount, CubeDim, CubeElement};
use dw_core::{
    sparse::{Controls, Report, SparseBackend, System, Workspace},
    Result,
};

fn dim() -> CubeDim {
    CubeDim::new_1d(LANES)
}

fn upload(client: &Client, values: &[f64]) -> Buffer {
    let b = Buffer::new(client, values.len());
    b.write(client, values);
    b
}

struct Sparse<'a> {
    client: &'a Client,
    offsets: Indices,
    columns: Indices,
    values: Buffer,
    inverse: Buffer,
    blocks: Buffer,
    scratch: Buffer,
}

impl SparseBackend for Gpu {
    fn solve_sparse(&mut self, a: System<'_>, controls: Controls) -> Result<Report> {
        let client = &self.device.client;
        let n = a.rhs.len();
        if n > self.device.max_len || a.values.len() > self.device.max_len {
            return Err("CSR matrix exceeds the adapter's per-buffer limit".into());
        }
        let groups = n.div_ceil(LANES as usize).min(256);
        let result = a.solve_with(controls, |inverse| {
            self.systems += 1;
            Ok(Sparse {
                client,
                offsets: Indices::upload(client, a.offsets),
                columns: Indices::upload(client, a.columns),
                values: upload(client, a.values),
                inverse: upload(client, &inverse),
                blocks: Buffer::new(client, groups),
                scratch: Buffer::new(client, groups * LANES as usize),
            })
        })?;
        if result.iterations > 0 {
            self.batches += 1;
        }
        Ok(result)
    }
}

impl Workspace for Sparse<'_> {
    type Vector = Buffer;

    fn upload(&self, values: &[f64]) -> Buffer {
        upload(self.client, values)
    }

    fn download(&self, vector: &Buffer, values: &mut [f64]) -> Result<()> {
        let bytes = self
            .client
            .read_one(vector.handle())
            .map_err(|e| format!("CSR readback failed: {e:?}"))?;
        values.copy_from_slice(f64::from_bytes(&bytes));
        Ok(())
    }

    fn product(&self, x: &Buffer) -> Buffer {
        let out = Buffer::new(self.client, x.len());
        csr_product::launch(
            self.client,
            x.count(),
            dim(),
            self.offsets.arg(),
            self.columns.arg(),
            self.values.arg(),
            self.inverse.arg(),
            x.arg(),
            out.arg(),
        );
        out
    }

    fn dot(&self, a: &Buffer, b: &Buffer) -> Result<f64> {
        dot_blocks::launch(
            self.client,
            CubeCount::Static(self.blocks.len() as u32, 1, 1),
            dim(),
            a.arg(),
            b.arg(),
            self.blocks.arg(),
            self.scratch.arg(),
        );
        let bytes = self
            .client
            .read_one(self.blocks.handle())
            .map_err(|e| format!("CSR reduction failed: {e:?}"))?;
        Ok(f64::from_bytes(&bytes).iter().sum())
    }

    fn scale(&self, x: &mut Buffer, alpha: f64) {
        normalize::launch(self.client, x.count(), dim(), x.arg(), alpha);
    }

    fn add(&self, x: &mut Buffer, v: &Buffer, alpha: f64, precondition: bool) {
        axpy::launch(
            self.client,
            x.count(),
            dim(),
            x.arg(),
            v.arg(),
            self.inverse.arg(),
            alpha,
            precondition,
        );
    }
}
