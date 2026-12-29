// SPDX-License-Identifier: AGPL-3.0-only
//! Compile independent transfers for several transactional writers into a
//! single kernel. Offsets and lengths come from the validated binding table.
//! No mutable caller allocation is bound to the numerical dispatch.
use super::{Binding, Buffer, Device, Result, FULL_OUTPUT, HEADER};
use crate::{accelerator::count, LANES};
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Column {
    Value(usize, usize),
    Index(usize, usize),
}

impl Column {
    fn slot(self) -> usize {
        match self {
            Self::Value(slot, _) | Self::Index(slot, _) => slot,
        }
    }
    fn position(self) -> usize {
        match self {
            Self::Value(_, position) | Self::Index(_, position) => position,
        }
    }
}

#[derive(Default)]
pub(super) struct Transfers {
    columns: Vec<Column>,
    workers: usize,
    pub(super) mask: u64,
}

impl Transfers {
    pub(super) fn plan(
        device: &Device,
        bindings: &[Binding<'_>],
        table: &[u32],
        snapshot: bool,
    ) -> Self {
        let Some(gpu) = device.accelerator() else {
            return Self::default();
        };
        let mut plan = Self::default();
        let (mut values, mut indices) = (0, 0);
        for (slot, arg) in bindings.iter().enumerate().take(64) {
            let Binding::Update(buffer, ..) = arg else {
                continue;
            };
            let header = &table[slot * HEADER..];
            if header[1] == 0 || snapshot && header[3] == FULL_OUTPUT {
                continue;
            }
            let column = if buffer.device_input().is_some() {
                values += 1;
                Column::Value(slot, values - 1)
            } else if buffer.device_indices().is_some() {
                indices += 1;
                Column::Index(slot, indices - 1)
            } else {
                continue;
            };
            plan.workers = plan.workers.max(header[1] as usize);
            plan.columns.push(column);
            plan.mask |= 1u64 << slot;
            if plan.columns.len() == gpu.storage_bindings.saturating_sub(4).min(16) {
                break;
            }
        }
        if plan.columns.len() < 2 || plan.columns.len() + 4 > gpu.storage_bindings {
            return Self::default();
        }
        plan
    }

    pub(super) fn includes(&self, slot: usize) -> bool {
        slot < 64 && (self.mask & (1u64 << slot)) != 0
    }

    pub(super) fn snapshot(
        self,
        device: &Device,
        bindings: &[Binding<'_>],
        table: &[u32],
        staged: &mut Buffer<f64>,
    ) -> Result<()> {
        if self.columns.is_empty() {
            return Ok(());
        }
        let gpu = device.accelerator().ok_or("expected accelerator")?;
        let mut values = SequenceArg::new();
        let mut indices = SequenceArg::new();
        for column in &self.columns {
            let Binding::Update(buffer, ..) = &bindings[column.slot()] else {
                return Err("expected a writable buffer".into());
            };
            match column {
                Column::Value(..) => {
                    values.push(buffer.device_input().ok_or("expected f64")?.arg())
                }
                Column::Index(..) => {
                    indices.push(buffer.device_indices().ok_or("expected i32")?.arg())
                }
            }
        }
        let metadata = device.resident(table)?;
        gather::launch(
            &gpu.client,
            count(self.workers),
            CubeDim::new_1d(LANES),
            metadata.arg(),
            values,
            indices,
            staged.arg(),
            self.columns,
        );
        device.submitted();
        Ok(())
    }

    pub(super) fn publish(
        self,
        device: &Device,
        bindings: &mut [Binding<'_>],
        table: &[u32],
        staged: &Buffer<f64>,
    ) -> Result<()> {
        if self.columns.is_empty() {
            return Ok(());
        }
        let gpu = device.accelerator().ok_or("expected accelerator")?;
        let metadata = device.resident(table)?;
        let mut values = SequenceArg::new();
        let mut indices = SequenceArg::new();
        for column in &self.columns {
            let Binding::Update(buffer, ..) = &mut bindings[column.slot()] else {
                return Err("expected a writable buffer".into());
            };
            match column {
                Column::Value(..) => {
                    let dst = buffer.device_output().ok_or("expected f64")?;
                    dst.invalidate();
                    values.push(dst.arg());
                }
                Column::Index(..) => {
                    let dst = buffer.device_flag().ok_or("expected i32")?;
                    dst.invalidate();
                    indices.push(dst.arg());
                }
            }
        }
        scatter::launch(
            &gpu.client,
            count(self.workers),
            CubeDim::new_1d(LANES),
            metadata.arg(),
            staged.arg(),
            values,
            indices,
            self.columns,
        );
        device.submitted();
        Ok(())
    }
}

#[cube(launch)]
fn gather(
    table: &[u32],
    values: &Sequence<Box<[f64]>>,
    indices: &Sequence<Box<[i32]>>,
    staged: &mut [f64],
    #[comptime] columns: Vec<Column>,
) {
    let lane = ABSOLUTE_POS;
    #[unroll]
    for i in 0..comptime!(columns.len()) {
        let base = comptime!(columns[i].slot() * HEADER);
        let pos = comptime!(columns[i].position());
        if lane < table[base + 1usize] as usize {
            let offset = table[base + 2usize] as usize;
            if comptime!(matches!(columns[i], Column::Value(..))) {
                staged[offset + lane] = values[pos][lane];
            } else {
                staged[offset + lane] = indices[pos][lane] as f64;
            }
        }
    }
}

#[cube(launch)]
fn scatter(
    table: &[u32],
    staged: &[f64],
    values: &mut Sequence<Box<[f64]>>,
    indices: &mut Sequence<Box<[i32]>>,
    #[comptime] columns: Vec<Column>,
) {
    let lane = ABSOLUTE_POS;
    #[unroll]
    for i in 0..comptime!(columns.len()) {
        let base = comptime!(columns[i].slot() * HEADER);
        let pos = comptime!(columns[i].position());
        if lane < table[base + 1usize] as usize {
            let value = staged[table[base + 2usize] as usize + lane];
            if comptime!(matches!(columns[i], Column::Value(..))) {
                let dst = values.index_mut(pos);
                dst[lane] = value;
            } else {
                let dst = indices.index_mut(pos);
                dst[lane] = value as i32;
            }
        }
    }
}
