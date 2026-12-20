// SPDX-License-Identifier: AGPL-3.0-only
//! Reductions over an axis of contiguous row-major records. The first
//! pass fuses multiplication with accumulation. Further passes combine
//! partials for the same output row and never access the source again.
use crate::{kernel, Buffer, Result};

#[derive(Clone, Copy)]
struct Layout {
    groups: usize,
    columns: usize,
    rows: usize,
    lanes: usize,
    count: usize,
}

fn extent(dims: &[usize]) -> Result<usize> {
    let mut n = 1usize;
    for &d in dims {
        if d > i32::MAX as usize {
            return Err("reduction dimension exceeds int32".into());
        }
        n = n.checked_mul(d).ok_or("reduction extent overflow")?;
    }
    if n > i32::MAX as usize {
        return Err("reduction extent exceeds int32".into());
    }
    Ok(n)
}

impl Layout {
    fn new(
        shape: &[usize],
        width: usize,
        axis: Option<usize>,
        count: Option<usize>,
        inner: bool,
    ) -> Result<Self> {
        if shape.is_empty()
            || shape.len() > 3
            || !(1..=execution_ir::MAX_RECORD_WIDTH).contains(&width)
        {
            return Err("invalid reduction shape or vector width".into());
        }
        let size = extent(shape)?;
        let (outer, rows, columns) = match axis {
            Some(ax) if ax < shape.len() => {
                (extent(&shape[..ax])?, shape[ax], extent(&shape[ax + 1..])?)
            }
            Some(_) => return Err("reduction axis exceeds rank".into()),
            None => (1, size, 1),
        };
        let count = count.unwrap_or(rows);
        if count > rows {
            return Err("reduction count exceeds input axis".into());
        }
        extent(&[size, width])?;
        let (columns, lanes) = if inner {
            (columns, width)
        } else {
            (extent(&[columns, width])?, 1)
        };
        let groups = extent(&[outer, columns])?;
        let count = extent(&[count, lanes])?;
        Ok(Self {
            groups,
            columns,
            rows,
            lanes,
            count,
        })
    }

    fn next(&self) -> Self {
        let rows = self.count.div_ceil(32);
        Self {
            groups: self.groups,
            columns: self.groups,
            rows,
            lanes: 1,
            count: rows,
        }
    }
}

macro_rules! impl_axis {
    ($ty:ident, $pass:ident) => {
        #[kernel]
        fn $pass(
            i: usize,
            a: &[$ty],
            b: &[$ty],
            result: &mut [$ty],
            groups: u32,
            columns: u32,
            rows: u32,
            lanes: u32,
            count: u32,
            dot: u32,
        ) {
            let group = i % (groups as usize);
            let part = i / (groups as usize);
            let stride = result.len() / (groups as usize);
            let outer = group / (columns as usize);
            let column = group % (columns as usize);
            let start = (outer * (rows as usize) + part / (lanes as usize)) * (columns as usize);
            let at = (start + column) * (lanes as usize) + part % (lanes as usize);
            let mut acc = a[at];
            if dot != 0u32 {
                acc *= b[at];
            }
            for k in 1..32 {
                let j = part + (k as usize) * stride;
                if j < count as usize {
                    let row = outer * (rows as usize) + j / (lanes as usize);
                    let index = (row * (columns as usize) + column) * (lanes as usize)
                        + j % (lanes as usize);
                    if dot != 0u32 {
                        acc += a[index] * b[index];
                    } else {
                        acc += a[index];
                    }
                }
            }
            result[i] = acc;
        }
        impl Buffer<$ty> {
            /// Sum a prefix on the selected axis, keeping the independent
            /// vector components. None selects the flattened record array.
            pub fn sum_axis(
                &self,
                shape: &[usize],
                width: usize,
                axis: Option<usize>,
                count: Option<usize>,
                out: &mut Self,
            ) -> Result<()> {
                self.reduce_axis(None, shape, width, axis, count, out)
            }

            /// The dot product contracts vector components as well as the
            /// requested array axis. One scalar is produced for each group.
            pub fn inner_axis(
                &self,
                b: &Self,
                shape: &[usize],
                width: usize,
                axis: Option<usize>,
                count: Option<usize>,
                out: &mut Self,
            ) -> Result<()> {
                self.reduce_axis(Some(b), shape, width, axis, count, out)
            }

            fn reduce_axis(
                &self,
                b: Option<&Self>,
                shape: &[usize],
                width: usize,
                axis: Option<usize>,
                count: Option<usize>,
                out: &mut Self,
            ) -> Result<()> {
                let layout = Layout::new(shape, width, axis, count, b.is_some())?;
                let len = extent(shape)? * width;
                let device = self.device();
                self.check(device, len, true, "reduction input")?;
                if let Some(other) = b {
                    other.check(device, len, true, "inner product input")?;
                }
                out.check(device, layout.groups, true, "reduction output")?;
                if layout.groups == 0 {
                    return Ok(());
                }
                if layout.count == 0 {
                    return out.fill(0.);
                }
                self.fold_axis(layout, b, out)
            }

            fn fold_axis(&self, l: Layout, b: Option<&Self>, out: &mut Self) -> Result<()> {
                let d = self.device();
                let n = l.groups * l.count.div_ceil(32);
                if n == l.groups {
                    return self.axis_pass(l, b, out);
                }
                let mut scratch = d.scratch_empty(n)?;
                self.axis_pass(l, b, &mut scratch)?;
                scratch.fold_axis(l.next(), None, out)
            }

            fn axis_pass(&self, l: Layout, b: Option<&Self>, dst: &mut Self) -> Result<()> {
                $pass(
                    self.device(),
                    dst.len(),
                    self,
                    b.unwrap_or(self),
                    dst,
                    l.groups as u32,
                    l.columns as u32,
                    l.rows as u32,
                    l.lanes as u32,
                    l.count as u32,
                    b.is_some() as u32,
                )
            }
        }
    };
}
impl_axis!(f32, axis_f32);
impl_axis!(f64, axis_f64);
