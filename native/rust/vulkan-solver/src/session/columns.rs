// SPDX-License-Identifier: AGPL-3.0-only
//! Lossless row templates for large, repetitive FP64 period tables.
//! The existing bounded schedule decoder still checks every expanded value.
use gpu_execution_fvm::{Plan, Result};
use std::io::{self, Read};

const LIMIT: usize = 512 << 20;
const MAX_COLUMNS: usize = 40;

enum Block<'a> {
    Plain(&'a [u8]),
    Rows {
        template: &'a [u8],
        columns: Vec<usize>,
        values: &'a [u8],
        remaining: usize,
    },
}

struct Columns<'a> {
    blocks: std::collections::VecDeque<Block<'a>>,
    tail: [u8; MAX_COLUMNS * 8],
    pending: std::ops::Range<usize>,
    expanded: usize,
}

fn take<'a>(frame: &mut &'a [u8], count: usize) -> Result<&'a [u8]> {
    let (data, rest) = frame
        .split_at_checked(count)
        .ok_or("truncated period table")?;
    *frame = rest;
    Ok(data)
}

impl<'a> Columns<'a> {
    fn decode(mut frame: &'a [u8]) -> Result<Self> {
        let mut blocks = std::collections::VecDeque::new();
        let mut expanded = 0;
        while !frame.is_empty() {
            let count = u32::from_le_bytes(take(&mut frame, 4)?.try_into()?) as usize;
            let width = u32::from_le_bytes(take(&mut frame, 4)?.try_into()?) as usize;
            if count == 0 || blocks.len() >= 65536 || width > MAX_COLUMNS {
                return Err("invalid period block".into());
            }
            let stride = if width == 0 { 1 } else { width * 8 };
            if count > (LIMIT - expanded) / stride {
                return Err("oversized expanded period table".into());
            }
            expanded += count * stride;
            if width == 0 {
                blocks.push_back(Block::Plain(take(&mut frame, count)?));
                continue;
            }
            let mask = u64::from_le_bytes(take(&mut frame, 8)?.try_into()?);
            if mask >> width != 0 {
                return Err("invalid period column mask".into());
            }
            let template = take(&mut frame, stride)?;
            let mut columns = Vec::new();
            for i in 0..width {
                if mask & (1 << i) != 0 {
                    columns.push(i * 8);
                }
            }
            let values = take(&mut frame, count * columns.len() * 8)?;
            blocks.push_back(Block::Rows {
                template,
                columns,
                values,
                remaining: count,
            });
        }
        Ok(Self {
            blocks,
            tail: [0; MAX_COLUMNS * 8],
            pending: 0..0,
            expanded,
        })
    }
}

impl Read for Columns<'_> {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        if !self.pending.is_empty() {
            let size = dst.len().min(self.pending.len());
            let start = self.pending.start;
            dst[..size].copy_from_slice(&self.tail[start..start + size]);
            self.pending.start += size;
            return Ok(size);
        }
        let Some(block) = self.blocks.front_mut() else {
            return Ok(0);
        };
        let mut written = 0;
        let done = match block {
            Block::Plain(bytes) => {
                written = bytes.read(dst)?;
                bytes.is_empty()
            }
            Block::Rows {
                template,
                columns,
                values,
                remaining,
            } => {
                let width = template.len();
                // Most large scalar planes are constant. Fill whole
                // records in logarithmically many bulk copies, preserving
                // the exact bit pattern, even for negative zero.
                if columns.is_empty() && dst.len() >= width && *remaining > 0 {
                    let rows = (*remaining).min(dst.len() / width);
                    dst[..width].copy_from_slice(template);
                    written = width;
                    let total = width * rows;
                    while written < total {
                        let block = written.min(total - written);
                        dst.copy_within(..block, written);
                        written += block;
                    }
                    *remaining -= rows;
                }
                while *remaining > 0 && written < dst.len() {
                    let space = dst.len() - written;
                    let row = if space >= width {
                        &mut dst[written..written + width]
                    } else {
                        &mut self.tail[..width]
                    };
                    row.copy_from_slice(template);
                    for &i in columns.iter() {
                        let (word, rest) = values.split_at(8);
                        row[i..i + 8].copy_from_slice(word);
                        *values = rest;
                    }
                    if space < width {
                        dst[written..].copy_from_slice(&self.tail[..space]);
                        self.pending = space..width;
                    }
                    written += width.min(space);
                    *remaining -= 1;
                }
                *remaining == 0
            }
        };
        if done {
            self.blocks.pop_front();
        }
        Ok(written)
    }
}

pub(super) fn initial(
    input: &mut impl Read,
    length: u64,
    restart: usize,
    lines: bool,
    pci: &str,
) -> Result<Plan> {
    if length > LIMIT as u64 {
        return Err("oversized initial column frame".into());
    }
    let mut frame = vec![0; length as usize];
    input.read_exact(&mut frame)?;
    let columns = Columns::decode(&frame)?;
    let expanded = columns.expanded as u64;
    Plan::from_reader(columns, expanded, restart, lines, "auto", pci)
}

pub(super) fn rebind(
    plan: &mut Plan,
    input: &mut impl Read,
    length: u64,
    exported: bool,
) -> Result<()> {
    let mut source = input.take(length);
    if length > LIMIT as u64 {
        io::copy(&mut source, &mut io::sink())?;
        return Err("oversized period request".into());
    }
    let mut frame = vec![0; length as usize];
    source.read_exact(&mut frame)?;
    let columns = Columns::decode(&frame)?;
    let expanded = columns.expanded as u64;
    if exported {
        plan.rebind_exported(columns, expanded)
    } else {
        plan.rebind_periods(columns, expanded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_records_preserve_raw_bits() {
        let mut frame = Vec::new();
        frame.extend(2u32.to_le_bytes());
        frame.extend(2u32.to_le_bytes());
        frame.extend(2u64.to_le_bytes());
        for value in [-0., 0., 1., 2.] {
            frame.extend(f64::to_le_bytes(value));
        }
        frame.extend(2u32.to_le_bytes());
        frame.extend(0u32.to_le_bytes());
        frame.extend([11u8, 23]);
        for width in [1, 7, 16, 31, 37] {
            let mut input = Columns::decode(&frame).unwrap();
            let mut decoded = vec![0; input.expanded];
            for chunk in decoded.chunks_mut(width) {
                input.read_exact(chunk).unwrap();
            }
            let mut expected = Vec::new();
            for value in [-0., 1., -0., 2.] {
                expected.extend(f64::to_le_bytes(value));
            }
            expected.extend([11u8, 23]);
            assert_eq!(decoded, expected);
        }
        assert!(Columns::decode(&frame[..47]).is_err());
        frame[8] = 4;
        assert!(Columns::decode(&frame).is_err());
        frame[..4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(Columns::decode(&frame).is_err());
    }
}
