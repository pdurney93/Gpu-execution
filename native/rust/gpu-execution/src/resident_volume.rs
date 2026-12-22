// SPDX-License-Identifier: AGPL-3.0-only
//! Decode the single-precision tree layout documented in warp-native/nanovdb/PNanoVDB.h.
//! Store relative indices alongside values. Only the device evaluates spatial queries.
use super::*;

struct Tree<'a> {
    bytes: &'a [u8],
    bank: Vec<f64>,
    remaining: usize,
}
impl Tree<'_> {
    fn word<const N: usize>(&self, offset: usize) -> Result<[u8; N]> {
        Ok(self
            .bytes
            .get(offset..offset + N)
            .ok_or("truncated NanoVDB")?
            .try_into()
            .unwrap())
    }
    fn float(&self, offset: usize) -> Result<f64> {
        Ok(f32::from_le_bytes(self.word(offset)?) as f64)
    }
    fn child(&self, base: usize, field: usize) -> Result<usize> {
        let relative = i64::from_le_bytes(self.word(field)?);
        let pos = base
            .checked_add_signed(relative.try_into().map_err(|_| "offset overflow")?)
            .ok_or("invalid NanoVDB offset")?;
        if pos >= self.bytes.len() || pos % 32 != 0 {
            return Err("bad node alignment or range".into());
        }
        Ok(pos)
    }
    fn node(&mut self, base: usize, level: usize) -> Result<usize> {
        let (size, mask, table, count) = [
            (2144, 0, 96, 512),
            (33856, 544, 1088, 4096),
            (270400, 4128, 8256, 32768),
        ][level];
        self.remaining = self
            .remaining
            .checked_sub(size)
            .ok_or("invalid tree size")?;
        let start = self.bank.len();
        if level == 0 {
            for i in 0..count {
                self.bank.push(self.float(base + table + 4 * i)?);
            }
        } else {
            self.bank.resize(start + 2 * count, 0.);
            for i in 0..count {
                let slot = base + table + 8 * i;
                if self.word::<1>(base + mask + i / 8)?[0] & (1 << (i % 8)) != 0 {
                    let child = self.node(self.child(base, slot)?, level - 1)?;
                    self.bank[start + 2 * i + 1] = child as f64;
                } else {
                    self.bank[start + 2 * i] = self.float(slot)?;
                }
            }
        }
        Ok(start)
    }
}

impl Resident {
    pub fn volume(device: &Device, bytes: &[u8]) -> Result<Self> {
        let mut t = Tree {
            bytes,
            bank: vec![0.; 7],
            remaining: bytes.len(),
        };
        if !(832..=1 << 28).contains(&bytes.len())
            || bytes.len() % 32 != 0
            || !matches!(
                u64::from_le_bytes(t.word(0)?),
                0x304244566f6e614e | 0x314244566f6e614e
            )
            || u64::from_le_bytes(t.word(32)?) != bytes.len() as u64
            || u32::from_le_bytes(t.word(636)?) != 1
        {
            return Err("expected a NanoVDB float grid".into());
        }
        let root = t.child(672, 696)?;
        let tiles = u32::from_le_bytes(t.word(root + 24)?) as usize;
        if root < 736 || root + 64 > bytes.len() || tiles > (bytes.len() - root - 64) / 32 {
            return Err("invalid NanoVDB root".into());
        }
        t.bank[0] = 3.;
        t.bank[1] = tiles as f64;
        t.bank[2] = t.float(root + 28)?;
        for i in 0..12 {
            t.bank.push(t.float(332 + 4 * i)?);
        }
        t.bank.resize(19 + 5 * tiles, 0.);
        for i in 0..tiles {
            let tile = root + 64 + 32 * i;
            let key = u64::from_le_bytes(t.word(tile)?);
            let slot = 19 + 5 * i;
            for axis in 0..3 {
                t.bank[slot + axis] = ((key >> (42 - 21 * axis)) & 0x1fffff) as f64;
            }
            if t.word::<8>(tile + 8)? == [0; 8] {
                t.bank[slot + 3] = t.float(tile + 20)?;
            } else {
                let child = t.node(t.child(root, tile + 8)?, 2)?;
                t.bank[slot + 4] = child as f64;
            }
        }
        Self::save(device.upload(&t.bank)?)
    }
}
