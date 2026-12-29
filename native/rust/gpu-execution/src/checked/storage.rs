// SPDX-License-Identifier: AGPL-3.0-only
//! Bind resident buffers without giving the evaluator a writable alias
//! of any caller storage. Numeric conversions happen on the same device.
use super::*;
use execution_ir::{Access, Layout, HEADER};

#[doc(hidden)]
pub trait Array: sealed::Supported {
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    fn scratch_writer(&self) -> bool;
    #[cfg(feature = "vulkan")]
    fn elements(&self) -> usize;
    fn describe(&self, device: &Device, rank: u32, width: u32, n: usize) -> Result<[u32; HEADER]>;
    /// Only ordinary FP64 inputs on the same host device can be borrowed.
    fn host_input(&self) -> Option<&[f64]> {
        None
    }
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    fn device_indices(&self) -> Option<&Buffer<i32>> {
        None
    }
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    fn device_flag(&mut self) -> Option<&mut Buffer<i32>> {
        None
    }
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    fn device_word(&mut self) -> Option<cubecl::prelude::BufferArg> {
        None
    }
    #[cfg(feature = "vulkan")]
    fn signed_counter(&self) -> Option<&Buffer<i64>> {
        None
    }
    /// Only same-device immutable FP64 inputs can skip numerical packing.
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    fn device_input(&self) -> Option<&Buffer<f64>> {
        None
    }
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    fn device_output(&mut self) -> Option<&mut Buffer<f64>> {
        None
    }
    fn snapshot(&self, target: &mut Buffer<f64>, start: usize) -> Result<()>;
    fn commit(&mut self, source: &Buffer<f64>, start: usize) -> Result<()>;
    fn publish(&mut self, staged: &mut Buffer<f64>, start: usize) -> Result<()> {
        self.commit(staged, start)
    }
}
mod sealed {
    pub trait Supported {}
}
fn describe<T: crate::Element>(
    buffer: &Buffer<T>,
    device: &Device,
    rank: u32,
    width: u32,
    n: usize,
    kind: u32,
) -> Result<[u32; HEADER]> {
    if !(1..=3).contains(&rank) || !(1..=execution_ir::MAX_RECORD_WIDTH as u32).contains(&width) {
        return Err("invalid rank or record width".into());
    }
    buffer.check(device, 0, false, "checked program input")?;
    let width = width as usize;
    let rank = rank as usize;
    let fallback = [n];
    let dims = buffer.dimensions(rank, &fallback)?;
    if buffer.len() > i32::MAX as usize || !buffer.len().is_multiple_of(width) {
        return Err("invalid checked storage length".into());
    }
    let mut entry = [0, buffer.len() as u32, 0, 0, 0, 0, 0, kind];
    if rank == 1 {
        entry[4] = (buffer.len() / width) as u32;
    } else {
        buffer.check_records(width, &[0; 3][..rank])?;
        for (index, &size) in dims.iter().enumerate() {
            if size > i32::MAX as usize {
                return Err("axis exceeds int32".into());
            }
            entry[4 + index] = size as u32;
        }
    }
    Ok(entry)
}
macro_rules! array {
    ($ty:ty,$kind:literal $(,$direct:item)*) => {
        impl sealed::Supported for Buffer<$ty> {}
        impl Array for Buffer<$ty> {
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            fn scratch_writer(&self) -> bool { self.recycle }
            $($direct)*
            #[cfg(feature = "vulkan")]
            fn elements(&self) -> usize {
                self.len()
            }
            fn describe(
                &self,
                device: &Device,
                rank: u32,
                width: u32,
                n: usize,
            ) -> Result<[u32; HEADER]> {
                describe(self, device, rank, width, n, $kind)
            }
            fn snapshot(&self, target: &mut Buffer<f64>, start: usize) -> Result<()> {
                if self.is_empty() {
                    return Ok(());
                }
                #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
                if let Some(gpu) = self.device().accelerator() {
                    gpu::pack::launch::<$ty>(
                        &gpu.client,
                        crate::accelerator::count(self.len()),
                        cubecl::prelude::CubeDim::new_1d(crate::LANES),
                        self.arg(),
                        target.arg(),
                        start as u32,
                        self.len() as u32,
                    );
                    self.device().submitted();
                    return Ok(());
                }
                let dst = target.host_mut();
                for (i, &value) in self.host().iter().enumerate() {
                    dst[start + i] = value as f64;
                }
                Ok(())
            }
            fn commit(&mut self, source: &Buffer<f64>, start: usize) -> Result<()> {
                if self.is_empty() {
                    return Ok(());
                }
                self.invalidate();
                #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
                if let Some(gpu) = self.device().accelerator() {
                    gpu::unpack::launch::<$ty>(
                        &gpu.client,
                        crate::accelerator::count(self.len()),
                        cubecl::prelude::CubeDim::new_1d(crate::LANES),
                        source.arg(),
                        self.arg(),
                        start as u32,
                        self.len() as u32,
                    );
                    self.device().submitted();
                    return Ok(());
                }
                let src = source.host();
                for (i, value) in self.host_mut().iter_mut().enumerate() {
                    *value = src[start + i] as $ty;
                }
                Ok(())
            }
        }
    };
}
array!(
    f64,
    0,
    fn host_input(&self) -> Option<&[f64]> {
        match &self.storage {
            crate::Storage::Cpu(values) => Some(values),
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            _ => None,
        }
    },
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    fn device_input(&self) -> Option<&Buffer<f64>> {
        Some(self)
    },
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    fn device_output(&mut self) -> Option<&mut Buffer<f64>> {
        Some(self)
    },
    fn publish(&mut self, staged: &mut Buffer<f64>, start: usize) -> Result<()> {
        // Only the sole full-bank FP64 writer can take the staged allocation.
        // Keep each buffer's own shape, session and recycling policy.
        if start == 0 && self.len() == staged.len() {
            #[cfg(feature = "vulkan")]
            if let crate::Storage::Gpu(raw) = &self.storage {
                if raw.in_use() {
                    return self.commit(staged, start);
                }
            }
            staged.check(self.device(), self.len(), true, "checked staging")?;
            self.invalidate();
            staged.invalidate();
            std::mem::swap(&mut self.storage, &mut staged.storage);
            Ok(())
        } else {
            self.commit(staged, start)
        }
    }
);
array!(f32, 1);
array!(
    i32,
    2,
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    fn device_indices(&self) -> Option<&Buffer<i32>> {
        Some(self)
    },
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    fn device_flag(&mut self) -> Option<&mut Buffer<i32>> {
        Some(self)
    }
);
array!(u8, 3);
array!(u16, 4);
array!(i16, 5);
array!(u32, 6);

// Registers and staging use one 64-bit slot per scalar. Transfer wide
// integers byte-for-byte so every bit pattern survives a checked launch.
pub(super) const SIGNED: u32 = 7;
pub(super) const UNSIGNED: u32 = 8;
macro_rules! word_array {
    ($ty:ty, $kind:expr $(, $extra:item)*) => {
        impl sealed::Supported for Buffer<$ty> {}
        impl Array for Buffer<$ty> {
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            fn scratch_writer(&self) -> bool { self.recycle }
            $($extra)*
            #[cfg(feature = "vulkan")]
            fn elements(&self) -> usize {
                self.len()
            }
            fn describe(
                &self,
                device: &Device,
                rank: u32,
                width: u32,
                n: usize,
            ) -> Result<[u32; HEADER]> {
                describe(self, device, rank, width, n, $kind)
            }
            // The checked shader uses one FP64 slot per 64-bit word,
            // loading and storing only bitwise representations.
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            fn device_word(&mut self) -> Option<cubecl::prelude::BufferArg> {
                self.invalidate();
                Some(self.arg())
            }
            fn snapshot(&self, target: &mut Buffer<f64>, start: usize) -> Result<()> {
                target.copy_same_layout(self, start, 0, self.len(), |dst, src| {
                    for (target, &x) in dst.iter_mut().zip(src) {
                        *target = f64::from_bits(x as u64);
                    }
                })
            }
            fn commit(&mut self, source: &Buffer<f64>, start: usize) -> Result<()> {
                self.copy_same_layout(source, 0, start, self.len(), |dst, src| {
                    for (target, &x) in dst.iter_mut().zip(src) {
                        *target = x.to_bits() as $ty;
                    }
                })
            }
        }
    };
}
word_array!(
    i64,
    SIGNED,
    #[cfg(feature = "vulkan")]
    fn signed_counter(&self) -> Option<&Buffer<i64>> {
        Some(self)
    }
);
word_array!(u64, UNSIGNED);

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
mod gpu {
    use cubecl::prelude::*;
    #[cube(launch)]
    pub(super) fn pack<T: Numeric>(source: &[T], target: &mut [f64], base: u32, n: u32) {
        let i = ABSOLUTE_POS;
        if i < n as usize {
            target[base as usize + i] = f64::cast_from(source[i]);
        }
    }
    #[cube(launch)]
    pub(super) fn unpack<T: Numeric>(source: &[f64], target: &mut [T], base: u32, n: u32) {
        let i = ABSOLUTE_POS;
        if i < n as usize {
            target[i] = T::cast_from(source[base as usize + i]);
        }
    }
}
pub enum Binding<'a> {
    Scalar(f64),
    Resource(u64),
    Input(&'a dyn Array, u32, u32),
    /// An input with no separate storage. Its sole owner must be specified
    /// in execute_with_aliases. The owner determines dtype and dimensions.
    Alias(u32, u32),
    /// Additional writable name for the same staged owner. Every access
    /// uses the owner's tag and byte-for-byte layout, including rollback.
    SharedUpdate(u32, u32),
    Update(&'a mut dyn Array, u32, u32),
    Atomic(&'a mut Buffer<i32>, u32),
    AtomicBits(&'a mut Buffer<u32>, u32),
}
impl Binding<'_> {
    pub(super) fn layout(&self) -> Layout {
        match self {
            Self::Scalar(_) | Self::Resource(_) => Layout {
                rank: 0,
                width: 1,
                access: Access::Input,
            },
            Self::Input(_, rank, width) | Self::Alias(rank, width) => Layout {
                rank: *rank,
                width: *width,
                access: Access::Input,
            },
            Self::Update(_, rank, width) | Self::SharedUpdate(rank, width) => Layout {
                rank: *rank,
                width: *width,
                access: Access::Update,
            },
            Self::AtomicBits(_, rank) => Layout {
                rank: *rank,
                width: 1,
                access: Access::AtomicBits,
            },
            Self::Atomic(_, rank) => Layout {
                rank: *rank,
                width: 1,
                access: Access::AtomicI32,
            },
        }
    }
}
