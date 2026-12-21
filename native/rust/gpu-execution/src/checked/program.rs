// SPDX-License-Identifier: AGPL-3.0-only
//! A verification result belongs to immutable instruction and literal
//! slices. No array, device, launch dimension or scalar value is cached.
use super::{Binding, Device, Result};
use execution_ir::{Layout, WORDS};
use std::sync::OnceLock;

/// A reusable checked program. Its first verified binding layout is
/// fixed for its lifetime. Later launches can change lengths, argument
/// values, ownership aliases and devices, subject to the usual checks.
pub struct Program<'a> {
    pub(super) registers: u32,
    pub(super) window_registers: u32,
    pub(super) code: &'a [u32],
    pub(super) constants: &'a [f64],
    pub(super) cpu: Option<super::cpu::Kernel>,
    verified: OnceLock<Verification>,
}
pub(super) struct Verification {
    pub(super) layouts: Vec<Layout>,
    pub(super) folds: Vec<bool>,
    pub(super) packets: bool,
    pub(super) extended: bool,
}
impl<'a> Program<'a> {
    pub const fn new(registers: u32, code: &'a [u32], constants: &'a [f64]) -> Self {
        Self {
            registers,
            window_registers: registers,
            code,
            constants,
            cpu: None,
            verified: OnceLock::new(),
        }
    }
    // Compact programs may use fewer physical slots. Retain the old
    // window so a packet reduction still sees the same groups of workers.
    #[doc(hidden)]
    pub const fn with_window_registers(mut self, previous: u32) -> Self {
        self.window_registers = previous;
        self
    }
    /// Attach the Rust lowering emitted alongside these exact instructions.
    #[doc(hidden)]
    pub const fn with_cpu(mut self, kernel: super::cpu::Kernel) -> Self {
        self.cpu = Some(kernel);
        self
    }
    pub fn execute(&self, device: &Device, n: usize, bindings: &mut [Binding<'_>]) -> Result<()> {
        self.execute_with_aliases(device, n, bindings, &[])
    }
    #[doc(hidden)]
    pub fn execute_with_aliases(
        &self,
        device: &Device,
        n: usize,
        bindings: &mut [Binding<'_>],
        aliases: &[(usize, usize)],
    ) -> Result<()> {
        super::dispatch(self, device, n, bindings, aliases)
    }
    pub(super) fn verify(&self, bindings: &[Binding<'_>]) -> Result<&Verification> {
        if self.verified.get().is_none() {
            let layouts: Vec<_> = bindings.iter().map(Binding::layout).collect();
            execution_ir::verify(self.code, self.registers, self.constants.len(), &layouts)?;
            let mut folds = vec![false; layouts.len()];
            let mut packets = false;
            let mut extended = false;
            for inst in self.code.as_chunks::<WORDS>().0 {
                use execution_ir::op;
                extended |= matches!(inst[0], op::LOG | op::LOG2 | op::POW | op::ACOS | op::EXP);
                if execution_ir::floating_atomic(inst[0]) {
                    folds[inst[2] as usize] = true;
                    packets = true;
                }
            }
            // The winning thread determines the signature. Recheck this
            // caller's arguments after publication even on the cold path.
            let _ = self.verified.set(Verification {
                layouts,
                folds,
                packets,
                extended,
            });
        }
        let plan = self
            .verified
            .get()
            .ok_or("missing checked program layout")?;
        if plan.layouts.len() != bindings.len() {
            return Err("checked program binding count changed".into());
        }
        for (slot, (layout, arg)) in plan.layouts.iter().zip(bindings).enumerate() {
            if *layout != arg.layout() {
                return Err(format!(
                    "checked program binding {slot} changed rank, width or access"
                ));
            }
        }
        Ok(plan)
    }
}
