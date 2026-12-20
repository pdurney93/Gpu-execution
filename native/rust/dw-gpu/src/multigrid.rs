// SPDX-License-Identifier: AGPL-3.0-only
//! Persistent device hierarchy for one frozen operator at a time.
type Buffer = gpu_execution::accelerator::RawBuffer<f64>;
use crate::kernels::*;
use cubecl::prelude::{Client, CubeCount, CubeDim, CubeElement};
use dw_core::{
    kcycle::{backend::System, CycleKind},
    Result,
};
use std::mem::swap;

fn dim() -> CubeDim {
    CubeDim::new_1d(LANES)
}

const ONE: CubeCount = CubeCount::Static(1, 1, 1);
const MAX_BLOCKS: u32 = 1024;

struct Matrix {
    width: u32,
    east: Buffer,
    south: Buffer,
    d: Buffer,
}

impl Matrix {
    fn stencil(&self, client: &Client, x: &Buffer, b: &Buffer, out: &Buffer, op: u32, weight: f64) {
        stencil::launch(
            client,
            self.d.count(),
            dim(),
            self.east.arg(),
            self.south.arg(),
            self.d.arg(),
            x.arg(),
            b.arg(),
            out.arg(),
            self.width,
            weight,
            op,
        );
    }
}

struct Level {
    a: Matrix,
    x: Buffer,
    b: Buffer,
    tmp: Buffer,
    first: Option<Buffer>,
}

impl Level {
    fn smooth(&mut self, client: &Client, weights: &[f64]) {
        for &weight in weights {
            self.a
                .stencil(client, &self.x, &self.b, &self.tmp, SMOOTH, weight);
            swap(&mut self.x, &mut self.tmp);
        }
    }

    fn residual(&self, client: &Client) {
        self.a
            .stencil(client, &self.x, &self.b, &self.tmp, RESIDUAL, 0.);
    }
}

struct Fcg {
    x: Buffer,
    b: Buffer,
    p: Buffer,
    ap: Buffer,
    state: Buffer,
    restart: bool,
}

struct Plan {
    kind: CycleKind,
    before: Vec<f64>,
    after: Vec<f64>,
    iterations: u32,
    coarse_p: Buffer,
    coarse_ap: Buffer,
    blocks: Buffer,
    scratch: Buffer,
    k_state: Buffer,
}

impl Plan {
    fn reduce(
        &self,
        client: &Client,
        p: &Buffer,
        ap: &Buffer,
        r: &Buffer,
        state: &Buffer,
        op: u32,
    ) {
        let groups = (p.len() as u32).div_ceil(LANES).min(MAX_BLOCKS);
        products::launch(
            client,
            CubeCount::Static(groups, 1, 1),
            dim(),
            p.arg(),
            ap.arg(),
            r.arg(),
            self.blocks.arg(),
            self.scratch.arg(),
            op == PROJECT,
        );
        scale::launch(
            client,
            ONE,
            dim(),
            self.blocks.arg(),
            state.arg(),
            self.scratch.arg(),
            groups,
            op,
        );
    }

    fn visit(&self, client: &Client, levels: &mut [Level], zero: bool) {
        let (f, rest) = levels.split_first_mut().unwrap();
        if zero {
            first_sweep::launch(
                client,
                f.x.count(),
                dim(),
                f.a.d.arg(),
                f.b.arg(),
                f.x.arg(),
                self.before[0],
            );
            f.smooth(client, &self.before[1..]);
        } else {
            f.smooth(client, &self.before);
        }
        f.residual(client);
        if rest.is_empty() {
            coarse::launch(
                client,
                ONE,
                dim(),
                f.a.east.arg(),
                f.a.south.arg(),
                f.a.d.arg(),
                f.x.arg(),
                f.tmp.arg(),
                self.coarse_p.arg(),
                self.coarse_ap.arg(),
                self.scratch.arg(),
                f.a.width,
                self.iterations,
            );
            return;
        }
        let v = self.kind == CycleKind::V;
        let c = &rest[0];
        restrict::launch(
            client,
            c.b.count(),
            dim(),
            f.a.d.arg(),
            f.tmp.arg(),
            c.b.arg(),
            f.a.width,
            v,
        );
        self.visit(client, rest, true);
        let correction = if v {
            &rest[0].x
        } else {
            // Keep the first correction, solve again for its residual,
            // and minimise the energy along the second direction.
            let c = &mut rest[0];
            c.residual(client);
            swap(&mut c.x, c.first.as_mut().unwrap());
            swap(&mut c.b, &mut c.tmp);
            self.visit(client, rest, true);
            let c = &rest[0];
            c.a.stencil(client, &c.x, &c.b, &c.tmp, PRODUCT, 0.);
            self.reduce(client, &c.x, &c.tmp, &c.b, &self.k_state, COMBINE);
            let first = c.first.as_ref().unwrap();
            update::launch(
                client,
                first.count(),
                dim(),
                first.arg(),
                c.x.arg(),
                self.k_state.arg(),
                false,
            );
            first
        };
        prolong::launch(
            client,
            f.x.count(),
            dim(),
            f.a.d.arg(),
            correction.arg(),
            f.x.arg(),
            f.a.width,
        );
        f.smooth(client, &self.after);
    }
}

pub(crate) struct Hierarchy {
    plan: Plan,
    levels: Vec<Level>,
    fcg: Option<Fcg>,
}

impl Hierarchy {
    pub fn new(client: &Client, system: &System<'_>) -> Self {
        let buf = |n| Buffer::new(client, n);
        let n = system.initial.len();
        let bottom = system.levels.last().unwrap().diagonal.len();
        let levels = system
            .levels
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let n = s.diagonal.len();
                Level {
                    a: Matrix {
                        width: s.width as u32,
                        east: buf(n),
                        south: buf(n),
                        d: buf(n),
                    },
                    x: buf(n),
                    b: buf(n),
                    tmp: buf(n),
                    first: (i > 0 && system.kind == CycleKind::K).then(|| buf(n)),
                }
            })
            .collect();
        Self {
            levels,
            plan: Plan {
                kind: system.kind,
                before: Vec::new(),
                after: Vec::new(),
                iterations: 0,
                coarse_p: buf(bottom),
                coarse_ap: buf(bottom),
                blocks: buf(3 * MAX_BLOCKS as usize),
                scratch: buf((LANES * MAX_BLOCKS) as usize),
                k_state: buf(3),
            },
            fcg: system.fcg.then(|| Fcg {
                x: buf(n),
                b: buf(n),
                p: buf(n),
                ap: buf(n),
                state: buf(3),
                restart: true,
            }),
        }
    }

    pub fn matches(&self, system: &System<'_>) -> bool {
        self.plan.kind == system.kind
            && self.fcg.is_some() == system.fcg
            && self.levels.len() == system.levels.len()
            && self
                .levels
                .iter()
                .zip(&system.levels)
                .all(|(l, s)| l.a.width as usize == s.width && l.a.d.len() == s.diagonal.len())
    }

    pub fn load(&mut self, client: &Client, system: System<'_>) {
        self.plan.before = system.before.to_vec();
        self.plan.after = system.after.to_vec();
        self.plan.iterations = system.coarse_iterations as u32;
        for (l, s) in self.levels.iter().zip(system.levels) {
            l.a.east.write(client, s.east);
            l.a.south.write(client, s.south);
            // CPU apply uses identity for isolated free rows. Reserve zero
            // for non-free rows so no extra mask is needed on the device.
            let d: Vec<_> = s
                .diagonal
                .iter()
                .zip(s.free)
                .map(|(&v, &free)| {
                    if !free {
                        0.
                    } else if v > 0. {
                        v
                    } else {
                        1.
                    }
                })
                .collect();
            l.a.d.write(client, &d);
        }
        let (x, b) = if let Some(k) = &mut self.fcg {
            k.restart = true;
            k.state.write(client, &[0.; 3]);
            (&k.x, &k.b)
        } else {
            (&self.levels[0].x, &self.levels[0].b)
        };
        x.write(client, system.initial);
        b.write(client, system.rhs);
    }

    pub fn advance(&mut self, client: &Client, count: usize, output: &mut [f64]) -> Result<()> {
        if output.len() != self.levels[0].x.len() || count == 0 {
            return Err("invalid cycle count or output length".into());
        }
        for _ in 0..count {
            if let Some(k) = &mut self.fcg {
                // Fine level holds the homogeneous correction z and true
                // residual r. The outer problem keeps its own x and b.
                let f = &self.levels[0];
                f.a.stencil(client, &k.x, &k.b, &f.b, RESIDUAL, 0.);
                self.plan.visit(client, &mut self.levels, true);
                let f = &mut self.levels[0];
                if k.restart {
                    swap(&mut k.p, &mut f.x);
                    k.restart = false;
                } else {
                    self.plan
                        .reduce(client, &f.x, &k.ap, &f.b, &k.state, PROJECT);
                    update::launch(
                        client,
                        k.p.count(),
                        dim(),
                        k.p.arg(),
                        f.x.arg(),
                        k.state.arg(),
                        true,
                    );
                }
                f.a.stencil(client, &k.p, &f.b, &k.ap, PRODUCT, 0.);
                self.plan.reduce(client, &k.p, &k.ap, &f.b, &k.state, STEP);
                update::launch(
                    client,
                    k.x.count(),
                    dim(),
                    k.x.arg(),
                    k.p.arg(),
                    k.state.arg(),
                    false,
                );
            } else {
                self.plan.visit(client, &mut self.levels, false);
            }
        }
        // Synchronise once per convergence check, never per dot product.
        let handles = if let Some(k) = &self.fcg {
            vec![k.x.handle(), k.state.handle()]
        } else {
            vec![self.levels[0].x.handle()]
        };
        let result = client
            .read(handles)
            .map_err(|e| format!("GPU readback failed: {e:?}"))?;
        if let Some(bytes) = result.get(1) {
            let state = f64::from_bytes(bytes);
            if state[2] != 0. || !state[0].is_finite() || !state[1].is_finite() {
                return Err("invalid GPU Krylov curvature or step".into());
            }
        }
        let solution = f64::from_bytes(&result[0]);
        if !solution.iter().all(|x| x.is_finite()) {
            return Err("non-finite GPU solution".into());
        }
        output.copy_from_slice(solution);
        Ok(())
    }
}
