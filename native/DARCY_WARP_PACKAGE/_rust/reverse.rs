// SPDX-License-Identifier: AGPL-3.0-or-later
// Transpose the FP64 tangent maps used by flow and transport. Each lane
// replays its own stencil, seeds the output writes and propagates the
// cotangents back to the input reads. No model-sized tape is retained.
use std::cell::RefCell;
use std::ops::{Add, Div, Mul, Neg, Sub};

#[derive(Clone, Copy, Default)]
struct Real {
    x: f64,
    id: usize, // 0 for constants
}

struct Node {
    seed: f64,
    edges: [(usize, f64); 2],
    leaf: Option<*mut f64>,
}

thread_local! {
    static STENCIL: RefCell<Vec<Node>> = const { RefCell::new(Vec::new()) };
}

type Gradient = (*mut f64, f64);

fn accumulate((p, seed): Gradient) {
    // SAFETY: checked by Array::ptr, kept live for the current launch,
    // and only written on the coordinator in original stencil order.
    unsafe { p.write_unaligned(p.read_unaligned() + seed) }
}

fn transpose(mut log: Option<&mut Vec<Gradient>>, stencil: impl FnOnce()) {
    STENCIL.with_borrow_mut(Vec::clear);
    stencil();
    STENCIL.with_borrow_mut(|nodes| {
        while let Some(node) = nodes.pop() {
            if node.seed == 0.0 {
                continue;
            }
            if let Some(p) = node.leaf {
                if let Some(log) = log.as_mut() {
                    log.push((p, node.seed));
                } else {
                    accumulate((p, node.seed));
                }
            }
            for (i, weight) in node.edges {
                if i != 0 {
                    nodes[i - 1].seed += weight * node.seed;
                }
            }
        }
    });
}

impl Real {
    fn constant(x: f64) -> Self {
        Self { x, id: 0 }
    }

    fn push(x: f64, edges: [(usize, f64); 2], leaf: Option<*mut f64>) -> Self {
        if leaf.is_none() && edges[0].0 == 0 && edges[1].0 == 0 {
            return Self::constant(x);
        }
        let id = STENCIL.with_borrow_mut(|nodes| {
            nodes.push(Node {
                edges,
                leaf,
                seed: 0.0,
            });
            nodes.len()
        });
        Self { x, id }
    }

    fn abs(self) -> Self {
        if self.x < 0.0 {
            -self
        } else {
            self
        }
    }
    fn sign(self) -> Self {
        Self::constant(if self.x < 0.0 { -1.0 } else { 1.0 })
    }
    fn max(self, rhs: Self) -> Self {
        if self.x > rhs.x {
            self
        } else {
            rhs
        }
    }
    fn min(self, rhs: Self) -> Self {
        if self.x < rhs.x {
            self
        } else {
            rhs
        }
    }
}

impl PartialEq for Real {
    fn eq(&self, other: &Self) -> bool {
        self.x == other.x
    }
}
impl PartialOrd for Real {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.x.partial_cmp(&other.x)
    }
}
impl Add for Real {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::push(self.x + rhs.x, [(self.id, 1.0), (rhs.id, 1.0)], None)
    }
}
impl Sub for Real {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::push(self.x - rhs.x, [(self.id, 1.0), (rhs.id, -1.0)], None)
    }
}
impl Mul for Real {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::push(self.x * rhs.x, [(self.id, rhs.x), (rhs.id, self.x)], None)
    }
}
impl Div for Real {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        let x = self.x / rhs.x;
        Self::push(x, [(self.id, 1.0 / rhs.x), (rhs.id, -x / rhs.x)], None)
    }
}
impl Neg for Real {
    type Output = Self;
    fn neg(self) -> Self {
        Self::push(-self.x, [(self.id, -1.0), (0, 0.0)], None)
    }
}

#[derive(Clone, Copy)]
struct Active {
    primal: Array<f64>,
    adjoint: Array<f64>,
    zero: bool,
}
impl std::ops::Deref for Active {
    type Target = Array<f64>;
    fn deref(&self) -> &Self::Target {
        &self.primal
    }
}
impl Active {
    fn get<const N: usize>(self, index: [i32; N]) -> Real {
        // Linear map coefficients are independent of the direction.
        let x = if self.zero {
            0.0
        } else {
            self.primal.get(index)
        };
        if self.adjoint.data.is_null() {
            Real::constant(x)
        } else {
            Real::push(x, [(0, 0.0); 2], Some(self.adjoint.ptr(index)))
        }
    }

    fn set<const N: usize>(self, index: [i32; N], value: Real) {
        if value.id != 0 && !self.adjoint.data.is_null() {
            let seed = self.adjoint.get(index);
            STENCIL.with_borrow_mut(|nodes| nodes[value.id - 1].seed += seed);
        }
    }
}
