// SPDX-License-Identifier: AGPL-3.0-only
//! Local analytic stencils. A single directional component gives the JVP.
//! For the transpose the same kernel builds only its own small Jacobian,
//! contracts it with the output seed, and immediately discards it.
use std::ops::{Add, Div, Mul, Neg, Sub};

#[derive(Clone, Copy)]
pub struct Jet<const N: usize> {
    pub x: f64,
    pub d: [f64; N],
}

impl<const N: usize> Jet<N> {
    pub fn constant(x: f64) -> Self {
        Self { x, d: [0.; N] }
    }

    pub fn unary(mut self, value: f64, slope: f64) -> Self {
        self.x = value;
        for v in &mut self.d {
            *v *= slope;
        }
        self
    }

    fn binary(mut self, other: Self, x: f64, a: f64, b: f64) -> Self {
        self.x = x;
        for k in 0..N {
            self.d[k] = a * self.d[k] + b * other.d[k];
        }
        self
    }

    pub fn positive(self) -> Self {
        if self.x > 0. {
            self
        } else {
            Self::constant(0.)
        }
    }

    pub fn min(self, r: Self) -> Self {
        if self.x < r.x {
            self
        } else {
            r
        }
    }
    pub fn max(self, r: Self) -> Self {
        if self.x > r.x {
            self
        } else {
            r
        }
    }

    pub fn sqrt(self) -> Self {
        let y = self.x.sqrt();
        self.unary(y, if y > 0. { 0.5 / y } else { 0. })
    }

    pub fn exp(self) -> Self {
        let y = self.x.exp();
        self.unary(y, y)
    }
}

impl<const N: usize> Add for Jet<N> {
    type Output = Self;
    fn add(self, r: Self) -> Self {
        self.binary(r, self.x + r.x, 1., 1.)
    }
}
impl<const N: usize> Sub for Jet<N> {
    type Output = Self;
    fn sub(self, r: Self) -> Self {
        self.binary(r, self.x - r.x, 1., -1.)
    }
}
impl<const N: usize> Mul for Jet<N> {
    type Output = Self;
    fn mul(self, r: Self) -> Self {
        self.binary(r, self.x * r.x, r.x, self.x)
    }
}
impl<const N: usize> Div for Jet<N> {
    type Output = Self;
    fn div(self, r: Self) -> Self {
        let q = self.x / r.x;
        self.binary(r, q, 1. / r.x, -q / r.x)
    }
}
impl<const N: usize> Neg for Jet<N> {
    type Output = Self;
    fn neg(self) -> Self {
        self.unary(-self.x, -1.)
    }
}
impl<const N: usize> Mul<f64> for Jet<N> {
    type Output = Self;
    fn mul(self, r: f64) -> Self {
        self.unary(self.x * r, r)
    }
}
impl<const N: usize> Mul<Jet<N>> for f64 {
    type Output = Jet<N>;
    fn mul(self, r: Jet<N>) -> Jet<N> {
        r * self
    }
}
impl<const N: usize> Div<f64> for Jet<N> {
    type Output = Self;
    fn div(self, r: f64) -> Self {
        self.unary(self.x / r, 1. / r)
    }
}

pub struct Local<'a, const N: usize> {
    v: &'a mut [f64],
    slot: [usize; N],
    len: usize,
}

impl<'a, const N: usize> Local<'a, N> {
    pub fn new(v: &'a mut [f64]) -> Self {
        Self {
            v,
            slot: [0; N],
            len: 0,
        }
    }

    pub fn input(&mut self, index: usize, value: f64) -> Jet<N> {
        let mut out = Jet::constant(value);
        if N == 1 {
            out.d[0] = self.v[index];
        } else {
            self.slot[self.len] = index;
            out.d[self.len] = 1.;
            self.len += 1;
        }
        out
    }

    pub fn output<const M: usize>(self, addresses: [usize; M], y: [Jet<N>; M]) {
        if N == 1 {
            for i in 0..M {
                self.v[addresses[i]] = y[i].d[0];
            }
        } else {
            // An in-place state output consumes its seed before assigning
            // its input cotangent. Shared inputs accumulate deterministically.
            let mut seed = [0.; M];
            for i in 0..M {
                seed[i] = std::mem::take(&mut self.v[addresses[i]]);
            }
            for j in 0..self.len {
                let mut v = 0.;
                for i in 0..M {
                    v += seed[i] * y[i].d[j];
                }
                self.v[self.slot[j]] += v;
            }
        }
    }
}
