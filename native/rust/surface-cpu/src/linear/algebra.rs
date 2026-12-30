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

/// Pending writes for one strip of a reverse stencil. Within each pass
/// output addresses are unique and inputs cannot be another site's output.
#[derive(Default)]
pub struct Changes {
    clear: Vec<usize>,
    add: Vec<(usize, f64)>,
}

impl Changes {
    pub fn apply(&mut self, v: &mut [f64]) {
        for &i in &self.clear {
            v[i] = 0.;
        }
        for &(i, x) in &self.add {
            v[i] += x;
        }
        self.clear.clear();
        self.add.clear();
    }

    pub fn bytes(&self) -> usize {
        self.clear.capacity() * std::mem::size_of::<usize>()
            + self.add.capacity() * std::mem::size_of::<(usize, f64)>()
    }
}

enum Storage<'a> {
    Direct(&'a mut [f64]),
    Ordered(&'a [f64], &'a mut Changes),
}

pub struct Local<'a, const N: usize> {
    store: Storage<'a>,
    slot: [usize; N],
    len: usize,
}

impl<'a, const N: usize> Local<'a, N> {
    pub fn new(v: &'a mut [f64]) -> Self {
        Self {
            store: Storage::Direct(v),
            slot: [0; N],
            len: 0,
        }
    }

    pub fn ordered(v: &'a [f64], changes: &'a mut Changes) -> Self {
        Self {
            store: Storage::Ordered(v, changes),
            slot: [0; N],
            len: 0,
        }
    }

    pub fn input(&mut self, index: usize, value: f64) -> Jet<N> {
        let mut out = Jet::constant(value);
        if N == 1 {
            match &self.store {
                Storage::Direct(v) => out.d[0] = v[index],
                Storage::Ordered(..) => unreachable!(),
            }
        } else {
            self.slot[self.len] = index;
            out.d[self.len] = 1.;
            self.len += 1;
        }
        out
    }

    // Apply a short analytic chain rule to the first three local
    // inputs before consuming any of the output seeds.
    pub fn state_seed<const M: usize>(&self, addresses: [usize; M], y: &[Jet<N>; M]) -> [f64; 3] {
        let values: &[f64] = match &self.store {
            Storage::Direct(v) => v,
            Storage::Ordered(v, _) => v,
        };
        let mut seed = [0.; M];
        for i in 0..M {
            seed[i] = values[addresses[i]];
        }
        [
            product(&seed, y, 0),
            product(&seed, y, 1),
            product(&seed, y, 2),
        ]
    }

    pub fn consume<const M: usize>(&mut self, first: usize) -> [f64; M] {
        let mut result = [0.; M];
        match &mut self.store {
            Storage::Direct(v) => {
                result.copy_from_slice(&v[first..first + M]);
                v[first..first + M].fill(0.);
            }
            Storage::Ordered(v, changes) => {
                result.copy_from_slice(&v[first..first + M]);
                for (i, &value) in result.iter().enumerate() {
                    if value != 0. {
                        changes.clear.push(first + i);
                    }
                }
            }
        }
        result
    }

    pub fn accumulate(&mut self, index: usize, x: f64) {
        if x != 0. {
            match &mut self.store {
                Storage::Direct(v) => v[index] += x,
                Storage::Ordered(_, changes) => changes.add.push((index, x)),
            }
        }
    }

    pub fn output<const M: usize>(self, addresses: [usize; M], y: [Jet<N>; M]) {
        let mut seed = [0.; M];
        match self.store {
            Storage::Direct(values) => {
                if N == 1 {
                    for i in 0..M {
                        values[addresses[i]] = y[i].d[0];
                    }
                    return;
                }
                for i in 0..M {
                    seed[i] = std::mem::take(&mut values[addresses[i]]);
                }
                for j in 0..self.len {
                    values[self.slot[j]] += product(&seed, &y, j);
                }
            }
            Storage::Ordered(values, changes) => {
                for i in 0..M {
                    seed[i] = values[addresses[i]];
                    if seed[i] != 0. {
                        changes.clear.push(addresses[i]);
                    }
                }
                for j in 0..self.len {
                    let x = product(&seed, &y, j);
                    if x != 0. {
                        changes.add.push((self.slot[j], x));
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn product<const N: usize, const M: usize>(seed: &[f64; M], y: &[Jet<N>; M], j: usize) -> f64 {
    let mut value = 0.;
    for i in 0..M {
        value += seed[i] * y[i].d[j];
    }
    value
}
