// SPDX-License-Identifier: AGPL-3.0-only
//! Sparse Jacobian for the layered solver. Keep the same physical operator,
//! including the transpose, source tangents, pass-through faces and routing.
use super::{Model, State};
use crate::{
    sparse::{Controls, SparseBackend, System},
    Result, Solution,
};
use std::sync::{Arc, Mutex};

pub(super) type Backend = Arc<Mutex<dyn SparseBackend + Send>>;

impl Model {
    /// Select a sparse device before the first solve. Replays and adjoints
    /// use the same backend, with independent model state for each workspace.
    pub fn set_sparse_backend(
        &mut self,
        backend: impl SparseBackend + Send + 'static,
    ) -> Result<()> {
        ensure!(
            self.accepted.is_none() && self.sparse.is_none(),
            "select a sparse backend once, before the first solve"
        );
        self.sparse = Some(Arc::new(Mutex::new(backend)));
        Ok(())
    }

    fn jacobian_entries(
        &self,
        a: &State,
        transpose: bool,
        mut emit: impl FnMut(usize, usize, f64),
    ) {
        let n = self.rows();
        let mut entry = |r: usize, c: usize, value: f64| {
            if value != 0. {
                if transpose {
                    emit(c, r, value)
                } else {
                    emit(r, c, value)
                }
            }
        };
        for (row, &id) in self.ids.iter().enumerate() {
            entry(row, row, a.diag[id]);
        }
        for face in &a.linear_faces {
            let [i, j] = face.rows.map(|x| x as usize);
            let [l, r] = face.slope;
            if i < n {
                entry(i, i, l);
                if j < n {
                    entry(i, j, r);
                }
            }
            if j < n {
                entry(j, j, -r);
                if i < n {
                    entry(j, i, -l);
                }
            }
        }
        // One auxiliary unknown per reach keeps a chain or branching network
        // sparse. Eliminating it yields Route::action exactly. Each reach
        // receives the weighted sum of upstream discharge perturbations.
        for (k, r) in a.route.reaches.iter().enumerate() {
            entry(n + k, n + k, 1.);
            let row = r.cell.map(|id| self.slots[id]);
            if let Some(i) = row {
                entry(i, i, r.dgain[0]);
                entry(n + k, i, -r.dout[0]);
            }
            for &(parent, w) in &r.parents {
                entry(n + k, n + parent, -w * r.dout[1]);
                if let Some(i) = row {
                    entry(i, n + parent, w * r.dgain[1]);
                }
            }
        }
    }

    pub(super) fn solve_sparse_layered(
        &self,
        backend: &Backend,
        a: &State,
        b: &[f64],
        transpose: bool,
        tol: f64,
    ) -> Result<Solution> {
        let n = self.rows();
        let size = n + a.route.reaches.len();
        ensure!(
            a.linear_faces.len() == self.faces.len() && n == b.len() && size <= i32::MAX as usize,
            "invalid layered linearization for CSR"
        );
        let initial = self.mg.scaled(b);
        ensure!(initial.is_finite(), "non-finite scaled RHS");
        if initial == 0. {
            return Ok(Solution {
                x: vec![0.; n],
                it: 0,
                relative: 0.,
            });
        }
        // Count exactly, then fill in physical face order without building a
        // list of (row, column, value) triplets or sorting duplicate entries.
        let mut count = vec![0usize; size];
        self.jacobian_entries(a, transpose, |i, _, _| count[i] += 1);
        let mut offsets = Vec::with_capacity(size + 1);
        let mut nnz = 0;
        for cursor in &mut count {
            offsets.push(nnz as i32);
            let start = nnz;
            nnz += *cursor;
            ensure!(nnz <= i32::MAX as usize, "layered CSR exceeds int32 range");
            *cursor = start;
        }
        offsets.push(nnz as i32);
        let mut columns = vec![0i32; nnz];
        let mut values = vec![0.; nnz];
        let scale = self.mg.row_scale();
        self.jacobian_entries(a, transpose, |i, j, value| {
            let p = count[i];
            columns[p] = j as i32;
            values[p] = value * scale.get(i).copied().unwrap_or(1.);
            count[i] += 1;
        });
        let mut rhs = vec![0.; size];
        for i in 0..n {
            rhs[i] = b[i] * scale[i];
        }
        let zero = vec![0.; size];
        let system = System {
            offsets: &offsets,
            columns: &columns,
            values: &values,
            rhs: &rhs,
            initial: &zero,
        };
        let controls = Controls {
            relative_tolerance: tol * 0.1,
            absolute_tolerance: 0.,
            restart: self.opts.restart,
            maximum_iterations: self.opts.max_linear,
        };
        let result = backend
            .lock()
            .map_err(|_| "sparse device unavailable")?
            .solve_sparse(system, controls)?;
        let mut x = result.x;
        ensure!(
            x.len() == size
                && x.iter().all(|v| v.is_finite())
                && result.iterations <= self.opts.max_linear,
            "invalid sparse device result"
        );
        x.truncate(n);
        // Independently apply the original physical Jacobian after eliminating
        // auxiliary reach variables. This catches a bad CSR assembly or solve.
        let mut r = vec![0.; n];
        a.apply_serial(&self.ids, &self.slots, &x, &mut r, transpose);
        for (v, &target) in r.iter_mut().zip(b) {
            *v -= target;
        }
        let relative = self.mg.scaled(&r) / initial;
        ensure!(
            relative <= tol,
            format!("layered sparse solve failed true scaled residual ({relative:e})")
        );
        Ok(Solution {
            x,
            it: result.iterations,
            relative,
        })
    }
}
