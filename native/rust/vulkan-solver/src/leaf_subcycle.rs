// SPDX-License-Identifier: AGPL-3.0-only
//! Two-rate ownership stays static even as the wet front moves. Store the
//! crossing faces first so the interface reduction touches only those faces.
use crate::{leaf_pressure::Projection, Engine, Params, Replay, Result};

pub fn bind(mask: &[i32], ids: &mut Vec<i32>, fields: &mut usize, p: &mut Params) -> Result<()> {
    if mask.is_empty() {
        return Ok(());
    }
    let n = p[0] as usize;
    let m = p[1] as usize;
    if mask.len() != n || mask.iter().any(|&v| v != 0 && v != 1) {
        return Err("invalid local subcycle mask".into());
    }
    let mut cells: Vec<i32> = Vec::with_capacity(n);
    let mut edges: Vec<i32> = Vec::with_capacity(m);
    let mut inner = Vec::new();
    let mut outer = Vec::new();
    for (i, &fast) in mask.iter().enumerate() {
        if fast == 1 {
            cells.push(i as i32);
        } else if p[4] != 0 && ids[p[6] as usize + i] >= 0 {
            return Err("pressure rows must be fast".into());
        }
    }
    p[16] = cells.len() as i32;
    for (i, &fast) in mask.iter().enumerate() {
        if fast == 0 {
            cells.push(i as i32);
        }
    }
    let left = 2 * n + 1 + m + p[2] as usize;
    let mut crossing = vec![0_i32; m];
    let mut donors = vec![false; n];
    for f in 0..m {
        let a = ids[left + f];
        let b = ids[left + m + f];
        let l = a >= 0 && mask[a as usize] == 1;
        let r = b >= 0 && mask[b as usize] == 1;
        if a >= 0 && b >= 0 && l != r {
            crossing[f] = 1;
            donors[if l { b } else { a } as usize] = true;
            edges.push(f as i32);
        } else if l || r {
            inner.push(f as i32);
        } else {
            outer.push(f as i32);
        }
    }
    if edges.is_empty() {
        return Err("empty coarse/fine interface".into());
    }
    p[20] = edges.len() as i32;
    edges.extend(inner);
    p[17] = edges.len() as i32;
    edges.extend(outer);
    p[18] = ids.len() as i32;
    ids.extend(cells);
    p[19] = ids.len() as i32;
    ids.extend(edges);
    p[22] = ids.len() as i32;
    ids.extend(crossing);
    p[23] = ids.len() as i32;
    ids.extend(mask);
    // All other slow cells are isolated from fast-time donor requests.
    p[25] = ids.len() as i32;
    for (i, &donor) in donors.iter().enumerate() {
        if donor {
            ids.push(i as i32);
        }
    }
    p[24] = ids.len() as i32 - p[25];
    p[21] = *fields as i32;
    *fields += 7 * p[16] as usize + p[24] as usize + p[17] as usize + 5 * p[20] as usize;
    Ok(())
}

pub unsafe fn record(engine: &Engine, mut fast: Params, projection: &Projection) -> Result<Replay> {
    fast[15] = 1;
    let mut slow = fast;
    slow[15] = 2;
    let n = fast[0];
    let m = fast[1];
    let nc = fast[16];
    let nf = fast[17];
    let ns = n - nc;
    let outer = (m - nf).max(1);
    let boundary = fast[20];
    let mut cmd = engine.record()?;
    for _ in 0..8 {
        // A slot starts a new outer transaction only at a common time.
        cmd.launch("lf_sc_enter", slow, 256);
        cmd.launch("lf_sc_cap", slow, ns);
        cmd.launch("lf_sc_wave", slow, boundary);
        cmd.launch("lf_sc_begin", slow, 256);
        cmd.launch("lf_source", slow, n);
        cmd.launch("lf_predict", slow, ns);
        cmd.launch("lf_face", slow, outer);
        cmd.launch("lf_decide", slow, 256);
        cmd.launch("lf_sc_clear", slow, nf);
        cmd.launch("lf_donor", slow, ns);
        cmd.launch("lf_accept", slow, outer);
        cmd.launch("lf_sc_reserve", slow, fast[24]);
        cmd.launch("lf_sc_save", slow, nc);
        cmd.launch("lf_sc_cap", fast, nc);
        cmd.launch("lf_sc_begin", fast, 256);
        cmd.launch("lf_source", fast, nc);
        cmd.launch("lf_predict", fast, nc);
        cmd.launch("lf_face", fast, nf);
        cmd.launch("lf_decide", fast, 256);
        projection.record(&mut cmd, fast);
        cmd.launch("lf_donor", fast, nc);
        cmd.launch("lf_sc_limit", fast, fast[24]);
        cmd.launch("lf_accept", fast, nf);
        cmd.launch("lf_update", fast, nc);
        cmd.launch("lf_commit", fast, nc);
        cmd.launch("lf_sc_wave", fast, boundary);
        cmd.launch("lf_sc_clock", fast, 256);
        cmd.launch("lf_sc_restore", fast, nc);
        cmd.launch("lf_sc_integral", slow, m);
        cmd.launch("lf_update", slow, ns);
        cmd.launch("lf_commit", slow, ns);
    }
    cmd.launch("lf_auto_report", fast, 256);
    cmd.finish(true)
}
