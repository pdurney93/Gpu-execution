// SPDX-License-Identifier: AGPL-3.0-only
//! Estimate sustained streaming throughput on the same pool as a run.
//! Report logical bytes. Hardware may also fetch and evict destination lines.
use rayon::prelude::*;
use std::hint::black_box;
use std::time::Instant;

const CHUNK: usize = 8192;
const N: usize = 16 * 1024 * 1024;
const REPEATS: usize = 8;

fn triad(((out, x), y): ((&mut [f64], &[f64]), &[f64])) {
    for ((v, a), b) in out.iter_mut().zip(x).zip(y) {
        *v = *a + 0.25 * *b;
    }
}

fn main() {
    let threads = std::env::args()
        .nth(1)
        .expect("provide thread count")
        .parse::<usize>()
        .expect("positive number of threads");
    assert!((1..=256).contains(&threads));
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .unwrap();
    let mut x = vec![0.5; N];
    let mut y = vec![0.25; N];
    let mut out = vec![0.; N];
    let mut time = 0.;
    for rep in 0..=REPEATS {
        let start = Instant::now();
        out.par_chunks_mut(CHUNK)
            .zip(x.par_chunks(CHUNK))
            .zip(y.par_chunks(CHUNK))
            .for_each(triad);
        black_box(&out);
        if rep != 0 {
            time += start.elapsed().as_secs_f64();
        }
        std::mem::swap(&mut x, &mut y);
        std::mem::swap(&mut y, &mut out);
    }
    assert_eq!(x[0], x[N - 1]);
    let bytes = N * REPEATS * 3 * 8;
    let rate = bytes as f64 / time * 1e-9;
    println!(r#"stream {{"threads":{threads},"bytes":{bytes},"seconds":{time},"GB_s":{rate}}}"#);
}
