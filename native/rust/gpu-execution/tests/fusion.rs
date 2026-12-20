// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(feature = "warp")]
use gpu_execution::{reduction::Reduce, warp_source, Device, Result, Target};

warp_source!(
    mapped,
    r#"
@wp.func
def accumulate(a:wp.array(dtype=wp.float64),x:wp.float64):
    wp.atomic_add(a,0,x)
    wp.atomic_add(a,1,x*x)
    wp.atomic_min(a,2,x)
    wp.atomic_max(a,3,x)
@wp.kernel
def mapped(x:wp.array(dtype=wp.float32),y:wp.array(dtype=wp.float64),a:wp.array(dtype=wp.float64)):
    i=wp.tid()
    if i%7==4:
        return
    v=wp.float64(x[i])
    y[i]=v+wp.float64(2.0)
    accumulate(a,v)
"#
);
warp_source!(
    grid,
    r#"
@wp.kernel
def grid(x:wp.array2d(dtype=int),out:wp.array2d(dtype=int),flags:wp.array(dtype=int)):
    r,c=wp.tid()
    v=x[r,c]
    out[r,c]=r*100+c
    wp.atomic_or(flags,0,v)
    if c%2==0:
        wp.atomic_add(flags,1,v)
"#
);

warp_source!(
    moments,
    r#"
@wp.kernel
def moments(values:wp.array(dtype=wp.float64),total:wp.array(dtype=wp.float64),squared:wp.array(dtype=wp.float64)):
    i=wp.tid()
    v=values[i]
    wp.atomic_add(total,0,v)
    wp.atomic_add(squared,0,v*v)
"#
);

fn paired(d: &Device, n: usize) -> Result<()> {
    let pattern = [1.0e8, 1., -1.0e8, -2.75, 0.1, 1.0e-8];
    let values: Vec<f64> = pattern.iter().copied().cycle().take(n).collect();
    let squares: Vec<f64> = values.iter().map(|v| v * v).collect();
    let input = d.upload(&values)?;
    let mut sum = d.upload(&[4.25f64, 99.])?;
    let mut norm = d.upload(&[-2.5f64])?;
    let mut reference = d.upload(&[4.25f64, -2.5])?;
    d.trim_scratch();
    let start = d.stats();
    moments(d, n, &input, &mut sum, &mut norm)?;
    d.synchronize()?;
    let before = d.stats();
    let time = std::time::Instant::now();
    moments(d, n, &input, &mut sum, &mut norm)?;
    d.synchronize()?;
    let elapsed = time.elapsed();
    let after = d.stats();
    assert_eq!(before.allocations, after.allocations);
    assert_eq!(start.h2d_bytes, after.h2d_bytes);
    assert_eq!(start.d2h_bytes, after.d2h_bytes);
    if n == 100003 {
        if d.target() != Target::Cpu {
            // One map plus either three passes or two with a fused tail.
            assert!(matches!(after.dispatches - before.dispatches, 3 | 4));
        }
        eprintln!(
            "two sums n={n} warm={elapsed:?} dispatches={} scratch_bytes={}",
            after.dispatches - before.dispatches,
            after.allocated_bytes - start.allocated_bytes
        );
    }
    let square = d.upload(&squares)?;
    for _ in 0..2 {
        input.reduce_at(&mut reference, 0, Reduce::Sum)?;
        square.reduce_at(&mut reference, 1, Reduce::Sum)?;
    }
    let expected = reference.read()?;
    let totals = sum.read()?;
    assert_eq!(totals[0].to_bits(), expected[0].to_bits());
    assert_eq!(totals[1], 99.);
    assert_eq!(norm.read()?[0].to_bits(), expected[1].to_bits());
    Ok(())
}

fn compare(d: &Device, n: usize) -> Result<()> {
    let values = [1.0e9f32, 1.0, 0.03125, -1.0e9, -5.25, 1.0e-8, 2.5, -1.5];
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut channels = vec![Vec::new(); 4];
    for i in 0..n {
        let value = values[i % values.len()];
        x.push(value);
        let v = value as f64;
        let skip = i % 7 == 4;
        y.push(if skip { -19. } else { v + 2.0 });
        let item = if skip {
            [0., 0., f64::INFINITY, f64::NEG_INFINITY]
        } else {
            [v, v * v, v, v]
        };
        for j in 0..4 {
            channels[j].push(item[j]);
        }
    }
    let x = d.upload(&x)?;
    let mut out = d.upload(&vec![-19.; n])?;
    let initial = [0.1, 2., 17., -4., 13.];
    let mut actual = d.upload(&initial)?;
    d.trim_scratch();
    let before = d.stats();
    mapped(d, n, &x, &mut out, &mut actual)?;
    let after = d.stats();
    if n > 32 {
        // Four channel partials and the shared remainder of the tree.
        assert!(
            (after.allocated_bytes - before.allocated_bytes) < n * 8,
            "materialized a full length channel"
        );
    }
    assert_eq!(after.h2d_bytes, before.h2d_bytes);
    assert_eq!(after.d2h_bytes, before.d2h_bytes);
    assert_eq!(out.read()?, y);
    let mut expected = d.upload(&initial)?;
    for (j, op) in [Reduce::Sum, Reduce::Sum, Reduce::Min, Reduce::Max]
        .into_iter()
        .enumerate()
    {
        let partial = d.upload(&channels[j])?;
        partial.reduce_at(&mut expected, j, op)?;
    }
    let a = actual.read()?;
    let b = expected.read()?;
    for (left, right) in a.iter().zip(&b) {
        assert_eq!(left.to_bits(), right.to_bits());
    }
    if n > 32 {
        let mut short = d.upload(&vec![-1.; n - 1])?;
        assert!(mapped(d, n, &x, &mut short, &mut actual).is_err());
        assert_eq!(short.read()?, vec![-1.; n - 1]);
        let tiny = d.upload(&[1.0f32])?;
        assert!(mapped(d, n, &tiny, &mut out, &mut actual).is_err());
        assert_eq!(out.read()?, y);
        assert_eq!(actual.read()?, b);
    }
    Ok(())
}
fn exercise(d: &Device) -> Result<()> {
    let before = d.stats().allocated_bytes;
    let policy = d.scratch_stats()?;
    d.configure_scratch(128, 2)?;
    let active = d.scratch(64, 3i32)?;
    drop(d.scratch(16, 0i32)?);
    drop(d.scratch(8, 0i32)?);
    drop(d.scratch(7, 0i32)?);
    assert_eq!(d.scratch_stats()?.cached_bytes, 60);
    assert_eq!(d.scratch_stats()?.cached_entries, 2);
    d.configure_scratch(30, 2)?;
    assert_eq!(d.scratch_stats()?.cached_bytes, 28);
    d.configure_scratch(0, 0)?;
    assert_eq!(d.scratch_stats()?.cached_bytes, 0);
    assert_eq!(active.read()?, vec![3; 64]);
    drop(active);
    assert_eq!(d.stats().allocated_bytes, before);
    d.configure_scratch(policy.limit_bytes, policy.limit_entries)?;
    for n in [1, 31, 32, 33, 1025, 100003] {
        compare(d, n)?;
        paired(d, n)?;
    }
    let short = d.upload(&[1.0f32])?;
    let long = d.upload(&[2.0f32; 33])?;
    let mut a = d.upload(&[3.0f32])?;
    let mut b = d.upload(&[4.0f32])?;
    let mut empty = d.zeros::<f32>(0)?;
    assert!(short.sum_pair(&long, &mut a, &mut b).is_err());
    assert!(short.sum_pair(&short, &mut a, &mut empty).is_err());
    empty.sum_pair(&empty, &mut a, &mut b)?;
    long.sum_pair(&long, &mut a, &mut b)?;
    assert_eq!(a.read()?, [69.]);
    assert_eq!(b.read()?, [70.]);
    let mut values = Vec::new();
    let mut answer = Vec::new();
    let mut totals = [64, 7];
    for r in 0..31 {
        for c in 0..13 {
            let v = 1 << ((r + c) % 5);
            totals[0] |= v;
            if c % 2 == 0 {
                totals[1] += v;
            }
            values.push(v);
            answer.push(r * 100 + c);
        }
    }
    let x = d.upload(&values)?;
    let mut y = d.zeros(values.len())?;
    let mut counters = d.upload(&[64, 7])?;
    grid(d, [31, 13], &x, &mut y, &mut counters)?;
    assert_eq!(counters.read()?, totals);
    assert_eq!(y.read()?, answer);
    Ok(())
}
#[test]
fn fused_map_and_reductions() -> Result<()> {
    exercise(&Device::cpu())
}
#[test]
#[ignore = "requires an explicit accelerator"]
fn fused_device_map_and_reductions() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(target, Target::Cpu);
    exercise(&Device::open(target)?)
}

#[test]
fn input_order_cpu_reference_keeps_each_addition_and_slot() -> Result<()> {
    let d = Device::cpu();
    let mut terms = vec![0f64; 33];
    terms[..3].copy_from_slice(&[2f64.powi(54), -2f64.powi(54), 1.]);
    let input = d.upload(&terms)?;
    let mut sums = d.upload(&[0., 0., 7.])?;
    input.reduce_at(&mut sums, 0, Reduce::Sum)?;
    input.sum_in_order_at(&mut sums, 1)?;
    d.upload(&[3f64, 4.])?.sum_in_order_at(&mut sums, 2)?;
    assert_eq!(sums.read()?, [0., 1., 14.]);
    assert!(input.sum_in_order_at(&mut sums, 3).is_err());
    let mut foreign = Device::cpu().upload(&[3.])?;
    assert!(input.sum_in_order_at(&mut foreign, 0).is_err());
    let mut f = d.upload(&[1f32])?;
    d.upload(&[2f32.powi(25), -2f32.powi(25)])?
        .sum_in_order_at(&mut f, 0)?;
    assert_eq!(f.read()?, [0.]);
    Ok(())
}
