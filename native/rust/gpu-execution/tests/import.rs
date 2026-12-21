// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(feature = "warp")]
use gpu_execution::{warp_source, Device, Result};

warp_source!(
    reduce_cells,
    r#"
@wp.kernel
def reduce_cells(
    x: wp.array2d(dtype=wp.float64),
    active: wp.array(dtype=wp.int32, ndim=2),
    bias: wp.array(dtype=wp.float64),
    peak: wp.array(dtype=wp.float64),
    total: wp.array(dtype=wp.float64),
):
    j, i = wp.tid()
    if active[j,i] == 0:
        return
    value = x[j,i] + bias[0]
    wp.atomic_max(peak, 0, value)
    wp.atomic_add(total, 0, value)
"#
);

warp_source!(
    fill,
    r#"
@wp.kernel(enable_backward=False)
def fill(data: wp.array(dtype=wp.int32), value: wp.int32):
    data[wp.tid()] = value
"#
);

warp_source!(
    forward_members,
    r#"
@wp.struct
class Pair:
    x: wp.array(dtype=wp.float64)
    unused: wp.array(dtype=wp.float64)
    bias: wp.float64

@wp.func
def sample(p: Pair, slot: int) -> wp.float64:
    return p.x[slot] + p.bias

@wp.func
def emit_value(p: Pair, target: wp.array(dtype=wp.float64), pos: int):
    target[pos] = sample(p, pos)

@wp.kernel
def forward_members(inputs: Pair, out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    emit_value(inputs, out, i)
"#
);
warp_source!(
    control_update,
    r#"
@wp.kernel
def control_update(x:wp.array(dtype=wp.float64),ctrl:wp.array(dtype=wp.float64)):
    i=wp.tid()
    wp.atomic_min(ctrl,1,x[i]*ctrl[3])
    wp.atomic_max(ctrl,2,x[i]*ctrl[0])
"#
);
warp_source!(
    paired,
    r#"
@wp.func
def advance(x:wp.array(dtype=wp.int32), k:int) -> tuple[int,int]:
    x[k] += 1
    if x[k] < 0:
        return x[k], 0
    return x[k], x[k]+2

@wp.kernel
def paired(a:wp.array(dtype=wp.int32), result:wp.array(dtype=wp.int32)):
    i=wp.tid()
    u,v=advance(a,i)
    result[i]=u+v
"#
);

warp_source!(
    store_column,
    r#"
from typing import Any
@wp.kernel
def store_column(values:wp.array(dtype=Any), part:wp.array2d(dtype=Any), offset:int):
    i=wp.tid()
    part[offset+i,1]=part.dtype(wp.float64(values[i])+wp.float64(0.125))
"#
);

fn offset_table(d: &Device) -> Result<()> {
    let x = d.upload(&[0.25, 0.75])?;
    let y = d.upload(&[0.25f32, 0.75])?;
    let mut double = d.zeros(12)?;
    let mut single = d.zeros(12)?;
    double.reshape(&[4, 3])?;
    single.reshape(&[4, 3])?;
    store_column(d, 2, &x, &mut double, 1)?;
    store_column__f32(d, 2, &y, &mut single, 1)?;
    let expected = [0., 0., 0., 0., 0.375, 0., 0., 0.875, 0., 0., 0., 0.];
    assert_eq!(double.read()?, expected);
    assert_eq!(single.read()?, expected.map(f64_to_single));
    for bad in [-1, 3, i32::MAX] {
        assert!(store_column(d, 2, &x, &mut double, bad).is_err());
    }
    assert_eq!(double.read()?, expected);
    Ok(())
}

fn f64_to_single(value: f64) -> f32 {
    value as f32
}

fn run(d: &Device) -> Result<()> {
    offset_table(d)?;
    let mut a = d.upload(&[-3i32, 0, 7])?;
    let mut combined = d.empty(3)?;
    paired(d, 3, &mut a, &mut combined)?;
    assert_eq!(a.read()?, [-2, 1, 8]);
    assert_eq!(combined.read()?, [-2, 4, 18]);
    let forcing = d.upload(&[2., 1., -2., -6.])?;
    let mut control = d.upload(&[0.5, 12., -0.25, 2.])?;
    control_update(d, 4, &forcing, &mut control)?;
    assert_eq!(control.read()?, [0.5, -12., 1., 2.]);
    assert!(control_update(d, 4, &forcing, &mut d.zeros(3)?).is_err());
    let data = d.upload(&[-2., 3., 4.])?;
    let mut adjusted = d.empty::<f64>(3)?;
    forward_members(d, 3, &data, 0.125, &mut adjusted)?;
    assert_eq!(adjusted.read()?, [-1.875, 3.125, 4.125]);
    packed(d)?;
    let mut stats = d.upload(&[11., 7., -8., 3., 51.])?;
    let samples = d.upload(&[1., -7., 8., 0., -3.])?;
    let before = d.stats();
    moments(d, 5, &samples, &mut stats)?;
    let after = d.stats();
    assert_eq!(before.synchronizations, after.synchronizations);
    assert_eq!(before.d2h_bytes, after.d2h_bytes);
    assert_eq!(stats.read()?, [11., 6., 8., -7., 51.]);
    let mut short = d.zeros(3)?;
    assert!(moments(d, 5, &samples, &mut short).is_err());
    assert_eq!(short.read()?, [0.; 3]);
    moments(d, 5, &samples, &mut stats)?;
    assert_eq!(stats.read()?, [11., 5., 8., -7., 51.]);
    let inputs = d.upload(&[-2., -7., -3., -1., -6., -5., -9., -4.])?;
    let mut low = d.zeros(2)?;
    let mut high = d.zeros(2)?;
    let before = d.stats();
    extrema(d, 8, &inputs, &mut low, &mut high, 4)?;
    let after = d.stats();
    assert_eq!(before.allocations, after.allocations);
    assert_eq!(before.synchronizations, after.synchronizations);
    assert_eq!(low.read()?, [-7., -9.]);
    assert_eq!(high.read()?, [-1., -4.]);
    assert!(extrema(d, 7, &inputs, &mut low, &mut high, 4).is_err());
    assert!(extrema(d, 8, &inputs, &mut low, &mut high, 0).is_err());
    assert!(extrema(d, 8, &inputs, &mut low, &mut high, -1).is_err());

    let tiny = d.upload(&[1., 2., 3., 4.])?;
    let mut minima = d.upload(&[-40.; 4])?;
    let mut maxima = d.upload(&[-50.; 4])?;
    let before = d.stats().dispatches;
    let error = extrema(d, 128, &tiny, &mut minima, &mut maxima, 32).unwrap_err();
    assert!(error.to_string().contains("src"), "{error}");
    assert_eq!(before, d.stats().dispatches);
    assert_eq!(minima.read()?, [-40.; 4]);
    assert_eq!(maxima.read()?, [-50.; 4]);
    let all = d.upload(&[1.; 128])?;
    assert!(extrema(d, 128, &all, &mut minima, &mut high, 32).is_err());
    assert_eq!(minima.read()?, [-40.; 4]);
    assert!(extrema(
        d,
        i32::MAX as usize + 1,
        &tiny,
        &mut minima,
        &mut maxima,
        32
    )
    .is_err());
    extrema(d, 128, &all, &mut minima, &mut maxima, 32)?;
    assert_eq!(minima.read()?, [1.; 4]);
    assert_eq!(maxima.read()?, [1.; 4]);
    let mut bins = d.upload(&[11., 12.])?;
    for invalid in [
        vec![0, 1],
        vec![1, 1, 0, 1, 0, 1, 2, 4],
        vec![1, 1, 1, 1, 0, 1, 2, -1],
    ] {
        let ids = d.upload(&invalid)?;
        let previous = d.launches();
        assert!(fold_rows(d, 8, &tiny, &ids, &mut bins, 4).is_err());
        assert_eq!(previous, d.launches());
        assert_eq!(bins.read()?, [11., 12.]);
    }
    let ids = d.upload(&[3, 2, 3, 2, 1, 0, 0, 1])?;
    fold_rows(d, 8, &tiny, &ids, &mut bins, 4)?;
    assert_eq!(bins.read()?, [14., 6.]);
    let mut rows = d.upload(&[3, 1])?;
    let mut table = d.zeros::<i32>(8)?;
    table.reshape(&[4, 2])?;
    mapped(d, 2, &rows, &mut table)?;
    assert_eq!(table.read()?, [0, 0, 1, 2, 0, 0, 3, 4]);
    for invalid in [[2, 2], [-1, 1], [4, 0]] {
        rows.write(&invalid)?;
        assert!(mapped(d, 2, &rows, &mut table).is_err());
    }
    assert_eq!(table.read()?, [0, 0, 1, 2, 0, 0, 3, 4]);
    mapped(d, 4, &d.empty(0)?, &mut table)?;
    assert_eq!(table.read()?, [0, 1, 1, 2, 2, 3, 3, 4]);
    table.reshape(&[8, 1])?;
    assert!(mapped(d, 4, &d.empty(0)?, &mut table).is_err());
    let mut result = d.zeros::<f64>(4)?;
    products(d, 4, &d.upload(&[-2., 0., 1., 4.])?, &mut result)?;
    assert_eq!(result.read()?, [5., 3., 4., 7.]);
    let mut totals = d.zeros::<i32>(5)?;
    count_items(d, 5, &d.upload(&[0, 1, 5, 11, 24])?, &mut totals)?;
    assert_eq!(totals.read()?, [0, 1, 9, 16, 16]);
    let mut coarse = d.upload(&[10, 20, 30, 40, 50, 60])?;
    assert!(coarse.reshape(&[2, 2]).is_err());
    coarse.reshape(&[2, 3])?;
    let mut fine = d.zeros::<i32>(20)?;
    fine.reshape(&[4, 5])?;
    let scale = d.upload(&[1, -1, 2, -2])?;
    interpolate(d, [4, 4], &coarse, &scale, &mut fine)?;
    assert_eq!(
        fine.read()?,
        [10, 11, 20, 21, 0, -10, -9, -20, -19, 0, 80, 81, 100, 101, 0, -80, -79, -100, -99, 0]
    );
    assert!(interpolate(d, [2, 6], &coarse, &scale, &mut fine).is_err());
    let source = d.upload(&[-3., 1., 5., f64::NAN])?;
    let mut dst = d.empty(4)?;
    filtered(d, 4, &source, &mut dst)?;
    assert_eq!(dst.read()?, [2.5, 1.25, 2.5, 0.]);
    let mut mask = d.zeros::<i32>(15)?;
    fill(d, 15, &mut mask, 1)?;
    let mut host = mask.read()?;
    assert_eq!(host, [1; 15]);
    host[14] = 0;
    mask.write(&host)?;
    let x = d.upload(&(0..15).map(|i| i as f64).collect::<Vec<_>>())?;
    let bias = d.upload(&[-1.])?;
    let mut peak = d.upload(&[-100.])?;
    let mut sum = d.upload(&[4.])?;
    reduce_cells(d, [3, 5], &x, &mask, &bias, &mut peak, &mut sum)?;
    assert_eq!(peak.read()?, [12.]);
    assert_eq!(sum.read()?, [81.]);
    assert!(reduce_cells(d, [3, 5], &x, &mask, &x, &mut peak, &mut sum).is_err());
    assert!(reduce_cells(d, [5, 4], &x, &mask, &bias, &mut peak, &mut sum).is_err());
    assert_eq!(sum.read()?, [81.]);
    Ok(())
}

#[test]
fn forward_import() -> Result<()> {
    run(&Device::cpu())
}

#[test]
#[ignore = "requires explicit accelerator"]
fn device_import() -> Result<()> {
    let t = std::env::var("DW_TEST_DEVICE")
        .map_err(|e| e.to_string())?
        .parse()?;
    assert_ne!(t, gpu_execution::Target::Cpu);
    run(&Device::open(t)?)
}

warp_source!(
    load_active,
    r#"
@wp.kernel
def load_active(order: wp.array(dtype=wp.int32), dense: wp.array(dtype=wp.float64), mask: wp.array(dtype=wp.int32), values: wp.array(dtype=wp.float64)):
    k = wp.tid()
    if mask.shape[0] == 0 or mask[k] != 0:
        values[k] = dense[order[k]]
"#
);

warp_source!(
    store_active,
    r#"
@wp.kernel
def store_active(values: wp.array(dtype=wp.float64), order: wp.array(dtype=wp.int32), dense: wp.array(dtype=wp.float64)):
    k = wp.tid()
    dense[order[k]] = values[k]
"#
);

fn packed(d: &Device) -> Result<()> {
    let mut order = d.upload(&[3, 0, 4])?;
    let dense = d.upload(&[11., 12., 13., 14., 15.])?;
    let mut values = d.zeros(3)?;
    let mask = d.zeros(0)?;
    let mut restored = d.zeros(5)?;
    load_active(d, 3, &order, &dense, &mask, &mut values)?;
    assert_eq!(values.read()?, [14., 11., 15.]);
    store_active(d, 3, &values, &order, &mut restored)?;
    let reads = d.stats().d2h_count;
    store_active(d, 3, &values, &order, &mut restored)?;
    assert_eq!(reads, d.stats().d2h_count);
    fill(d, 3, &mut order, 1)?;
    assert!(store_active(d, 3, &values, &order, &mut restored).is_err());
    assert_eq!(restored.read()?, [11., 0., 0., 14., 15.]);
    order.write(&[-1, 0, 1])?;
    assert!(load_active(d, 3, &order, &dense, &mask, &mut values).is_err());
    order.write(&[5, 0, 1])?;
    assert!(store_active(d, 3, &values, &order, &mut restored).is_err());
    Ok(())
}

warp_source!(
    filtered,
    r#"
Vector = wp.array(dtype=wp.float64)
_GAIN = wp.constant(wp.float64(1.25))

@wp.func
def bounded(x: wp.float64) -> wp.float64:
    return wp.clamp(x, wp.float64(-2.), wp.float64(2.))

@wp.func
def flux(amount: wp.float64):
    q = bounded(amount) * _GAIN
    if q < wp.float64(0.):
        return -q
    return q

@wp.kernel
def filtered(q: Vector, out: Vector):
    i = wp.tid()
    out[i] = wp.where(wp.isnan(q[i]), wp.float64(0.), flux(q[i]))
"#
);

warp_source!(
    interpolate,
    r#"
@wp.kernel
def interpolate(data: wp.array2d(dtype=int), scale: wp.array(dtype=int), out: wp.array2d(dtype=int)):
    j, i = wp.tid()
    r = j // 2
    c = i // 2
    if r >= data.shape[0] or c >= data.shape[1]:
        return
    if (i & 1) == 0:
        bias = 0
    else:
        bias = 1
    out[j, i] = data[r,c] * scale[j] + bias
"#
);

warp_source!(
    count_items,
    r#"
@wp.kernel
def count_items(limits:wp.array(dtype=int), out:wp.array(dtype=int)):
    i = wp.tid()
    j = 0
    total = 0
    while j < limits[i]:
        j += 1
        if j > 7:
            break
        if j % 2 == 0:
            continue
        total += j
    out[i] = total
"#
);

warp_source!(
    products,
    r#"
@wp.func
def pair(x:wp.float64):
    d = x
    if d < wp.float64(0.):
        d = -x
    return wp.vec2d(d,wp.float64(1.))

@wp.func
def split(x:wp.float64):
    return x, wp.float64(2.)

@wp.kernel
def products(x:wp.array(dtype=wp.float64),out:wp.array(dtype=wp.float64)):
    i=wp.tid()
    p=pair(x[i])
    a,b=split(p[0])
    a,b=b,a
    p[1]+=a
    out[i]=p[1]+b
"#
);

warp_source!(
    mapped,
    r#"
@wp.kernel
def mapped(rows:wp.array(dtype=int), table:wp.array2d(dtype=int)):
    tid = wp.tid()
    row = tid
    if rows.shape[0] > 0:
        row = rows[tid]
    for j in range(2):
        table[row,j] = row + j
"#
);

warp_source!(
    extrema,
    r#"
@wp.kernel
def extrema(src:wp.array(dtype=wp.float64),lo:wp.array(dtype=wp.float64),hi:wp.array(dtype=wp.float64),width:int):
    i=wp.tid()
    group=i//width
    v=src[i]
    if width==1:
        lo[group]=v
        hi[group]=v
    else:
        wp.tile_store(lo,wp.tile_min(wp.tile(v)),offset=group)
        wp.tile_store(hi,wp.tile_max(wp.tile(v)),offset=group)
"#
);

warp_source!(
    moments,
    r#"
LOW = wp.constant(3)
@wp.kernel
def moments(x:wp.array(dtype=wp.float64),stats:wp.array(dtype=wp.float64)):
    i=wp.tid()
    if x[i]==wp.float64(0.):
        return
    wp.atomic_add(stats,1,x[i])
    wp.atomic_max(stats,2,x[i])
    wp.atomic_min(stats,LOW,x[i])
"#
);

warp_source!(
    fold_rows,
    r#"
@wp.kernel
def fold_rows(values:wp.array(dtype=wp.float64),rows:wp.array(dtype=wp.int32),out:wp.array(dtype=wp.float64),width:int):
    i=wp.tid()
    group=i//width
    v=values[rows[i]]
    if width==1:
        out[group]=v
    else:
        wp.tile_store(out,wp.tile_sum(wp.tile(v)),offset=group)
"#
);

warp_source!(
    point_accumulate,
    r#"
@wp.kernel
def point_accumulate(x:wp.array(dtype=wp.float64),out:wp.array(dtype=wp.float64)):
    i=wp.tid()
    if x[i] < wp.float64(0.):
        out[i] -= x[i]
"#
);

#[test]
fn independent_worker_tail_and_validation() -> Result<()> {
    // Exercise the parallel path with GPU_EXECUTION_CPU_THREADS=2.
    // Leave extra storage after an odd-sized in-place launch.
    let device = Device::cpu();
    let n = 65_539;
    let mut out = device.upload(&vec![1.; n + 1])?;
    let input = device.upload(&vec![-2.; n])?;
    point_accumulate(&device, n, &input, &mut out)?;
    let actual = out.read()?;
    assert!(actual[..n].iter().all(|value| *value == 3.));
    assert_eq!(actual[n], 1.);
    assert!(point_accumulate(&device, n + 1, &input, &mut out).is_err());
    assert_eq!(actual, out.read()?);
    Ok(())
}

warp_source!(
    partial_products,
    r#"
@wp.kernel
def partial_products(a:wp.array2d(dtype=wp.float64), x:wp.array(dtype=wp.float64),
                     dst:wp.array2d(dtype=wp.float64), count:int, step:int):
    i,j = wp.tid()
    acc=wp.float64(0.)
    k=j
    while k<count:
        acc+=a[i,k]*x[k]
        k+=step
    dst[i,j]=acc
"#
);

#[test]
fn striped_partial_products_preserve_each_lane_order() -> Result<()> {
    exercise_partial_products(Device::cpu())
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires an explicit Vulkan adapter"]
fn striped_partial_products_use_device_shader_and_validate_lengths() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE")
        .expect("select a device")
        .parse()?;
    assert_ne!(target, gpu_execution::Target::Cpu);
    exercise_partial_products(Device::open(target)?)
}

fn exercise_partial_products(d: Device) -> Result<()> {
    use gpu_execution::checked::{take_compiled_path, CompiledPath};
    let data = [
        1.0e16, 3., -7., -1.0e16, -0., 5., 1., 1., 93., 21., 71., -1.0e16, 7., 18., 1.0e16, 9., 0.,
        37.,
    ];
    let weights = [1., -0.5, 1., 1., 0.125, 1., 1., -3.];
    let mut a = d.upload(&data)?;
    a.reshape(&[2, 9])?;
    let x = d.upload(&weights)?;
    let mut unchanged = d.upload(&[17.; 10])?;
    unchanged.reshape(&[2, 5])?;
    for (count, step) in [(8, 0), (8, -1), (9, 3), (10, 3), (8, i32::MAX)] {
        assert!(partial_products(&d, [2, 3], &a, &x, &mut unchanged, count, step).is_err());
        assert_eq!(unchanged.read()?, [17.; 10]);
    }
    for step in [3, 4] {
        let mut dst = d.upload(&[911.; 10])?;
        dst.reshape(&[2, 5])?;
        take_compiled_path();
        partial_products(&d, [2, 3], &a, &x, &mut dst, 8, step)?;
        assert_eq!(
            take_compiled_path(),
            (step == 3 && d.target() == gpu_execution::Target::Cpu)
                .then_some(CompiledPath::StripedDots)
        );
        let actual = dst.read()?;
        for row in 0..2 {
            for j in 0..5 {
                let mut expected: f64 = 911.;
                if j < 3 {
                    expected = 0.;
                    for k in (j..8).step_by(step as usize) {
                        expected += data[row * 9 + k] * weights[k];
                    }
                }
                assert_eq!(expected.to_bits(), actual[row * 5 + j].to_bits());
            }
        }
    }
    Ok(())
}
