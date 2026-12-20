// SPDX-License-Identifier: AGPL-3.0-only
//! Resident gather, affine update, masked squared norm and scatter.
//! Run one target and precision per process. Outputs a single JSON record.
use gpu_execution::{kernel, reduction::Reduce, Device, DeviceStats, Result, Target};
use serde_json::{json, Value};
use std::time::Instant;

fn counters(a: DeviceStats, b: DeviceStats) -> Value {
    json!({
        "allocations":b.allocations-a.allocations, "peak_bytes":b.peak_bytes,
        "h2d_count":b.h2d_count-a.h2d_count,"h2d_bytes":b.h2d_bytes-a.h2d_bytes,
        "d2h_count":b.d2h_count-a.d2h_count,"d2h_bytes":b.d2h_bytes-a.d2h_bytes,
        "d2d_count":b.d2d_count-a.d2d_count,"d2d_bytes":b.d2d_bytes-a.d2d_bytes,
        "dispatches":b.dispatches-a.dispatches,
        "synchronizations":b.synchronizations-a.synchronizations,
        "scratch_hits":b.scratch_hits-a.scratch_hits
    })
}

// The fields are dyadic. The affine update is exact even at FP32 and
// the host FP64 sum is exact throughout the supported problem sizes.
fn field(i: usize) -> (f64, f64) {
    ((i % 19) as f64 / 16. - 0.5625, (i % 13) as f64 / 8. - 0.75)
}

macro_rules! precision {
    ($name:ident,$value:ident,$sum:ident,$dispatch:ident) => {
        #[kernel]
        fn $dispatch(i:usize,rows:&[i32], #[gather(rows)] x:&[$value],
            #[gather(rows)] y:&[$value], #[scatter(rows)] output:&mut [$value],
            squares:&mut [$sum],scale:$value) {
            let j=rows[i] as usize;
            let updated=x[j]*scale+y[j];
            output[j]=updated;
            if j%7usize==0usize {squares[i]=0 as $sum;}
            else {
                let v=updated as $sum;
                squares[i]=v*v;
            }
        }

        fn $name(d:&Device,n:usize,repeats:usize)->Result<Value>{
            let construction=Instant::now();
            let mut x=Vec::with_capacity(n);
            let mut y=Vec::with_capacity(n);
            let mut rows=Vec::with_capacity(n);
            let mut exact=0.0;
            for j in 0..n {
                let (a,b)=field(j);
                x.push(a as $value);
                y.push(b as $value);
                rows.push((n-1-j) as i32);
                if j%7!=0 {
                    let v=2.*a+b;
                    exact+=v*v;
                }
            }
            let built=construction.elapsed().as_secs_f64();
            let transfer=Instant::now();
            let a=d.from_vec(x)?;
            let b=d.from_vec(y)?;
            let ids=d.from_vec(rows)?;
            let mut copy=d.empty::<$value>(n)?;
            let mut out=d.empty::<$value>(n)?;
            let mut squares=d.empty::<$sum>(n)?;
            let mut total=d.empty::<$sum>(1)?;
            d.synchronize()?;
            let uploaded=transfer.elapsed().as_secs_f64();
            let initial=d.stats();
            let mut first=0.0;
            let mut steady=0.0;
            let mut warm=initial;
            #[cfg(feature="vulkan")]
            let mut timings=[Value::Null,Value::Null];
            #[cfg(not(feature="vulkan"))]
            let timings=[Value::Null,Value::Null];
            for batch in [1,repeats].into_iter().enumerate() {
                #[cfg(feature="vulkan")]
                let began=gpu_execution::tuning::timing::Window::start();
                #[cfg(not(feature="vulkan"))]
                let began=Instant::now();
                for _ in 0..batch.1 {
                    copy.copy_from(&b,0,0,n)?;
                    $dispatch(d,n,&ids,&a,&copy,&mut out,&mut squares,2.)?;
                    total.fill(0.)?;
                    squares.reduce_into(&mut total,Reduce::Sum)?;
                }
                d.synchronize()?;
                #[cfg(feature="vulkan")]
                let elapsed={
                    let t=began.finish(matches!(d.target(),Target::Cpu | Target::VulkanSoftware));
                    timings[batch.0]=json!(t);
                    t.wall_s
                };
                #[cfg(not(feature="vulkan"))]
                let elapsed=began.elapsed().as_secs_f64();
                if batch.0==0 {
                    first=elapsed;
                    warm=d.stats();
                }else{steady=elapsed;}
            }
            let after=d.stats();
            if warm.allocations!=after.allocations || warm.h2d_count!=after.h2d_count ||
                warm.d2h_count!=after.d2h_count || after.synchronizations-warm.synchronizations!=1 {
                return Err("unexpected host interaction in the measured batch".into());
            }
            let download=Instant::now();
            let found=f64::from(total.read()?[0]);
            let output=out.read()?;
            let downloaded=download.elapsed().as_secs_f64();
            for (i,v) in output.into_iter().enumerate() {
                let (a,b)=field(i);
                if f64::from(v)!=2.*a+b {
                    return Err(format!("incorrect affine output at {i}"));
                }
            }
            let error=(found-exact).abs();
            // Each level adds at most 31 terms to the running sum. Use
            // the positive-sum forward error bound gamma_(31 * levels).
            let mut levels=1;
            let mut m=n;
            while m>32 {m=m.div_ceil(32);levels+=1;}
            let k=f64::from($sum::EPSILON)*0.5*f64::from(31*levels);
            let tolerance=exact*k/(1.-k);
            if !found.is_finite() || error>tolerance {
                return Err(format!("masked norm squared {found}, expected {exact}, bound {tolerance}"));
            }
            Ok(json!({
                "construction_s":built,"allocation_and_upload_s":uploaded,
                "first_timing":timings[0],"steady_timing":timings[1],
                "first_batch_s":first,"steady_batch_s":steady,
                "steady_iteration_s":steady/(repeats as f64),
                "readback_s":downloaded,
                "elements_per_second":n as f64*repeats as f64/steady,
                "affine_max_abs":0.0,"sum_abs_error":error,"sum_bound":tolerance,
                "masked_squared_norm":found,"reference":exact,
                "initial":counters(DeviceStats::default(),initial),
                "cold":counters(initial,warm),"steady":counters(warm,after),
                "readback":counters(after,d.stats())
            }))
        }
    }
}
precision!(single, f32, f32, masked_f32);
precision!(mixed, f32, f64, masked_mixed);
precision!(double, f64, f64, masked_f64);

fn size(arg: Option<String>, default: usize) -> Result<usize> {
    if let Some(text) = arg {
        if let Ok(n) = text.parse::<usize>() {
            if (1..=i32::MAX as usize).contains(&n) {
                return Ok(n);
            }
        }
        return Err("expected a positive 32-bit size".into());
    }
    Ok(default)
}

fn main() -> Result<()> {
    let start = Instant::now();
    let mut args = std::env::args().skip(1);
    let selector = args.next().unwrap_or("cpu".into());
    let target: Target = selector.parse()?;
    let precision = args.next().unwrap_or("f64".into());
    let n = size(args.next(), 1_048_583)?;
    let repeats = size(args.next(), 20)?;
    if args.next().is_some() {
        return Err("usage: benchmark TARGET f32|mixed|f64 [ELEMENTS] [REPEATS]".into());
    }
    let d = Device::open(target)?;
    if precision != "f32" && !d.supports_f64() {
        return Err("requested precision needs FP64".into());
    }
    let setup = start.elapsed().as_secs_f64();
    let data = match precision.as_str() {
        "f32" => single(&d, n, repeats)?,
        "mixed" => mixed(&d, n, repeats)?,
        "f64" => double(&d, n, repeats)?,
        _ => return Err("precision must be f32, mixed or f64".into()),
    };
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "{}",
        json!({
            "workload":"resident_masked_squared_norm","device":selector,"adapter":d.adapter(),
            "software_vulkan":target==Target::VulkanSoftware,"fp64":d.supports_f64(),
            "uint8":d.supports_u8(),"int64":d.supports_i64(),"precision":precision,
            "debug":cfg!(debug_assertions),"elements":n,"repeats":repeats,"setup_s":setup,
            "end_to_end_s":elapsed,"measurements":data
        })
    );
    Ok(())
}
