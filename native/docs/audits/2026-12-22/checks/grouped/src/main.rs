use gpu_execution::{kernel, Device, Result};
#[kernel]
fn accumulate(i: usize, ids: &[i32], input: &[f64], #[group_rows(ids, None, true, false)] out: &mut [f64]) {
    if input[i] < 0.0f64 {
        return;
    }
    out[ids[i] as usize] += input[i];
}
fn main() -> Result<()> {
    for target in ["cpu","vulkan-software"] {
        let d=Device::open(target.parse()?)?;
        let input=d.upload(&[-1.0f64,7.0])?;
        for keys in [[0,0],[-1,-1]] {
            let ids=d.upload(&keys)?;
            let mut output=d.zeros::<f64>(1)?;
            let _cached = ids.grouped_rows(None,2,1,true)?;
            let before=d.launches();
            accumulate(&d,2,&ids,&input,&mut output)?;
            println!("target={target} ids={keys:?} data={:?} launches={}",output.read()?,d.launches()-before);
        }
    }
    Ok(())
}
