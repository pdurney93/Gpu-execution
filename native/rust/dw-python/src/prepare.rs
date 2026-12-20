// SPDX-License-Identifier: AGPL-3.0-only
//! Synchronous host preparation. Borrow contiguous NumPy inputs under the
//! GIL and hand owned flat buffers to Warp. No views escape these calls.
use super::{value, Array, Indices, Int, Output};
use dw_core::warp_setup::{self, Planar};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

type IntOut<'a> = Bound<'a, PyArray1<i32>>;
type GeneralHead<'a> = (Int<'a>, Array<'a>);
fn grid<'a>(
    shape: [usize; 2],
    t: &'a Array<'_>,
    masks: &'a [Int<'_>; 2],
    ghb: &'a Option<GeneralHead<'_>>,
    storage: &'a Option<Array<'_>>,
) -> PyResult<Planar<'a>> {
    Ok(Planar {
        shape,
        t: t.as_slice()?,
        active: masks[0].as_slice()?,
        fixed: masks[1].as_slice()?,
        ghb: match ghb {
            Some((m, f)) => Some((m.as_slice()?, f.as_slice()?)),
            None => None,
        },
        storage: storage.as_ref().map(|v| v.as_slice()).transpose()?,
    })
}

#[pyfunction]
#[pyo3(signature=(shape,t,masks,ghb,storage))]
fn warp_diagonal<'py>(
    py: Python<'py>,
    shape: [usize; 2],
    t: Array<'_>,
    masks: [Int<'_>; 2],
    ghb: Option<GeneralHead<'_>>,
    storage: Option<Array<'_>>,
) -> PyResult<Output<'py>> {
    Ok(grid(shape, &t, &masks, &ghb, &storage)?
        .diagonal()
        .map_err(value)?
        .into_pyarray(py))
}

type CoarseOutput<'a> = (Vec<Output<'a>>, Vec<IntOut<'a>>, Option<Output<'a>>);
#[pyfunction]
#[pyo3(signature=(shape,fields,masks,ghb,width,storage))]
fn warp_coarse<'py>(
    py: Python<'py>,
    shape: [usize; 2],
    fields: [Array<'_>; 2],
    masks: [Int<'_>; 2],
    ghb: Option<GeneralHead<'_>>,
    width: Option<Array<'_>>,
    storage: Option<Array<'_>>,
) -> PyResult<CoarseOutput<'py>> {
    let c = grid(shape, &fields[0], &masks, &ghb, &storage)?
        .coarse(
            fields[1].as_slice()?,
            width.as_ref().map(|v| v.as_slice()).transpose()?,
        )
        .map_err(value)?;
    Ok((
        c.fields.into_iter().map(|v| v.into_pyarray(py)).collect(),
        c.masks.into_iter().map(|v| v.into_pyarray(py)).collect(),
        c.storage.map(|v| v.into_pyarray(py)),
    ))
}

#[pyfunction]
fn warp_links<'py>(
    py: Python<'py>,
    shape: [usize; 3],
    active: Int<'_>,
) -> PyResult<Vec<IntOut<'py>>> {
    Ok(warp_setup::links(shape, active.as_slice()?)
        .map_err(value)?
        .into_iter()
        .map(|v| v.into_pyarray(py))
        .collect())
}

#[pyfunction]
fn warp_packed<'py>(
    py: Python<'py>,
    shape: [usize; 3],
    rows: Int<'_>,
    slots: Int<'_>,
    coarsen: bool,
) -> PyResult<Vec<IntOut<'py>>> {
    let p =
        warp_setup::packed(shape, rows.as_slice()?, slots.as_slice()?, coarsen).map_err(value)?;
    let [red, black] = p.colours;
    Ok([p.adjacency, red, black, p.coarse_rows, p.parent]
        .into_iter()
        .map(|v| v.into_pyarray(py))
        .collect())
}

#[pyfunction]
fn warp_layered<'py>(
    py: Python<'py>,
    shape: [usize; 3],
    active: Int<'_>,
    height: Array<'_>,
    fields: [Array<'_>; 3],
    spacing: [Array<'_>; 2],
    links: [Indices<'_>; 2],
) -> PyResult<Option<Vec<Output<'py>>>> {
    let faces = warp_setup::layered(
        shape,
        active.as_slice()?,
        height.as_slice()?,
        [
            fields[0].as_slice()?,
            fields[1].as_slice()?,
            fields[2].as_slice()?,
        ],
        spacing[0].as_slice()?,
        spacing[1].as_slice()?,
        [links[0].as_slice()?, links[1].as_slice()?],
    )
    .map_err(value)?;
    Ok(faces.map(|v| v.into_iter().map(|f| f.into_pyarray(py)).collect()))
}

#[pyfunction]
fn warp_receivers<'py>(
    py: Python<'py>,
    shape: [usize; 3],
    active: Int<'_>,
    fixed: Int<'_>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    Ok(
        warp_setup::receivers(shape, active.as_slice()?, fixed.as_slice()?)
            .map_err(value)?
            .into_pyarray(py),
    )
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(warp_receivers, m)?)?;
    m.add_function(wrap_pyfunction!(warp_diagonal, m)?)?;
    m.add_function(wrap_pyfunction!(warp_coarse, m)?)?;
    m.add_function(wrap_pyfunction!(warp_links, m)?)?;
    m.add_function(wrap_pyfunction!(warp_packed, m)?)?;
    m.add_function(wrap_pyfunction!(warp_layered, m)?)?;
    Ok(())
}
