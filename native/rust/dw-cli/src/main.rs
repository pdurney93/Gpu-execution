// SPDX-License-Identifier: AGPL-3.0-only
//! Native 2D confined and unconfined flow driver. No Python interpreter or extension required.
#![forbid(unsafe_code)]

mod coupled;
mod device;

use dw_core::kcycle::{
    unconfined::{valid_head, Conditions, Controls, GeneralHead, Model, Storage},
    CycleKind,
};
use lzma_rust2::XzReader;
use npyz::{NpyFile, WriterBuilder};
use serde_json::{json, Value};
use std::{
    env,
    fs::File,
    io::{BufReader, BufWriter, Cursor, Read, Write},
    path::Path,
    time::Instant,
};
use zip::ZipArchive;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Archive = ZipArchive<Cursor<Vec<u8>>>;
const USAGE: &str =
    "dw MODEL.npz[.lzma] [--device cpu|arc|vulkan|cuda|rocm|vulkan-software] [--threads N] [--cycle v-fcg|v|v-input|k|k-fcg] [--hclose METRES] [--check] [--output HEADS.npy]\ndw --list-vulkan\ndw --probe arc|vulkan|cuda|rocm|vulkan-software";
const MAX_BYTES: u64 = 4 << 30;

fn open(path: &Path) -> Result<Archive> {
    let file = BufReader::new(File::open(path)?);
    let reader: Box<dyn Read> = match path.extension().and_then(|e| e.to_str()) {
        Some("lzma" | "xz") => Box::new(XzReader::new(file, true)),
        _ => Box::new(file),
    };
    let mut raw = Vec::new();
    reader.take(MAX_BYTES + 1).read_to_end(&mut raw)?;
    if raw.len() as u64 > MAX_BYTES {
        return Err("input exceeds 4 GiB".into());
    }
    Ok(ZipArchive::new(Cursor::new(raw))?)
}

fn read<T: npyz::Deserialize>(ar: &mut Archive, key: &str, shape: &[u64]) -> Result<Vec<T>> {
    let member = ar
        .by_name(&format!("{key}.npy"))
        .map_err(|e| format!("{key} - {e}"))?;
    if member.size() > MAX_BYTES {
        return Err("array too large".into());
    }
    let file = NpyFile::new(member)?;
    if file.order() != npyz::Order::C || file.shape() != shape {
        return Err(format!("{key} must be a C-order array of shape {shape:?}").into());
    }
    Ok(file.into_vec::<T>().map_err(|e| format!("{key} - {e}"))?)
}

fn settings(ar: &mut Archive, key: &str) -> Result<Value> {
    let s = read::<String>(ar, key, &[])?;
    let v: Value = serde_json::from_str(&s[0])?;
    if !v.is_object() {
        return Err(format!("expected object in {key}").into());
    }
    Ok(v)
}

struct Schedule {
    rates: Vec<f64>,
    steps: Vec<Storage>,
}

#[derive(Default)]
struct PeriodTotals {
    duration: f64,
    ghb_volume: f64,
    inflow_volume: f64,
    outflow_volume: f64,
}

impl PeriodTotals {
    fn add(&mut self, days: f64, ghb_rate: f64, inflow: f64, outflow: f64) {
        self.duration += days;
        self.ghb_volume += ghb_rate * days;
        self.inflow_volume += inflow * days;
        self.outflow_volume += outflow * days;
    }

    fn means(&self) -> (f64, f64, f64) {
        (
            self.ghb_volume / self.duration,
            self.inflow_volume / self.duration,
            self.outflow_volume / self.duration,
        )
    }
}

fn scalar<T: npyz::Deserialize>(ar: &mut Archive, key: &str) -> Result<T> {
    read(ar, key, &[])?
        .pop()
        .ok_or_else(|| format!("missing {key}").into())
}

fn contains(ar: &Archive, key: &str) -> bool {
    ar.index_for_name(key).is_some()
}

fn check_geometry(geo: &Value, dx: f64, formulation: &str) -> Result<()> {
    for (key, value) in geo.as_object().ok_or("invalid geometry")? {
        let ok = match key.as_str() {
            "nx"
            | "ny"
            | "dx"
            | "solver_type"
            | "diag_preconditioner_backend"
            | "device"
            | "provenance"
            | "description"
            | "metadata" => true,
            "dy" => value.as_f64() == Some(dx),
            "formulation" => value == formulation,
            "use_ghb" => value.is_boolean(),
            _ => false,
        };
        if !ok {
            return Err(format!("unsupported constructor setting {key}={value}").into());
        }
    }
    Ok(())
}

struct Input {
    model: Model,
    controls: Controls,
    schedule: Option<Schedule>,
    ghb: Option<GeneralHead>,
}

fn boundary(
    ar: &mut Archive,
    model: &Model,
    transient: bool,
    enabled: Option<bool>,
) -> Result<Option<GeneralHead>> {
    let shape = model.shape.map(|n| n as u64);
    let mut prefix = None;
    for name in ["gh", "ghb"] {
        if contains(ar, &format!("{name}_mask.npy")) {
            if prefix.replace(name).is_some() {
                return Err("supply only one general-head mask".into());
            }
        } else if ["head", "width", "conductance"]
            .iter()
            .any(|k| contains(ar, &format!("{name}_{k}.npy")))
        {
            return Err(format!("general-head data without {name}_mask").into());
        }
    }
    let mode = if contains(ar, "ghb_conductance_mode.npy") {
        Some(scalar::<String>(ar, "ghb_conductance_mode")?)
    } else {
        None
    };
    let mask = match prefix {
        Some(p) => read::<i32>(ar, &format!("{p}_mask"), &shape)?,
        None => Vec::new(),
    };
    let present = mask.iter().any(|&v| v != 0);
    if enabled.is_some_and(|flag| flag != present)
        || mode.as_deref().is_some_and(|m| (m != "none") != present)
    {
        return Err("conflicting general-head metadata and mask".into());
    }
    if !present {
        return Ok(None);
    }
    let name = prefix.unwrap();
    let stage = read::<f64>(ar, &format!("{name}_head"), &shape)?;
    let mut factor = read::<f64>(ar, &format!("{name}_width"), &shape)?;
    // The transient MF6 producer uses an explicit aquifer thickness.
    // Its saved per-period conductances are comparison output, never input.
    let transient_scale = if transient {
        if mode.as_deref() != Some("mf6_fixed_point") {
            return Err("transient general-head data require mf6_fixed_point".into());
        }
        let alpha = scalar::<f64>(ar, "ghb_alpha")?;
        let thickness = scalar::<f64>(ar, "ghb_aq_thickness")?;
        if !alpha.is_finite() || alpha <= 0. || !thickness.is_finite() || thickness <= 0. {
            return Err("invalid general-head scaling".into());
        }
        Some((alpha, thickness))
    } else {
        if !matches!(mode.as_deref(), None | Some("fixed_point"))
            || [
                "ghb_conductance.npy",
                "gh_conductance.npy",
                "ghb_alpha.npy",
                "ghb_aq_thickness.npy",
            ]
            .iter()
            .any(|key| contains(ar, key))
        {
            return Err("unsupported or ambiguous steady general-head law".into());
        }
        None
    };
    for (i, width) in factor.iter_mut().enumerate() {
        match mask[i] {
            0 => *width = 0.,
            // The steady builder extends its centre-line mask onto a
            // fixed end. Match its MF6 deck, where the fixed head wins.
            1 if !transient && model.fixed[i] == 1 => *width = 0.,
            1 if *width > 0. && width.is_finite() => {
                let (alpha, thickness) =
                    transient_scale.unwrap_or((1., model.top[i] - model.bottom[i]));
                *width = alpha * *width * model.dx / thickness;
                if !width.is_finite() || *width <= 0. {
                    return Err("invalid general-head factor".into());
                }
            }
            _ => return Err("invalid general-head mask or width".into()),
        }
    }
    if !factor.iter().any(|&f| f > 0.) {
        return Err("general-head mask contains no free cells".into());
    }
    Ok(Some(GeneralHead { stage, factor }))
}

fn load(ar: &mut Archive, kind: CycleKind) -> Result<Input> {
    let transient = contains(ar, "recharge_rates.npy");
    let formulation = if transient || contains(ar, "formulation.npy") {
        scalar::<String>(ar, "formulation")?
    } else {
        String::from("unconfined")
    };
    let confined = match formulation.as_str() {
        "confined" => true,
        "unconfined" => false,
        _ => return Err("unknown flow formulation".into()),
    };
    let geo = if transient {
        json!({"ny":scalar::<i32>(ar,"ny")?,"nx":scalar::<i32>(ar,"nx")?,"dx":scalar::<f64>(ar,"dx")?})
    } else {
        settings(ar, "constructor_settings")?
    };
    let shape = [
        geo["ny"].as_u64().ok_or("invalid ny")?,
        geo["nx"].as_u64().ok_or("invalid nx")?,
    ];
    if !matches!(shape[0].checked_mul(shape[1]),Some(n) if n>0 && n<=MAX_BYTES/8) {
        return Err("invalid model shape".into());
    }
    let dx = geo["dx"].as_f64().ok_or("invalid dx")?;
    check_geometry(&geo, dx, &formulation)?;
    if contains(ar, "dy.npy") && scalar::<f64>(ar, "dy")? != dx {
        return Err("only square cells (dx == dy) are supported".into());
    }
    let mut enabled = geo["use_ghb"].as_bool();
    if transient && contains(ar, "constructor_settings.npy") {
        let other = settings(ar, "constructor_settings")?;
        check_geometry(&other, dx, &formulation)?;
        enabled = other["use_ghb"].as_bool();
        if other["dx"].as_f64() != Some(dx) || other["ny"] != geo["ny"] || other["nx"] != geo["nx"]
        {
            return Err("conflicting transient geometry".into());
        }
    }
    if contains(ar, "use_ghb.npy") {
        let flag = scalar::<bool>(ar, "use_ghb")?;
        if enabled.replace(flag).is_some_and(|x| x != flag) {
            return Err("conflicting use_ghb settings".into());
        }
    }
    let mut c = Controls {
        kind,
        ..Controls::input_defaults()
    };
    if confined {
        let profile = Controls::confined();
        c.confined = true;
        c.rel_tol = profile.rel_tol;
        c.abs_tol_min = profile.abs_tol_min;
        c.dh_rms_tol = profile.dh_rms_tol;
    }
    let schedule = if transient {
        let periods = scalar::<i32>(ar, "n_periods")?;
        if periods < 1 || shape[0] * shape[1] > MAX_BYTES / 8 / periods as u64 {
            return Err("invalid transient dimensions".into());
        }
        c.max_outer_iterations = 100;
        c.inner_head_residual_tol_min = 2.5e-6;
        c.inner_head_residual_tol_max = 2e-4;
        let sy = if confined && !contains(ar, "sy.npy") {
            0.
        } else {
            scalar(ar, "sy")?
        };
        let ss = scalar(ar, "ss")?;
        let dt = match scalar::<f64>(ar, "dt_days") {
            Ok(dt) => vec![dt; periods as usize],
            Err(_) => read(ar, "dt_days", &[periods as u64])?,
        };
        if dt.iter().any(|d| !d.is_finite() || *d <= 0.)
            || !dt.iter().sum::<f64>().is_finite()
        {
            return Err("invalid or nonfinite transient period duration".into());
        }
        Some(Schedule {
            rates: read(ar, "recharge_rates", &[periods as u64])?,
            steps: dt.into_iter().map(|dt| Storage { dt, sy, ss }).collect(),
        })
    } else {
        None
    };
    let mut opts = if contains(ar, "solve_settings.npy") {
        settings(ar, "solve_settings")?
    } else {
        json!({})
    };
    let controls = opts.as_object_mut().unwrap();
    macro_rules! parse {
        ($($k:ident),+) => {$(
            if let Some(v)=controls.remove(stringify!($k)) {
                c.$k=serde_json::from_value(v).map_err(|e|format!("{} - {e}",stringify!($k)))?;
            }
        )+};
    }
    parse!(
        max_levels,
        min_coarse_cells,
        max_cycles,
        max_outer_iterations,
        check_every_no,
        nu_pre,
        nu_post,
        nu_coarse,
        rel_tol,
        abs_tol_min,
        dh_rms_tol,
        inner_forcing_eta,
        inner_head_residual_tol_min,
        inner_head_residual_tol_max,
        hclose,
        flow_atol,
        flow_rtol,
        omega,
        omega_min,
        omega_max,
        max_head_change_per_outer_iteration,
        min_saturated_thickness,
        chebyshev_enabled,
        chebyshev_order,
        chebyshev_rejection_factor,
        chebyshev_reset_factor,
        cheby_lambda_min,
        cheby_lambda_max
    );
    // Initial heads are explicit. The residual floor is a diagnostic of
    // the legacy driver, not an independent steady Picard stopping rule.
    for (key, v) in controls {
        let supported = match key.as_str() {
            "formulation" => v == &formulation,
            "unconfined_startup_mode" => v == "confined_pre_solve",
            "smoother" => {
                c.jacobi = v == "jacobi";
                c.jacobi || v == "chebyshev"
            }
            "transmissivity_relaxation_enabled" => v == false,
            "initial_saturated_thickness" | "residual_floor_tol" => true,
            _ => false,
        };
        if !supported {
            return Err(format!("unsupported solve setting {key}={v}").into());
        }
    }
    let model = Model {
        shape: shape.map(|d| d as usize),
        dx,
        active: read(ar, "active", &shape)?,
        fixed: read(ar, "bc_mask", &shape)?,
        values: read(ar, "bc_values", &shape)?,
        conductivity: read(ar, "k_field", &shape)?,
        bottom: read(ar, "bottom", &shape)?,
        top: read(ar, "top", &shape)?,
        recharge: if transient {
            vec![0.; (shape[0] * shape[1]) as usize]
        } else {
            read(ar, "rhs_recharge", &shape)?
        },
        initial_head: read(ar, "initial_head", &shape)?,
    };
    let ghb = boundary(ar, &model, transient, enabled)?;
    Ok(Input {
        model,
        controls: c,
        schedule,
        ghb,
    })
}

fn write_head(path: &Path, shape: &[u64], head: &[f64]) -> Result<()> {
    let mut output = BufWriter::new(File::create_new(path)?);
    let mut array = npyz::WriteOptions::<f64>::new()
        .default_dtype()
        .shape(shape)
        .writer(&mut output)
        .begin_nd()?;
    array.extend(head.iter().copied())?;
    array.finish()?;
    output.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let start = Instant::now();
    let mut args = env::args().skip(1);
    let input = args.next().ok_or(USAGE)?;
    if input == "--help" || input == "-h" {
        println!("{USAGE}\n{}", coupled::USAGE);
        return Ok(());
    }
    if matches!(input.as_str(), "catchment" | "couple" | "transport") {
        return coupled::run(&input, args);
    }
    if input == "--list-vulkan" && args.len() == 0 {
        println!("{}", device::list_vulkan()?);
        return Ok(());
    }
    if input == "--probe" && args.len() == 1 {
        let name = args.next().ok_or(USAGE)?;
        if name == "cpu" {
            return Err("select a GPU runtime to probe".into());
        }
        let session = device::Session::open(&name)?;
        println!(
            "{}",
            json!({"device":name,"gpu":session.report(),"fp64_probe":true})
        );
        return Ok(());
    }
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    let mut check = false;
    let mut output = None;
    let mut device = String::from("cpu");
    let mut profile = String::from("v-fcg");
    let mut hclose = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--device" => device = args.next().ok_or(USAGE)?,
            "--threads" => threads = args.next().ok_or(USAGE)?.parse()?,
            "--hclose" => hclose = Some(args.next().ok_or(USAGE)?.parse::<f64>()?),
            "--cycle" => profile = args.next().ok_or(USAGE)?,
            "--output" => output = Some(args.next().ok_or(USAGE)?),
            "--check" => check = true,
            _ => return Err(USAGE.into()),
        }
    }
    let kind = match profile.as_str() {
        "v" | "v-fcg" | "v-input" => CycleKind::V,
        "k" | "k-fcg" => CycleKind::K,
        _ => return Err(USAGE.into()),
    };
    let mut ar = open(Path::new(&input))?;
    let Input {
        mut model,
        mut controls,
        schedule,
        ghb,
    } = load(&mut ar, kind)?;
    match profile.as_str() {
        "v" => controls.use_cpu_v(schedule.is_some()),
        "v-fcg" => controls.use_cpu_v_fcg(),
        "k-fcg" => controls.fcg = true,
        _ => {}
    }
    if let Some(tol) = hclose {
        controls.hclose = tol;
    }
    let ghb_cells = ghb
        .as_ref()
        .map_or(0, |b| b.factor.iter().filter(|&&f| f > 0.).count());
    let mut shape = model.shape.map(|d| d as u64).to_vec();
    if let Some(s) = &schedule {
        shape.insert(0, s.rates.len() as u64);
    }
    let load_s = start.elapsed().as_secs_f64();
    let t = Instant::now();
    let pool = dw_core::worker_pool(threads)?;
    let mut session = device::Session::open(&device)?;
    let init_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let keep_heads = check || output.is_some();
    let mut head = Vec::new();
    let mut cell_residual = 0_f64;
    let mut cell_ratio = 0_f64;
    let mut component_ratio = 0_f64;
    let mut budget_ratio = 0_f64;
    let mut diagnostics = Vec::new();
    let mut band_solves = 0;
    let mut totals = PeriodTotals::default();
    let (mut cycles, mut outer, mut max_change, mut max_residual, mut rms) =
        (0, 0, 0_f64, 0_f64, 0_f64);
    let mut worst = 0_f64;
    let periods = schedule.as_ref().map_or(1, |s| s.rates.len());
    for p in 0..periods {
        let storage = schedule.as_ref().map(|s| {
            model.recharge.fill(s.rates[p]);
            s.steps[p]
        });
        let sol = pool
            .install(|| {
                model.solve_on(
                    &controls,
                    Conditions {
                        storage,
                        ghb: ghb.as_ref(),
                    },
                    session.backend(),
                )
            })
            .map_err(|e| format!("period {} - {e}", p + 1))?;
        cycles += sol.cycles;
        band_solves += sol.band_solves;
        outer += sol.outer_iterations;
        max_change = max_change.max(sol.max_change);
        let b = sol.balance;
        totals.add(
            storage.map_or(1., |s| s.dt),
            b.ghb_rate,
            b.inflow,
            b.outflow,
        );
        rms = rms.max(b.residual_rms);
        cell_residual = cell_residual.max(b.max_cell_residual);
        cell_ratio = cell_ratio.max(b.max_cell_ratio);
        component_ratio = component_ratio.max(b.max_component_ratio);
        budget_ratio = budget_ratio.max(b.budget_ratio);
        max_residual = max_residual.max(b.max_head_residual);
        let discrepancy = imbalance(b.inflow, b.outflow);
        worst = worst.max(discrepancy.abs());
        if schedule.is_some() {
            diagnostics.push(
                json!({"period":p+1,"outer":sol.outer_iterations,"cycles":sol.cycles,
                "ghb_rate":b.ghb_rate,"sy_rate":b.sy_rate,"ss_rate":b.ss_rate,"inflow":b.inflow,"outflow":b.outflow,
                "max_cell_residual":b.max_cell_residual,"max_cell_ratio":b.max_cell_ratio,
                "max_component_ratio":b.max_component_ratio,"budget_ratio":b.budget_ratio,
                "budget_discrepancy_pct":discrepancy,"max_head_residual":b.max_head_residual}),
            );
            if keep_heads {
                head.extend_from_slice(&sol.head);
            }
            model.initial_head = sol.head;
        } else {
            head = sol.head;
        }
    }
    let solve_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let mut error = None;
    if check {
        let reference = read::<f64>(
            &mut ar,
            if schedule.is_some() {
                "heads_per_period"
            } else {
                "heads"
            },
            &shape,
        )?;
        let mut max = 0_f64;
        for (i, h) in reference.iter().enumerate() {
            if model.active[i % model.active.len()] != 0 {
                if !valid_head(*h) {
                    return Err(format!("invalid active reference head at {i}").into());
                }
                let delta = (head[i] - h).abs();
                if !delta.is_finite() || delta > 1e-3 {
                    return Err(format!("head check failed at {i}, error {delta:e} m").into());
                }
                max = max.max(delta);
            }
        }
        error = Some(max);
    }
    let check_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    if let Some(file) = output {
        write_head(Path::new(&file), &shape, &head)?;
    }
    let (mean_ghb_rate, mean_inflow, mean_outflow) = totals.means();
    println!(
        "{}",
        json!({
            "device":device, "gpu":session.report(), "init_s":init_s,
            "formulation":if controls.confined {"confined"} else {"unconfined"},
            "shape":shape, "threads":threads,"profile":profile,"hclose":controls.hclose,"load_s":load_s,
            "solve_s":solve_s,"check_s":check_s,"write_s":t.elapsed().as_secs_f64(),"total_s":start.elapsed().as_secs_f64(),
            "outer_iterations":outer,"cycles":cycles,"band_solves":band_solves,
            "max_change":max_change,"max_head_error":error,
            "ghb_cells":ghb_cells, "mean_ghb_rate":mean_ghb_rate,
            "mean_inflow":mean_inflow,"mean_outflow":mean_outflow,
            "budget_discrepancy_pct":imbalance(totals.inflow_volume,totals.outflow_volume),"worst_abs_discrepancy_pct":worst,"max_residual_rms":rms,
            "flow_atol":controls.flow_atol,"flow_rtol":controls.flow_rtol,
            "max_cell_residual":cell_residual, "max_cell_ratio":cell_ratio,
            "max_component_ratio":component_ratio,"max_budget_ratio":budget_ratio,
            "max_head_residual":max_residual, "periods":diagnostics
        })
    );
    Ok(())
}

fn imbalance(a: f64, b: f64) -> f64 {
    if a + b == 0. {
        0.
    } else {
        200. * (a - b) / (a + b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conflicting_physics_must_not_be_ignored() {
        assert!(
            check_geometry(&json!({"dy":2., "provenance":"fixture"}), 2., "unconfined").is_ok()
        );
        for spec in [
            json!({"dy":3.}),
            json!({"use_ghb":"yes"}),
            json!({"formulation":"confined"}),
            json!({"nz":2}),
        ] {
            assert!(check_geometry(&spec, 2., "unconfined").is_err());
        }
    }

    #[test]
    fn general_head_inputs_cannot_be_disabled_or_partly_omitted() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../benchmark_results/rust_cpu/review/gh_mask.npz");
        let mut original = open(&path).unwrap();
        let model = load(&mut original, CycleKind::V).unwrap().model;
        assert!(boundary(&mut original, &model, false, Some(false)).is_err());
        assert!(boundary(&mut original, &model, true, Some(true)).is_err());
        for omitted in ["gh_mask.npy", "gh_head.npy", "gh_width.npy"] {
            let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
            for i in 0..original.len() {
                let file = original.by_index(i).unwrap();
                if file.name().unwrap() != omitted {
                    writer.raw_copy_file(file).unwrap();
                }
            }
            let mut incomplete = Archive::new(writer.finish().unwrap()).unwrap();
            assert!(load(&mut incomplete, CycleKind::V).is_err(), "{omitted}");
        }
    }

    #[test]
    fn period_means_use_integrated_volumes() {
        let mut totals = PeriodTotals::default();
        totals.add(1., 0.01, 0.01, 0.);
        totals.add(9., 0.00000552485, 0.00000552485, 0.);
        let (ghb, inflow, outflow) = totals.means();
        assert!((ghb - 0.001004972365).abs() < 1e-13);
        assert!((inflow - 0.001004972365).abs() < 1e-13);
        assert_eq!(outflow, 0.);
        assert_eq!(totals.duration, 10.);
        assert!((totals.inflow_volume - 0.01004972365).abs() < 1e-13);
    }
}
