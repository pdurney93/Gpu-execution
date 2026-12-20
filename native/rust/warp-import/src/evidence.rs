// SPDX-License-Identifier: AGPL-3.0-only
//! Join trusted numerical comparisons to exactly the revision, dispatch
//! path, specialization and backend that produced them.
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};
use warp_import::Result;

fn read(path: &Path) -> Result<Value> {
    let contents = fs::read(path).map_err(error)?;
    serde_json::from_slice(&contents).map_err(error)
}
fn error(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn field<'a>(data: &'a Value, key: &str) -> Result<&'a str> {
    match data[key].as_str() {
        Some(value) if !value.is_empty() => Ok(value),
        _ => Err(format!("missing or invalid {key}")),
    }
}
fn revision(data: &Value, key: &str) -> Result<()> {
    let id = field(data, key)?;
    if !matches!(id.len(), 40 | 64) || !id.as_bytes().iter().all(u8::is_ascii_hexdigit) {
        return Err(format!("evidence needs a clean versioned {key}"));
    }
    Ok(())
}
fn check_run(inv: &Value, trace: &Value, device: &str) -> Result<()> {
    if trace
        .get("cpu_reference_sums")
        .is_some_and(|flag| flag != false)
    {
        return Err("input-order CPU reference sums cannot certify production execution".into());
    }
    if trace["schema"] != 3 || trace["completed"] != true || trace["device"] != device {
        return Err("expected a completed schema 3 launch on the reported device".into());
    }
    for key in ["engine_commit", "source_commit"] {
        revision(inv, key)?;
        if trace[key] != inv[key] {
            return Err(format!("stale or unversioned {key}"));
        }
    }
    let backend = field(trace, "backend")?;
    if warp_import::build_backend(device)? != backend
        || trace["software"] != (device == "vulkan-software")
    {
        return Err("backend and adapter selector disagree".into());
    }
    field(trace, "adapter")?;
    if backend == "vulkan" {
        field(trace, "driver")?;
    }
    if !matches!(trace["launches"].as_u64(),Some(n) if n>0) {
        return Err("expected a nonempty dispatch".into());
    }
    Ok(())
}
fn combine(state: &mut Value, passed: Option<bool>) {
    if let Some(result) = passed {
        *state = json!(result && state.as_bool() != Some(false));
    }
}
fn attach(inv: &mut Value, report: &Value) -> Result<usize> {
    let package = field(inv, "package")?.to_owned();
    let device = field(report, "device")?;
    let scenario = field(report, "scenario")?;
    let scope = field(report, "scope")?;
    let level = field(report, "level")?;
    let rows = report["trace"].as_array().ok_or("missing launch trace")?;
    if !matches!(level, "kernel" | "sequence" | "model") || (level == "kernel" && rows.len() != 1) {
        return Err("expected model, sequence or an isolated kernel comparison".into());
    }
    let outcome = match report.get("validated") {
        Some(Value::Null) => None,
        Some(Value::Bool(v)) => Some(*v),
        _ => return Err("expected a boolean or null validation result".into()),
    };
    let mut matched = 0;
    for trace in rows {
        let module = field(trace, "module")?;
        let Some(relative) = module.strip_prefix(&format!("{package}.")) else {
            continue;
        };
        check_run(inv, trace, device)?;
        let file = format!("{}.py", relative.replace('.', "/"));
        let name = field(trace, "name")?;
        let stamp = field(trace, "translation_id")?;
        let mode = field(trace, "execution_mode")?;
        let variant = field(trace, "specialization")?;
        let precision = field(trace, "precision")?;
        let definitions = inv["definitions"]
            .as_array_mut()
            .ok_or("missing definitions")?;
        let mut found = None;
        for (i, def) in definitions.iter().enumerate() {
            if def["file"] == file
                && def["name"] == name
                && def["translation_id"] == stamp
                && def["status"]["translated"] == true
                && found.replace(i).is_some()
            {
                return Err(format!("ambiguous definition {module}.{name}"));
            }
        }
        let Some(i) = found else {
            return Err(format!("unknown or stale translation {module}.{name}"));
        };
        let def = &mut definitions[i];
        if def["execution_mode"] != mode
            || def["variants"][variant] != precision
            || def["requires_empty"] != trace["requires_empty"]
        {
            return Err(format!("incompatible specialization for {module}.{name}"));
        }
        let status = &mut def["status"];
        status["dispatched"] = json!(true);
        status["executed"] = json!(true);
        if trace["backend"] == "vulkan" {
            status["shader_created"] = json!(true);
        }
        combine(&mut status[format!("{level}_validated")], outcome);
        combine(&mut status["comparison_passed"], outcome);
        status["validated"] = if status["comparison_passed"] == false {
            json!(false)
        } else {
            status["kernel_validated"].clone()
        };
        if status["runs"].is_null() {
            status["runs"] = json!([]);
        }
        let mut run = trace.clone();
        run["scenario"] = json!(scenario);
        run["scope"] = json!(scope);
        run["level"] = json!(level);
        run["validated"] = json!(outcome);
        run["outcome"] = json!(match outcome {
            Some(true) => "passed",
            Some(false) => "failed",
            None => "unmeasured",
        });
        if let Some(reason) = report.get("failure") {
            run["failure"] = reason.clone();
        }
        status["runs"]
            .as_array_mut()
            .ok_or("invalid runs")?
            .push(run);
        matched += 1;
    }
    Ok(matched)
}

// One failed observation wins over any successes, independent of file
// order. Report each specialization on each target independently too.
#[derive(Default)]
struct Group {
    identity: Value,
    kernels: BTreeSet<usize>,
    launches: u64,
    passed: usize,
    failed: usize,
    unmeasured: usize,
}
impl Group {
    fn finish(mut self) -> Value {
        self.identity["kernels"] = json!(self.kernels.len());
        self.identity["launches"] = json!(self.launches);
        self.identity["passed_records"] = json!(self.passed);
        self.identity["failed_records"] = json!(self.failed);
        self.identity["unmeasured_records"] = json!(self.unmeasured);
        self.identity
    }
}

fn summarize(inv: &mut Value) -> Result<()> {
    let defs = inv["definitions"]
        .as_array()
        .ok_or("expected definitions")?;
    let mut totals = BTreeMap::new();
    let mut groups: BTreeMap<String, Group> = BTreeMap::new();
    for (i, d) in defs.iter().enumerate() {
        let status = &d["status"];
        for key in [
            "shader_created",
            "dispatched",
            "executed",
            "validated",
            "kernel_validated",
            "sequence_validated",
            "model_validated",
            "comparison_passed",
        ] {
            *totals.entry(key).or_insert(0) += usize::from(status[key] == true);
        }
        *totals.entry("comparison_failed").or_insert(0) +=
            usize::from(status["comparison_passed"] == false);
        if let Some(records) = status["runs"].as_array() {
            for record in records {
                let mut identity = json!({});
                for key in [
                    "backend",
                    "device",
                    "adapter",
                    "driver",
                    "software",
                    "specialization",
                    "precision",
                    "execution_mode",
                    "level",
                    "scenario",
                ] {
                    identity[key] = record[key].clone();
                }
                let group = groups.entry(identity.to_string()).or_default();
                group.identity = identity;
                group.kernels.insert(i);
                group.launches = group
                    .launches
                    .checked_add(
                        record["launches"]
                            .as_u64()
                            .ok_or("missing dispatch count")?,
                    )
                    .ok_or("dispatch count overflow")?;
                match record["validated"].as_bool() {
                    Some(true) => group.passed += 1,
                    Some(false) => group.failed += 1,
                    None => group.unmeasured += 1,
                }
            }
        }
    }
    for (key, count) in totals {
        inv["summary"][key] = json!(count);
    }
    let rows: Vec<_> = groups.into_values().map(Group::finish).collect();
    inv["results_by_target"] = json!(rows);
    inv["validation_scope"]=json!("Validated counts isolated kernel comparisons without any failed observations. Sequence and model totals count participating kernels by scope. A failed run remains visible even when a different scenario passed.");
    Ok(())
}
pub fn run(input: &Path, out: &Path, runs: &[String]) -> Result<()> {
    let mut inv = read(input)?;
    if inv["schema"] != 3 || !inv["summary"]["executed"].is_null() {
        return Err("expected a fresh schema 3 inventory".into());
    }
    let mut count = 0;
    for path in runs {
        count += attach(&mut inv, &read(Path::new(path))?)?;
    }
    if count == 0 {
        return Err("no launch records matched this package".into());
    }
    summarize(&mut inv)?;
    let file = fs::File::create_new(out).map_err(error)?;
    serde_json::to_writer_pretty(file, &inv).map_err(error)?;
    println!("{}", inv["summary"]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const HEAD: &str = "1111111111111111111111111111111111111111";
    const SRC: &str = "2222222222222222222222222222222222222222";
    fn inventory() -> Value {
        json!({"schema":3,"engine_commit":HEAD,"source_commit":SRC,"package":"demo","definitions":[{"file":"src/k.py","name":"add","translation_id":"v1","status":{"translated":true},"execution_mode":"standard","variants":{"fp32":"mixed","fp64":"fp64"}}]})
    }
    fn record(device: &str, level: &str, ok: Option<bool>) -> Value {
        let cpu = device == "cpu";
        json!({"scenario":"test","device":device,"validated":ok,"scope":"field","level":level,"trace":[
            {"module":"demo.src.k","name":"add","translation_id":"v1","launches":2,
            "engine_commit":HEAD,"source_commit":SRC,"schema":3,"completed":true,"backend":if cpu{"cpu"}else{"vulkan"},"device":device,
            "execution_mode":"standard","precision":"mixed","specialization":"fp32","software":!cpu,"adapter":if cpu{"cpu"}else{"llvmpipe"},"driver":if cpu{""}else{"Mesa"}}]})
    }
    #[test]
    fn cpu_success_does_not_hide_shader_failure() {
        for reverse in [true, false] {
            let mut inv = inventory();
            let mut reports = [
                record("cpu", "kernel", Some(true)),
                record("vulkan-software", "kernel", Some(false)),
            ];
            if reverse {
                reports.reverse();
            }
            for r in reports {
                attach(&mut inv, &r).unwrap();
            }
            summarize(&mut inv).unwrap();
            assert_eq!(inv["definitions"][0]["status"]["validated"], false);
            assert_eq!(inv["summary"]["validated"], 0);
            assert_eq!(inv["summary"]["comparison_failed"], 1);
            assert_eq!(inv["summary"]["shader_created"], 1);
            assert_eq!(inv["results_by_target"].as_array().unwrap().len(), 2);
        }
    }
    #[test]
    fn model_validation_does_not_certify_an_isolated_kernel() {
        let mut inv = inventory();
        attach(&mut inv, &record("cpu", "model", Some(true))).unwrap();
        attach(&mut inv, &record("cpu", "kernel", None)).unwrap();
        summarize(&mut inv).unwrap();
        assert!(inv["definitions"][0]["status"]["validated"].is_null());
        assert!(inv["definitions"][0]["status"]["shader_created"].is_null());
        assert_eq!(inv["summary"]["model_validated"], 1);
        assert_eq!(inv["summary"]["validated"], 0);
    }
    #[test]
    fn reject_stale_ambiguous_or_unexecuted_evidence() {
        for (field, bad) in [
            ("engine_commit", json!(SRC)),
            ("source_commit", json!(HEAD)),
            ("precision", json!("fp64")),
            ("specialization", json!("fp64")),
            ("backend", json!("vulkan")),
            ("completed", json!(false)),
            ("launches", json!(0)),
            ("translation_id", json!("v2")),
            ("execution_mode", json!("ordered")),
            ("cpu_reference_sums", json!(true)),
        ] {
            let mut log = record("cpu", "kernel", Some(true));
            log["trace"][0][field] = bad;
            assert!(attach(&mut inventory(), &log).is_err(), "{field}");
        }
        let mut inv = inventory();
        let extra = inv["definitions"][0].clone();
        inv["definitions"].as_array_mut().unwrap().push(extra);
        assert!(attach(&mut inv, &record("cpu", "kernel", Some(true))).is_err());
    }
}
