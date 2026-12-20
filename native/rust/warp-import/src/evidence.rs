// SPDX-License-Identifier: AGPL-3.0-only
//! Join trusted differential test records to an inventory. Matching a name
//! alone is insufficient when projects share modules or overloads.
use serde_json::{json, Value};
use std::{fs, path::Path};
use warp_import::Result;

fn read(path: &Path) -> Result<Value> {
    let bytes = fs::read(path).map_err(error)?;
    serde_json::from_slice(&bytes).map_err(error)
}
fn error(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn field<'a>(data: &'a Value, key: &str) -> Result<&'a str> {
    match data[key].as_str() {
        Some(v) if !v.is_empty() => Ok(v),
        _ => Err(format!("missing or invalid {key}")),
    }
}
fn attach(inv: &mut Value, report: &Value) -> Result<usize> {
    let package = field(inv, "package")?.to_string();
    let device = field(report, "device")?;
    let scenario = field(report, "scenario")?;
    let passed = report["validated"]
        .as_bool()
        .ok_or("missing validation outcome")?;
    let scope = field(report, "scope")?;
    let mut matched = 0;
    let definitions = inv["definitions"]
        .as_array_mut()
        .ok_or("missing definitions")?;
    for trace in report["trace"].as_array().ok_or("missing launch trace")? {
        let module = field(trace, "module")?;
        let Some(relative) = module.strip_prefix(&format!("{package}.")) else {
            continue;
        };
        let file = format!("{}.py", relative.replace('.', "/"));
        let name = field(trace, "name")?;
        let stamp = field(trace, "translation_id")?;
        let calls = trace["launches"].as_u64().ok_or("invalid launch count")?;
        if calls == 0 {
            return Err(format!("empty execution record for {module}.{name}"));
        }
        let mut index = None;
        for (i, def) in definitions.iter().enumerate() {
            if def["file"] == file
                && def["name"] == name
                && def["translation_id"] == stamp
                && def["status"]["translated"] == true
                && index.replace(i).is_some()
            {
                return Err(format!("ambiguous definition {module}.{name}"));
            }
        }
        let Some(i) = index else {
            return Err(format!("unknown or stale translation {module}.{name}"));
        };
        let status = &mut definitions[i]["status"];
        status["executed"] = json!(true);
        if passed {
            status["validated"] = json!(true);
        }
        if status["runs"].is_null() {
            status["runs"] = json!([]);
        }
        status["runs"].as_array_mut().ok_or("invalid runs")?.push(json!({
            "device":device,"scenario":scenario,"scope":scope,"launches":calls,"validated":passed
        }));
        matched += 1;
    }
    Ok(matched)
}
pub fn run(input: &Path, out: &Path, runs: &[String]) -> Result<()> {
    let mut inv = read(input)?;
    if inv["schema"] != 2 || !inv["summary"]["executed"].is_null() {
        return Err("expected a fresh schema 2 inventory".into());
    }
    let mut count = 0;
    for path in runs {
        count += attach(&mut inv, &read(Path::new(path))?)?;
    }
    if count == 0 {
        return Err("no launch records matched this package".into());
    }
    let mut executed = 0;
    let mut validated = 0;
    for def in inv["definitions"].as_array().unwrap() {
        executed += usize::from(def["status"]["executed"] == true);
        validated += usize::from(def["status"]["validated"] == true);
    }
    inv["summary"]["executed"] = json!(executed);
    inv["summary"]["validated"] = json!(validated);
    inv["validation_scope"]=json!("Observed in a passing comparison at the scope of the listed run. Not necessarily tested in isolation.");
    let file = fs::File::create_new(out).map_err(error)?;
    serde_json::to_writer_pretty(file, &inv).map_err(error)?;
    println!("{}", inv["summary"]);
    Ok(())
}

#[test]
fn requires_a_matching_translation_and_an_actual_launch() {
    let mut inv = json!({"package":"demo","definitions":[{"file":"src/k.py","name":"add","translation_id":"v1","status":{"translated":true}}]});
    let mut log = json!({"scenario":"case","device":"cpu","validated":false,"scope":"field","trace":[
        {"module":"demo.src.k","name":"add","translation_id":"v2","launches":1}
    ]});
    assert!(attach(&mut inv, &log).is_err());
    log["trace"][0]["translation_id"] = json!("v1");
    log["trace"][0]["launches"] = json!(0);
    assert!(attach(&mut inv, &log).is_err());
    log["trace"][0]["launches"] = json!(2);
    assert_eq!(attach(&mut inv, &log).unwrap(), 1);
    assert!(inv["definitions"][0]["status"]["validated"].is_null());
    log["validated"] = json!(true);
    assert_eq!(attach(&mut inv, &log).unwrap(), 1);
    assert_eq!(inv["definitions"][0]["status"]["validated"], true);
}
