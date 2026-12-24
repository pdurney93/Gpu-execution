// SPDX-License-Identifier: AGPL-3.0-only
//! A struct element read from a record array must bind to a matching struct helper parameter.
use std::fs;
use warp_import::{audit_with_sum_order, SumOrder};

#[test]
fn record_array_row_passes_to_typed_struct_helper() {
    let source = r#"
import warp as wp

@wp.struct
class Pump:
    capacity: wp.float64
    inlet: int

@wp.struct
class Gate:
    capacity: wp.float64
    inlet: int

@wp.func
def rate_of(p: Pump, scale: wp.float64):
    return p.capacity * scale

@wp.kernel
def pump_rate(pumps: wp.array(dtype=Pump), out: wp.array(dtype=wp.float64), scale: wp.float64):
    i = wp.tid()
    p = pumps[i]
    out[i] = rate_of(p, scale)

@wp.kernel
def gate_rate(pumps: wp.array(dtype=Pump), gates: wp.array(dtype=Gate), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    p = gates[i]
    out[i] = rate_of(p, p.capacity)
"#;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("rows.py");
    fs::write(&file, source).unwrap();
    let audit =
        audit_with_sum_order(&file, source, Some("f64"), None, None, Some("1"), SumOrder::Tree).unwrap();
    let ok = audit
        .findings
        .iter()
        .find(|f| f.name == "pump_rate")
        .unwrap()
        .result
        .as_ref()
        .unwrap();
    assert!(ok.checked);
    let bad = &audit
        .findings
        .iter()
        .find(|f| f.name == "gate_rate")
        .unwrap()
        .result;
    assert!(bad.is_err());
}
