use std::collections::HashMap;

use num_complex::Complex64;
use rustpower::kron_ecs::SimResult;
use serde::Deserialize;

#[derive(Deserialize)]
pub struct PpBusRef {
    pub vm_pu: f64,
    pub va_deg: f64,
}

pub fn max_diff_against_pp(
    v_map: &HashMap<i64, Complex64>,
    pp_ref: &HashMap<String, PpBusRef>,
) -> f64 {
    let mut max_err = 0.0_f64;
    for (bid_str, r) in pp_ref {
        let bid: i64 = bid_str.parse().unwrap();
        let v_ours = v_map[&bid];
        let v_pp = Complex64::from_polar(r.vm_pu, r.va_deg.to_radians());
        max_err = max_err.max((v_ours - v_pp).norm());
    }
    max_err
}

pub fn collect_recursive_voltages(res: &SimResult) -> HashMap<i64, Complex64> {
    let mut map = HashMap::new();
    for b in &res.buses {
        map.insert(b.bus, b.v_pu);
    }
    for (_, sub) in &res.subgrids {
        for b in &sub.buses {
            map.insert(b.bus, b.v_pu);
        }
    }
    map
}
