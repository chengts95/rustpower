use crate::io::pandapower::{
    Bus, BusGeodata, ExtGrid, Gen, Impedance, Line, Load, Network, SGen, Shunt, Switch, SwitchType,
    Transformer,
};
use pyo3::prelude::*;

#[pymethods]
impl Network {
    #[new]
    #[pyo3(signature = (f_hz=50.0, sn_mva=100.0))]
    fn py_new(f_hz: f64, sn_mva: f64) -> Self {
        Self {
            f_hz,
            sn_mva,
            ..Default::default()
        }
    }

    /// Load the network from a pandapower net object.
    pub fn from_pp_net(&mut self, net: Bound<'_, PyAny>) -> PyResult<()> {
        let py = net.py();
        let bus_df = net.getattr("bus")?;
        self.bus = self.extract_buses(py, bus_df)?;

        if let Ok(df) = net.getattr("line") {
            self.line = Some(self.extract_lines(py, df)?);
        }
        if let Ok(df) = net.getattr("impedance") {
            let imps = self.extract_impedances(py, df)?;
            if !imps.is_empty() {
                self.impedance = Some(imps);
            }
        }
        if let Ok(df) = net.getattr("trafo") {
            self.trafo = Some(self.extract_trafos(py, df)?);
        }
        if let Ok(df) = net.getattr("load") {
            self.load = Some(self.extract_loads(py, df)?);
        }
        if let Ok(df) = net.getattr("gen") {
            self.r#gen = Some(self.extract_gens(py, df)?);
        }
        if let Ok(df) = net.getattr("ext_grid") {
            self.ext_grid = Some(self.extract_ext_grids(py, df)?);
        }
        if let Ok(df) = net.getattr("shunt") {
            self.shunt = Some(self.extract_shunts(py, df)?);
        }
        if let Ok(df) = net.getattr("sgen") {
            self.sgen = Some(self.extract_sgens(py, df)?);
        }
        if let Ok(df) = net.getattr("switch") {
            self.switch = Some(self.extract_switches(py, df)?);
        }
        if let Ok(df) = net.getattr("bus_geodata") {
            self.bus_geodata = Some(self.extract_bus_geodata(&df)?);
        }

        if let Ok(f_hz) = net.getattr("f_hz") {
            self.f_hz = f_hz.extract()?;
        }
        if let Ok(sn_mva) = net.getattr("sn_mva") {
            self.sn_mva = sn_mva.extract()?;
        }

        // Switch.element refers to a line table label, not a row position.
        let lines: std::collections::HashMap<_, _> = self
            .line
            .as_deref()
            .unwrap_or_default()
            .iter()
            .enumerate()
            .map(|(row, line)| (line.index.unwrap_or(row as i64), line))
            .collect();
        for switch in self.switch.as_deref().unwrap_or_default() {
            if switch.et != SwitchType::SwitchBusLine {
                continue;
            }
            let line = lines.get(&switch.element).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "Line switch references missing line {}",
                    switch.element
                ))
            })?;
            if switch.bus != line.from_bus && switch.bus != line.to_bus {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Line switch bus {} is not an endpoint of line {}",
                    switch.bus, switch.element
                )));
            }
        }
        Ok(())
    }
}

impl Network {
    fn get_int_vec(df: &Bound<'_, PyAny>, col: &str) -> PyResult<Vec<i64>> {
        df.getattr(col)?
            .call_method1("fillna", (0,))?
            .call_method1("astype", ("int64",))?
            .call_method0("tolist")?
            .extract()
    }

    fn get_opt_int_vec(
        py: Python<'_>,
        df: &Bound<'_, PyAny>,
        col: &str,
    ) -> PyResult<Vec<Option<i64>>> {
        let numpy = py.import("numpy")?;
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item(numpy.getattr("nan")?, py.None())?;
        df.getattr(col)?
            .call_method1("replace", (dict,))?
            .call_method0("tolist")?
            .extract()
    }

    fn get_int32_vec(df: &Bound<'_, PyAny>, col: &str) -> PyResult<Vec<i32>> {
        df.getattr(col)?
            .call_method1("fillna", (0,))?
            .call_method1("astype", ("int32",))?
            .call_method0("tolist")?
            .extract()
    }

    fn get_float_vec(df: &Bound<'_, PyAny>, col: &str) -> PyResult<Vec<f64>> {
        df.getattr(col)?
            .call_method1("fillna", (0.0,))?
            .call_method1("astype", ("float64",))?
            .call_method0("tolist")?
            .extract()
    }

    fn get_opt_float_vec(
        py: Python<'_>,
        df: &Bound<'_, PyAny>,
        col: &str,
    ) -> PyResult<Vec<Option<f64>>> {
        let numpy = py.import("numpy")?;
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item(numpy.getattr("nan")?, py.None())?;
        df.getattr(col)?
            .call_method1("replace", (dict,))?
            .call_method0("tolist")?
            .extract()
    }

    fn get_bool_vec(df: &Bound<'_, PyAny>, col: &str) -> PyResult<Vec<bool>> {
        df.getattr(col)?
            .call_method1("fillna", (false,))?
            .call_method1("astype", ("bool",))?
            .call_method0("tolist")?
            .extract()
    }

    fn get_opt_str_vec(
        py: Python<'_>,
        df: &Bound<'_, PyAny>,
        col: &str,
    ) -> PyResult<Vec<Option<String>>> {
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("nan", py.None())?;
        dict.set_item("None", py.None())?;
        df.getattr(col)?
            .call_method1("astype", ("str",))?
            .call_method1("replace", (dict,))?
            .call_method0("tolist")?
            .extract()
    }

    fn extract_buses(&self, py: Python<'_>, df: Bound<'_, PyAny>) -> PyResult<Vec<Bus>> {
        let index = Self::get_int_vec(&df, "index")?;
        let vn_kv = Self::get_float_vec(&df, "vn_kv")?;
        let in_service = Self::get_bool_vec(&df, "in_service")?;
        let names = if df.hasattr("name")? {
            Self::get_opt_str_vec(py, &df, "name")?
        } else {
            vec![None; index.len()]
        };
        let types = if df.hasattr("type")? {
            Self::get_opt_str_vec(py, &df, "type")?
        } else {
            vec![None; index.len()]
        };

        let zones: Vec<Option<String>> = if df.hasattr("zone")? {
            let values = df.getattr("zone")?;
            // Normalize pandas numeric/object/string dtypes without losing literal
            // labels such as "nan" or "None". Only actual missing values stay None.
            values
                .call_method1("astype", ("str",))?
                .call_method1("where", (values.call_method0("notna")?, py.None()))?
                .call_method0("tolist")?
                .extract()?
        } else {
            vec![None; index.len()]
        };

        let min_vm = if df.hasattr("min_vm_pu")? {
            Self::get_opt_float_vec(py, &df, "min_vm_pu")?
        } else {
            vec![None; index.len()]
        };
        let max_vm = if df.hasattr("max_vm_pu")? {
            Self::get_opt_float_vec(py, &df, "max_vm_pu")?
        } else {
            vec![None; index.len()]
        };
        let geos = if df.hasattr("geo")? {
            Self::get_opt_str_vec(py, &df, "geo")?
        } else {
            vec![None; index.len()]
        };

        Ok((0..index.len())
            .map(|i| Bus {
                index: index[i],
                vn_kv: vn_kv[i],
                in_service: in_service[i],
                name: names[i].clone(),
                r#type: types[i].clone(),
                zone: zones[i].clone(),
                min_vm_pu: min_vm[i],
                max_vm_pu: max_vm[i],
                geo: geos[i].clone(),
            })
            .collect())
    }

    fn extract_bus_geodata(&self, df: &Bound<'_, PyAny>) -> PyResult<Vec<BusGeodata>> {
        if !df.hasattr("x")? || !df.hasattr("y")? {
            return Ok(Vec::new());
        }
        let index = Self::get_int_vec(df, "index")?;
        let xs = Self::get_float_vec(df, "x")?;
        let ys = Self::get_float_vec(df, "y")?;
        Ok((0..index.len())
            .filter_map(|i| {
                let (x, y) = (xs[i], ys[i]);
                (x.is_finite() && y.is_finite()).then_some(BusGeodata {
                    index: Some(index[i]),
                    x,
                    y,
                })
            })
            .collect())
    }

    fn extract_lines(&self, py: Python<'_>, df: Bound<'_, PyAny>) -> PyResult<Vec<Line>> {
        let index = Self::get_int_vec(&df, "index")?;
        let from_bus = Self::get_int_vec(&df, "from_bus")?;
        let to_bus = Self::get_int_vec(&df, "to_bus")?;
        let length_km = Self::get_float_vec(&df, "length_km")?;
        let r_ohm = Self::get_float_vec(&df, "r_ohm_per_km")?;
        let x_ohm = Self::get_float_vec(&df, "x_ohm_per_km")?;
        let c_nf = Self::get_float_vec(&df, "c_nf_per_km")?;
        let g_us = Self::get_float_vec(&df, "g_us_per_km")?;
        let in_service = Self::get_bool_vec(&df, "in_service")?;
        let parallel =
            Self::get_int32_vec(&df, "parallel").unwrap_or_else(|_| vec![1; from_bus.len()]);
        let max_i_ka = if df.hasattr("max_i_ka")? {
            Self::get_opt_float_vec(py, &df, "max_i_ka")?
        } else {
            vec![None; from_bus.len()]
        };
        let names = if df.hasattr("name")? {
            Self::get_opt_str_vec(py, &df, "name")?
        } else {
            vec![None; from_bus.len()]
        };

        Ok((0..from_bus.len())
            .map(|i| Line {
                index: Some(index[i]),
                from_bus: from_bus[i],
                to_bus: to_bus[i],
                length_km: length_km[i],
                r_ohm_per_km: r_ohm[i],
                x_ohm_per_km: x_ohm[i],
                c_nf_per_km: c_nf[i],
                g_us_per_km: g_us[i],
                in_service: in_service[i],
                parallel: parallel[i],
                name: names[i].clone(),
                df: 1.0,
                max_i_ka: max_i_ka[i],
                max_loading_percent: None,
                type_: None,
                std_type: None,
            })
            .collect())
    }

    fn extract_trafos(&self, py: Python<'_>, df: Bound<'_, PyAny>) -> PyResult<Vec<Transformer>> {
        let indices: Vec<i64> = df.getattr("index")?.call_method0("tolist")?.extract()?;
        let hv_bus = Self::get_int_vec(&df, "hv_bus")?;
        let lv_bus = Self::get_int_vec(&df, "lv_bus")?;
        let sn_mva = Self::get_float_vec(&df, "sn_mva")?;
        let vn_hv = Self::get_float_vec(&df, "vn_hv_kv")?;
        let vn_lv = Self::get_float_vec(&df, "vn_lv_kv")?;
        let vk = Self::get_float_vec(&df, "vk_percent")?;
        let vkr = Self::get_float_vec(&df, "vkr_percent")?;
        let pfe = Self::get_float_vec(&df, "pfe_kw")?;
        let i0 = Self::get_float_vec(&df, "i0_percent")?;
        let shift = Self::get_float_vec(&df, "shift_degree")?;
        let in_service = Self::get_bool_vec(&df, "in_service")?;

        let tap_pos = if df.hasattr("tap_pos")? {
            Self::get_opt_float_vec(py, &df, "tap_pos")?
        } else {
            vec![None; hv_bus.len()]
        };
        let tap_side = if df.hasattr("tap_side")? {
            Self::get_opt_str_vec(py, &df, "tap_side")?
        } else {
            vec![None; hv_bus.len()]
        };
        let tap_neutral = if df.hasattr("tap_neutral")? {
            Self::get_opt_float_vec(py, &df, "tap_neutral")?
        } else {
            vec![None; hv_bus.len()]
        };
        let tap_step_percent = if df.hasattr("tap_step_percent")? {
            Self::get_opt_float_vec(py, &df, "tap_step_percent")?
        } else {
            vec![None; hv_bus.len()]
        };
        let tap_step_degree = if df.hasattr("tap_step_degree")? {
            Self::get_opt_float_vec(py, &df, "tap_step_degree")?
        } else {
            vec![None; hv_bus.len()]
        };
        let parallel = if df.hasattr("parallel")? {
            Self::get_int32_vec(&df, "parallel")?
        } else {
            vec![1; hv_bus.len()]
        };
        let df_rating = if df.hasattr("df")? {
            Self::get_float_vec(&df, "df")?
        } else {
            vec![1.0; hv_bus.len()]
        };
        let tap_phase_shifter = if df.hasattr("tap_phase_shifter")? {
            Self::get_bool_vec(&df, "tap_phase_shifter")?
        } else {
            vec![false; hv_bus.len()]
        };

        Ok((0..hv_bus.len())
            .map(|i| Transformer {
                index: Some(indices[i]),
                hv_bus: hv_bus[i],
                lv_bus: lv_bus[i],
                sn_mva: sn_mva[i],
                vn_hv_kv: vn_hv[i],
                vn_lv_kv: vn_lv[i],
                vk_percent: vk[i],
                vkr_percent: vkr[i],
                pfe_kw: pfe[i],
                i0_percent: i0[i],
                shift_degree: shift[i],
                in_service: in_service[i],
                tap_pos: tap_pos[i],
                tap_side: tap_side[i].clone(),
                tap_neutral: tap_neutral[i],
                tap_step_percent: tap_step_percent[i],
                parallel: parallel[i],
                df: df_rating[i],
                tap_phase_shifter: tap_phase_shifter[i],
                name: None,
                std_type: None,
                max_loading_percent: None,
                tap_max: None,
                tap_min: None,
                tap_step_degree: tap_step_degree[i],
            })
            .collect())
    }

    fn extract_loads(&self, py: Python<'_>, df: Bound<'_, PyAny>) -> PyResult<Vec<Load>> {
        let bus = Self::get_int_vec(&df, "bus")?;
        let p_mw = Self::get_float_vec(&df, "p_mw")?;
        let q_mvar = Self::get_float_vec(&df, "q_mvar")?;
        let in_service = Self::get_bool_vec(&df, "in_service")?;
        let names = if df.hasattr("name")? {
            Self::get_opt_str_vec(py, &df, "name")?
        } else {
            vec![None; bus.len()]
        };

        Ok((0..bus.len())
            .map(|i| Load {
                bus: bus[i],
                p_mw: p_mw[i],
                q_mvar: q_mvar[i],
                in_service: in_service[i],
                name: names[i].clone(),
                scaling: 1.0,
                const_i_percent: 0.0,
                const_z_percent: 0.0,
                controllable: None,
                sn_mva: None,
                type_: None,
            })
            .collect())
    }

    fn extract_gens(&self, py: Python<'_>, df: Bound<'_, PyAny>) -> PyResult<Vec<Gen>> {
        let bus = Self::get_int_vec(&df, "bus")?;
        let p_mw = Self::get_float_vec(&df, "p_mw")?;
        let vm_pu = Self::get_float_vec(&df, "vm_pu")?;
        let in_service = Self::get_bool_vec(&df, "in_service")?;
        let slack = if df.hasattr("slack")? {
            Self::get_bool_vec(&df, "slack")?
        } else {
            vec![false; bus.len()]
        };
        let names = if df.hasattr("name")? {
            Self::get_opt_str_vec(py, &df, "name")?
        } else {
            vec![None; bus.len()]
        };
        let opt_limit = |col: &str, unlimited: f64| -> PyResult<Vec<f64>> {
            if df.hasattr(col)? {
                Ok(Self::get_opt_float_vec(py, &df, col)?
                    .into_iter()
                    .map(|v| v.unwrap_or(unlimited))
                    .collect())
            } else {
                Ok(vec![unlimited; bus.len()])
            }
        };
        let max_q = opt_limit("max_q_mvar", 1e9)?;
        let min_q = opt_limit("min_q_mvar", -1e9)?;
        let max_p = opt_limit("max_p_mw", 1e9)?;
        let min_p = opt_limit("min_p_mw", -1e9)?;

        Ok((0..bus.len())
            .map(|i| Gen {
                bus: bus[i],
                p_mw: p_mw[i],
                vm_pu: vm_pu[i],
                in_service: in_service[i],
                slack: slack[i],
                scaling: 1.0,
                max_p_mw: max_p[i],
                min_p_mw: min_p[i],
                max_q_mvar: max_q[i],
                min_q_mvar: min_q[i],
                slack_weight: 0.0,
                controllable: None,
                name: names[i].clone(),
                sn_mva: None,
                type_: None,
            })
            .collect())
    }

    fn extract_ext_grids(&self, _py: Python<'_>, df: Bound<'_, PyAny>) -> PyResult<Vec<ExtGrid>> {
        let bus = Self::get_int_vec(&df, "bus")?;
        let vm_pu = Self::get_float_vec(&df, "vm_pu")?;
        let va_degree = Self::get_float_vec(&df, "va_degree")?;
        let in_service = Self::get_bool_vec(&df, "in_service")?;

        Ok((0..bus.len())
            .map(|i| ExtGrid {
                bus: bus[i],
                vm_pu: vm_pu[i],
                va_degree: va_degree[i],
                in_service: in_service[i],
                slack_weight: 1.0,
                name: None,
                max_p_mw: None,
                min_p_mw: None,
                max_q_mvar: None,
                min_q_mvar: None,
            })
            .collect())
    }

    fn extract_shunts(&self, _py: Python<'_>, df: Bound<'_, PyAny>) -> PyResult<Vec<Shunt>> {
        let bus = Self::get_int_vec(&df, "bus")?;
        let p_mw = Self::get_float_vec(&df, "p_mw")?;
        let q_mvar = Self::get_float_vec(&df, "q_mvar")?;
        let in_service = Self::get_bool_vec(&df, "in_service")?;
        let vn_kv = if df.hasattr("vn_kv")? {
            Self::get_float_vec(&df, "vn_kv")?
        } else {
            vec![110.0; bus.len()]
        };
        let step = if df.hasattr("step")? {
            Self::get_int32_vec(&df, "step")?
        } else {
            vec![1; bus.len()]
        };

        Ok((0..bus.len())
            .map(|i| Shunt {
                bus: bus[i],
                p_mw: p_mw[i],
                q_mvar: q_mvar[i],
                in_service: in_service[i],
                vn_kv: vn_kv[i],
                step: step[i],
                max_step: step[i],
                name: None,
            })
            .collect())
    }

    fn extract_sgens(&self, _py: Python<'_>, df: Bound<'_, PyAny>) -> PyResult<Vec<SGen>> {
        let bus = Self::get_int_vec(&df, "bus")?;
        let p_mw = Self::get_float_vec(&df, "p_mw")?;
        let q_mvar = Self::get_float_vec(&df, "q_mvar")?;
        let in_service = Self::get_bool_vec(&df, "in_service")?;

        Ok((0..bus.len())
            .map(|i| SGen {
                bus: bus[i],
                p_mw: p_mw[i],
                q_mvar: q_mvar[i],
                in_service: in_service[i],
                scaling: 1.0,
                name: None,
                type_: None,
                sn_mva: None,
                current_source: false,
                controllable: None,
            })
            .collect())
    }

    fn extract_impedances(
        &self,
        py: Python<'_>,
        df: Bound<'_, PyAny>,
    ) -> PyResult<Vec<Impedance>> {
        let from_bus = Self::get_int_vec(&df, "from_bus")?;
        if from_bus.is_empty() {
            return Ok(Vec::new());
        }
        let to_bus = Self::get_int_vec(&df, "to_bus")?;
        let rft_pu = Self::get_float_vec(&df, "rft_pu")?;
        let xft_pu = Self::get_float_vec(&df, "xft_pu")?;
        let rtf_pu = if df.hasattr("rtf_pu")? {
            Self::get_float_vec(&df, "rtf_pu")?
        } else {
            rft_pu.clone()
        };
        let xtf_pu = if df.hasattr("xtf_pu")? {
            Self::get_float_vec(&df, "xtf_pu")?
        } else {
            xft_pu.clone()
        };
        let gf_pu = if df.hasattr("gf_pu")? {
            Self::get_opt_float_vec(py, &df, "gf_pu")?
        } else {
            vec![None; from_bus.len()]
        };
        let bf_pu = if df.hasattr("bf_pu")? {
            Self::get_opt_float_vec(py, &df, "bf_pu")?
        } else {
            vec![None; from_bus.len()]
        };
        let gt_pu = if df.hasattr("gt_pu")? {
            Self::get_opt_float_vec(py, &df, "gt_pu")?
        } else {
            vec![None; from_bus.len()]
        };
        let bt_pu = if df.hasattr("bt_pu")? {
            Self::get_opt_float_vec(py, &df, "bt_pu")?
        } else {
            vec![None; from_bus.len()]
        };
        let sn_mva = Self::get_float_vec(&df, "sn_mva")?;
        let in_service = Self::get_bool_vec(&df, "in_service")?;
        let names = if df.hasattr("name")? {
            Self::get_opt_str_vec(py, &df, "name")?
        } else {
            vec![None; from_bus.len()]
        };

        Ok((0..from_bus.len())
            .map(|i| Impedance {
                index: Some(i as i64),
                name: names[i].clone(),
                from_bus: from_bus[i],
                to_bus: to_bus[i],
                rft_pu: rft_pu[i],
                xft_pu: xft_pu[i],
                rtf_pu: rtf_pu[i],
                xtf_pu: xtf_pu[i],
                gf_pu: gf_pu[i],
                bf_pu: bf_pu[i],
                gt_pu: gt_pu[i],
                bt_pu: bt_pu[i],
                sn_mva: sn_mva[i],
                in_service: in_service[i],
            })
            .collect())
    }

    fn extract_switches(&self, py: Python<'_>, df: Bound<'_, PyAny>) -> PyResult<Vec<Switch>> {
        let bus = Self::get_int_vec(&df, "bus")?;
        let element = Self::get_int_vec(&df, "element")?;
        let closed = Self::get_bool_vec(&df, "closed")?;
        // Preserve NaN/invalid impedance for explicit validation; do not fill it
        // with zero and silently turn a malformed switch into an ideal one.
        let z_ohm: Vec<f64> = if df.hasattr("z_ohm")? {
            df.getattr("z_ohm")?
                .call_method1("astype", ("float64",))?
                .call_method0("tolist")?
                .extract()?
        } else {
            vec![0.0; bus.len()]
        };
        let et = if df.hasattr("et")? {
            Self::get_opt_str_vec(py, &df, "et")?
        } else {
            vec![None; bus.len()]
        };

        Ok((0..bus.len())
            .map(|i| Switch {
                bus: bus[i],
                element: element[i],
                closed: closed[i],
                et: SwitchType::from(et[i].as_deref().unwrap_or("b")),
                name: None,
                type_: None,
                z_ohm: z_ohm[i],
            })
            .collect())
    }
}
