"""One-shot offline converter: SimBench 2034 -> Native RustPower v2 JSON Format.

Zero Python / Pandapower runtime dependency after export!
Exports `1-MV-semiurb--2-no_sw` (120 buses, 114 storages, 123 DERs, 2x40 MVA substation,
8 normally-open ring-tie switches) into:
  - `cases/simbench_2034/mv_semiurb_2/case_raw.json`         (`V2CaseFile`)
  - `cases/simbench_2034/mv_semiurb_2/profile_summer_96.json` (`V2TimeSeriesProfile`, 96 x 15min)
  - `cases/simbench_2034/mv_semiurb_2/composite_feeders.json` (`V2CompositeFile`, hub+ring skeleton)
  - `cases/simbench_2034/mv_semiurb_2/pp_reference.json`      (`pp.runpp` exact ground-truth check)
"""

import json
import math
import os
import copy
import numpy as np
import networkx as nx
import pandapower as pp
import simbench as sb

SBASE_MVA = 100.0
F_HZ = 50.0


def line_to_pibranch(net, idx):
    r = net.line.loc[idx]
    vn = float(net.bus.at[r.from_bus, "vn_kv"])
    z_base = (vn * vn) / SBASE_MVA
    length = float(r.length_km)
    par = float(r.parallel)
    r_ohm = float(r.r_ohm_per_km) * length / par
    x_ohm = float(r.x_ohm_per_km) * length / par
    b_s = 2.0 * math.pi * F_HZ * float(r.c_nf_per_km) * 1e-9 * length * par
    g_s = float(r.g_us_per_km) * 1e-6 * length * par
    r_pu = r_ohm / z_base
    x_pu = x_ohm / z_base
    g_half = 0.5 * g_s * z_base
    b_half = 0.5 * b_s * z_base
    rate_mva = math.sqrt(3.0) * vn * float(r.max_i_ka) * par
    return {
        "r_pu": r_pu,
        "x_pu": x_pu,
        "r_tf_pu": r_pu,
        "x_tf_pu": x_pu,
        "g_from_pu": g_half,
        "b_from_pu": b_half,
        "g_to_pu": g_half,
        "b_to_pu": b_half,
        "tap_from": 1.0,
        "shift_from_deg": 0.0,
        "tap_to": 1.0,
        "rate_a_mva": rate_mva,
    }


def trafo_to_pibranch(net, idx):
    """Exact pandapower T/pi 2W transformer admittance -> exact per-unit PiBranch."""
    t = net.trafo.loc[idx]
    sn = float(t.sn_mva)
    par = float(t.parallel)
    vk = float(t.vk_percent) / 100.0
    vkr = float(t.vkr_percent) / 100.0
    pfe_kw = float(t.pfe_kw)
    i0 = float(t.i0_percent) / 100.0
    shift_deg = float(t.shift_degree)
    vn_hv_bus = float(net.bus.at[t.hv_bus, "vn_kv"])
    vn_lv_bus = float(net.bus.at[t.lv_bus, "vn_kv"])
    vn_hv_tr = float(t.vn_hv_kv)
    vn_lv_tr = float(t.vn_lv_kv)

    # Tap ratio (pandapower 3.x convention: tap_pos only active when tap_changer_type is set)
    tct = t.get("tap_changer_type", "Ratio") if hasattr(t, "get") else "Ratio"
    tap_active = tct is not None and not (isinstance(tct, float) and np.isnan(tct)) and str(tct) != "None"
    tap_pos = 0.0 if (not tap_active or np.isnan(t.tap_pos)) else float(t.tap_pos)
    tap_neut = 0.0 if np.isnan(t.tap_neutral) else float(t.tap_neutral)
    tap_step = 0.0 if np.isnan(t.tap_step_percent) else float(t.tap_step_percent)
    tap_diff = (tap_pos - tap_neut) if tap_active else 0.0
    n_tap = 1.0 + tap_diff * tap_step / 100.0
    if str(t.tap_side) == "lv":
        vn_lv_tr *= n_tap
    else:
        vn_hv_tr *= n_tap
    tap_ratio = (vn_hv_tr / vn_hv_bus) / (vn_lv_tr / vn_lv_bus)

    # Series impedance in system p.u.
    z_sc_pu = (vk * SBASE_MVA / sn) / par
    r_sc_pu = (vkr * SBASE_MVA / sn) / par
    x_sc_pu = math.sqrt(max(z_sc_pu * z_sc_pu - r_sc_pu * r_sc_pu, 0.0))
    z_s = complex(r_sc_pu, x_sc_pu)
    y_s = 1.0 / z_s

    # Magnetizing shunt in system p.u. (pandapower pi model places ym on LV side inside tap!)
    ym_mag = (i0 * sn / SBASE_MVA) * par
    gm = ((pfe_kw * 1e-3) / SBASE_MVA) * par
    bm = -math.sqrt(max(ym_mag * ym_mag - gm * gm, 0.0))
    y_m = complex(gm, bm)

    # Pandapower default trafo_model="t" -> star-to-pi exact conversion!
    # In pandapower T-model: two half-impedances z_s/2 with shunt y_m at midpoint!
    z_half = 0.5 * z_s
    # Convert T(z_half, z_half, y_m) to exact Pi(y_pi, y_sh1, y_sh2):
    denom = z_half * (2.0 + z_half * y_m)
    y_pi = 1.0 / denom
    y_sh_half = y_m / (2.0 + z_half * y_m)

    a = tap_ratio * complex(math.cos(math.radians(shift_deg)), math.sin(math.radians(shift_deg)))
    y11 = (y_pi + y_sh_half) / (abs(a) ** 2)
    y12 = -y_pi / a.conjugate()
    y21 = -y_pi / a
    y22 = y_pi + y_sh_half

    # Convert exact 2x2 Y -> PiBranch (tap=1, shift=0, preserving exact Y_2x2!)
    y_ft = -y12
    y_tf = -y21
    z_ft = 1.0 / y_ft
    z_tf = 1.0 / y_tf
    y_sh_f = y11 - y_ft
    y_sh_t = y22 - y_tf
    return {
        "r_pu": z_ft.real,
        "x_pu": z_ft.imag,
        "r_tf_pu": z_tf.real,
        "x_tf_pu": z_tf.imag,
        "g_from_pu": y_sh_f.real,
        "b_from_pu": y_sh_f.imag,
        "g_to_pu": y_sh_t.real,
        "b_to_pu": y_sh_t.imag,
        "tap_from": 1.0,
        "shift_from_deg": 0.0,
        "tap_to": 1.0,
        "rate_a_mva": sn * par,
    }


def pibranch_y2(pb):
    y_ft = 1.0 / complex(pb["r_pu"], pb["x_pu"])
    y_tf = 1.0 / complex(pb["r_tf_pu"], pb["x_tf_pu"])
    y11 = y_ft + complex(pb["g_from_pu"], pb["b_from_pu"])
    y12 = -y_ft
    y21 = -y_tf
    y22 = y_tf + complex(pb["g_to_pu"], pb["b_to_pu"])
    return np.array([[y11, y12], [y21, y22]], dtype=complex)


def swap_pibranch(pb):
    y = pibranch_y2(pb)
    ys = np.array([[y[1, 1], y[1, 0]], [y[0, 1], y[0, 0]]], dtype=complex)
    y_ft = -ys[0, 1]
    y_tf = -ys[1, 0]
    z_ft = 1.0 / y_ft
    z_tf = 1.0 / y_tf
    sh_f = ys[0, 0] - y_ft
    sh_t = ys[1, 1] - y_tf
    return {
        "r_pu": z_ft.real,
        "x_pu": z_ft.imag,
        "r_tf_pu": z_tf.real,
        "x_tf_pu": z_tf.imag,
        "g_from_pu": sh_f.real,
        "b_from_pu": sh_f.imag,
        "g_to_pu": sh_t.real,
        "b_to_pu": sh_t.imag,
        "tap_from": 1.0,
        "shift_from_deg": 0.0,
        "tap_to": 1.0,
        "rate_a_mva": pb["rate_a_mva"],
    }


def main():
    out_dir = os.path.join("cases", "simbench_2034", "mv_semiurb_2")
    os.makedirs(out_dir, exist_ok=True)

    net = sb.get_simbench_net("1-MV-semiurb--2-no_sw")
    open_lines = set(net.switch[(net.switch.et == "l") & (~net.switch.closed)].element.astype(int))
    # Model the 8 normally-open ring-tie switches as cleanly de-energized open branches
    # (no Pandapower one-sided energized stub ghost buses!)
    net_base = copy.deepcopy(net)
    net_base.line.loc[sorted(open_lines), "in_service"] = False
    net_base.switch.loc[net_base.switch.et == "l", "closed"] = True
    pp.runpp(
        net_base,
        calculate_voltage_angles=True,
        init="dc",
        max_iteration=40,
        tolerance_mva=1e-9,
    )

    # Build radial feeder numbering
    G_rad = nx.Graph()
    for b in net.bus.index:
        G_rad.add_node(int(b))
    for idx, r in net.line.iterrows():
        if r.in_service and int(idx) not in open_lines:
            G_rad.add_edge(int(r.from_bus), int(r.to_bus))
    G_f = G_rad.copy()
    G_f.remove_node(0)
    G_f.remove_node(2)
    comps = sorted([sorted(list(c)) for c in nx.connected_components(G_f)], key=lambda c: min(c))
    bus_feeder = {0: 0, 2: 0}
    for i, c in enumerate(comps):
        for b in c:
            bus_feeder[b] = i + 1

    # 1. Build native V2CaseFile (`case_raw.json`)
    ext_buses = {int(r.bus): (float(r.vm_pu), math.radians(float(r.va_degree))) for _, r in net.ext_grid.iterrows()}

    # Account for European Yd5 / Dyn5 150-degree substation transformer vector group on 20 kV buses!
    lv_init_va_rad = math.radians(-float(net.trafo.shift_degree.iloc[0]))
    buses = []
    for b, r in net.bus.iterrows():
        bid = int(b)
        geo = json.loads(r["geo"]) if isinstance(r.get("geo"), str) else None
        vn_kv = float(r.vn_kv)
        rec = {
            "id": bid,
            "vn_kv": vn_kv,
            "in_service": bool(r.in_service),
            "dynamic": False,
            "v_init_vm_pu": 1.0,
            "v_init_va_rad": lv_init_va_rad if vn_kv < 50.0 else 0.0,
            "zone": f"F{bus_feeder.get(bid, 0):02d}",
            "feeder_id": int(bus_feeder.get(bid, 0)),
        }
        if bid in ext_buses:
            vm, va = ext_buses[bid]
            rec["pin_vm_pu"] = vm
            rec["pin_va_rad"] = va
            rec["v_init_vm_pu"] = vm
            rec["v_init_va_rad"] = va
        if geo is not None:
            rec["x_geo"] = round(float(geo["coordinates"][0]), 6)
            rec["y_geo"] = round(float(geo["coordinates"][1]), 6)
        buses.append(rec)

    pi_branches = []
    # Lines: id = 1000 + line_idx
    for idx, r in net.line.iterrows():
        lid = int(idx)
        in_srv = bool(r.in_service) and (lid not in open_lines)
        pi_branches.append({
            "id": 1000 + lid,
            "from_bus": int(r.from_bus),
            "to_bus": int(r.to_bus),
            "in_service": in_srv,
            "branch": line_to_pibranch(net, idx),
        })
    # Trafos: id = 2000 + trafo_idx
    for idx, r in net.trafo.iterrows():
        tid = int(idx)
        pi_branches.append({
            "id": 2000 + tid,
            "from_bus": int(r.hv_bus),
            "to_bus": int(r.lv_bus),
            "in_service": bool(r.in_service),
            "branch": trafo_to_pibranch(net, idx),
        })

    # Verify exact Y_bus parity against Pandapower's internal Ybus!
    bus_ids = [b["id"] for b in buses]
    b_to_pos = {bid: i for i, bid in enumerate(bus_ids)}
    n = len(bus_ids)
    Y_check = np.zeros((n, n), dtype=complex)
    for br in pi_branches:
        if not br["in_service"]:
            continue
        i = b_to_pos[br["from_bus"]]
        j = b_to_pos[br["to_bus"]]
        y2 = pibranch_y2(br["branch"])
        Y_check[i, i] += y2[0, 0]
        Y_check[i, j] += y2[0, 1]
        Y_check[j, i] += y2[1, 0]
        Y_check[j, j] += y2[1, 1]
    Y_pp = net_base._ppc["internal"]["Ybus"].toarray() * (float(net_base.sn_mva) / SBASE_MVA)
    # Map pandapower bus index -> ppc bus index
    pp_to_ppc = net_base._pd2ppc_lookups["bus"]
    max_y_diff = 0.0
    worst = None
    for i, bi in enumerate(bus_ids):
        pi = int(pp_to_ppc[bi])
        for j, bj in enumerate(bus_ids):
            pj = int(pp_to_ppc[bj])
            d = abs(Y_check[i, j] - Y_pp[pi, pj])
            if d > max_y_diff:
                max_y_diff = d
                worst = (bi, bj, Y_check[i, j], Y_pp[pi, pj])
    print(f"[Verify] Exported PiBranch Y_bus vs Pandapower internal Ybus (scaled to {SBASE_MVA} MVA) max diff = {max_y_diff:.3e}, worst={worst}")
    assert max_y_diff < 1e-8, f"Y_bus mismatch: {max_y_diff}"

    # Injections (net generation positive: +sgen - load - storage.p_mw)
    injections = []
    inj_id = 1
    for _, r in net.load.iterrows():
        if not r.in_service:
            continue
        injections.append({
            "id": inj_id,
            "bus": int(r.bus),
            "in_service": True,
            "p_mw": -float(r.p_mw),
            "q_mvar": -float(r.q_mvar),
            "kind": "load",
        })
        inj_id += 1
    for _, r in net.sgen.iterrows():
        if not r.in_service:
            continue
        injections.append({
            "id": inj_id,
            "bus": int(r.bus),
            "in_service": True,
            "p_mw": float(r.p_mw),
            "q_mvar": float(r.q_mvar),
            "kind": str(r.type),
        })
        inj_id += 1
    for _, r in net.storage.iterrows():
        if not r.in_service:
            continue
        # Pandapower storage sign convention: p_mw > 0 = charging (load), p_mw < 0 = discharging (gen)
        injections.append({
            "id": inj_id,
            "bus": int(r.bus),
            "in_service": True,
            "p_mw": -float(r.p_mw),
            "q_mvar": -float(r.q_mvar),
            "kind": "storage_pq",
        })
        inj_id += 1

    case_raw = {
        "schema_version": 2,
        "name": "SimBench_1-MV-semiurb--2-no_sw",
        "sbase_mva": SBASE_MVA,
        "f_hz": F_HZ,
        "buses": buses,
        "pi_branches": pi_branches,
        "trafos3w": [],
        "shunts": [],
        "injections": injections,
        "vscs": [],
        "storages": [],
        "gsu_plants": [],
        "star_plants": [],
    }
    with open(os.path.join(out_dir, "case_raw.json"), "w", encoding="utf-8") as f:
        json.dump(case_raw, f, indent=2)

    # 2. Export real 96-step summer peak-PV 24h profile (July 15: day 195 -> step 195*96 .. 196*96)
    day_idx = 195  # mid-July high solar day
    t0 = day_idx * 96
    t1 = t0 + 96
    prof_load = net.profiles["load"].iloc[t0:t1]
    prof_res = net.profiles["renewables"].iloc[t0:t1]
    prof_st = net.profiles["storage"].iloc[t0:t1]
    timestamps = [str(ts) for ts in prof_load["time"].tolist()]

    bus_p = {bid: np.zeros(96) for bid in bus_ids}
    bus_q = {bid: np.zeros(96) for bid in bus_ids}
    for _, r in net.load.iterrows():
        if not r.in_service:
            continue
        bid = int(r.bus)
        pname = str(r.profile)
        p_col = f"{pname}_pload"
        q_col = f"{pname}_qload"
        sp = prof_load[p_col].to_numpy() if p_col in prof_load.columns else np.ones(96)
        sq = prof_load[q_col].to_numpy() if q_col in prof_load.columns else sp
        bus_p[bid] -= float(r.p_mw) * sp
        bus_q[bid] -= float(r.q_mvar) * sq
    for _, r in net.sgen.iterrows():
        if not r.in_service:
            continue
        bid = int(r.bus)
        pname = str(r.profile)
        sp = prof_res[pname].to_numpy() if pname in prof_res.columns else np.ones(96)
        bus_p[bid] += float(r.p_mw) * sp
        bus_q[bid] += float(r.q_mvar) * sp
    for _, r in net.storage.iterrows():
        if not r.in_service:
            continue
        bid = int(r.bus)
        pname = str(r.profile)
        sp = prof_st[pname].to_numpy() if pname in prof_st.columns else np.ones(96)
        bus_p[bid] -= float(r.p_mw) * sp
        bus_q[bid] -= float(r.q_mvar) * sp

    profile_json = {
        "name": "SimBench_1-MV-semiurb_2034_SummerDay195_96steps",
        "sbase_mva": SBASE_MVA,
        "dt_hours": 0.25,
        "n_steps": 96,
        "timestamps": timestamps,
        "bus_series": [
            {
                "bus": bid,
                "p_mw": [round(float(x), 6) for x in bus_p[bid]],
                "q_mvar": [round(float(x), 6) for x in bus_q[bid]],
            }
            for bid in bus_ids
            if np.any(np.abs(bus_p[bid]) > 1e-9) or np.any(np.abs(bus_q[bid]) > 1e-9)
        ],
    }
    with open(os.path.join(out_dir, "profile_summer_96.json"), "w", encoding="utf-8") as f:
        json.dump(profile_json, f)

    # 3. Export Pandapower ground-truth voltages (base + F04-via-SW114 transfer!)
    pp_ref = {
        "base": {
            str(int(b)): {
                "vm_pu": float(net_base.res_bus.at[b, "vm_pu"]),
                "va_deg": float(net_base.res_bus.at[b, "va_degree"]),
            }
            for b in net_base.bus.index
        }
    }
    # Scenario: F04 head line 45 (Bus 2 <-> Bus 49) trips, SW114 (Line 114: Bus 57 <-> Bus 116) closes!
    net_sw114 = copy.deepcopy(net_base)
    net_sw114.line.at[45, "in_service"] = False
    net_sw114.line.at[114, "in_service"] = True
    pp.runpp(
        net_sw114,
        calculate_voltage_angles=True,
        init="dc",
        max_iteration=40,
        tolerance_mva=1e-9,
    )
    pp_ref["f04_restored_via_sw114"] = {
        str(int(b)): {
            "vm_pu": float(net_sw114.res_bus.at[b, "vm_pu"]),
            "va_deg": float(net_sw114.res_bus.at[b, "va_degree"]),
        }
        for b in net_sw114.bus.index
    }
    with open(os.path.join(out_dir, "pp_reference.json"), "w", encoding="utf-8") as f:
        json.dump(pp_ref, f, indent=2)

    # 4. Build native `V2CompositeFile` (`composite_feeders.json`):
    #    Parent Skeleton Gamma = Substation (Bus 0, Bus 2, Wind F10/F11) + the 7 cross-feeder
    #    ring-tie separator endpoints (one endpoint per cross-feeder open switch!).
    #    Each of the 9 MV feeders F01..F09 becomes its own clean SubdomainHost with switchable
    #    head tie (in_service=true) + switchable normally-open ring-tie(s) (in_service=false)!
    cross_tie_sep_buses = set()
    for lid in sorted(open_lines):
        r = net.line.loc[lid]
        u, v = int(r.from_bus), int(r.to_bus)
        if bus_feeder[u] != bus_feeder[v]:
            # Promote the higher-feeder donor endpoint (e.g. F09 Bus 116, F08 Bus 100) into Skeleton Gamma
            # so faulted/islanded feeders like F02 and F04 keep 100% of their internal buses!
            sep = u if bus_feeder[u] > bus_feeder[v] else v
            cross_tie_sep_buses.add(sep)
    root_buses = {0, 2, 120, 121} | cross_tie_sep_buses
    print("Composite Skeleton Gamma buses:", sorted(root_buses))

    bus_by_id = {b["id"]: b for b in buses}
    inj_by_bus = {}
    for inj in injections:
        inj_by_bus.setdefault(inj["bus"], []).append(inj)

    def make_grid(name, bid_set):
        return {
            "schema_version": 2,
            "name": name,
            "sbase_mva": SBASE_MVA,
            "f_hz": F_HZ,
            "buses": [bus_by_id[bid] for bid in sorted(bid_set)],
            "pi_branches": [],
            "trafos3w": [],
            "shunts": [],
            "injections": [inj for bid in sorted(bid_set) for inj in inj_by_bus.get(bid, [])],
            "vscs": [],
            "storages": [],
            "gsu_plants": [],
            "star_plants": [],
        }

    root_grid = make_grid("Substation_And_Tie_Skeleton", root_buses)
    feeder_grids = {}
    feeder_ties = {}
    for f_id in range(1, 10):
        f_buses = {bid for bid, fid in bus_feeder.items() if fid == f_id and bid not in root_buses}
        feeder_grids[f_id] = make_grid(f"Feeder_F{f_id:02d}", f_buses)
        feeder_ties[f_id] = []

    # Distribute all branches (lines + trafos) into root, feeder internal, or switchable TieBranch!
    for br in pi_branches:
        u, v = br["from_bus"], br["to_bus"]
        lid = br["id"] - 1000 if br["id"] < 2000 else -1
        is_open_sw = lid in open_lines
        in_root_u = u in root_buses
        in_root_v = v in root_buses
        if in_root_u and in_root_v:
            root_grid["pi_branches"].append(br)
        elif (not in_root_u) and (not in_root_v):
            fu, fv = bus_feeder[u], bus_feeder[v]
            assert fu == fv, f"unexpected cross-feeder branch {br['id']}: {u}(F{fu})<->{v}(F{fv})"
            feeder_grids[fu]["pi_branches"].append(br)
        else:
            # Crosses between Skeleton Gamma and one Feeder subdomain -> TieBranchFileRecord!
            if in_root_u:
                p_bus, c_bus, f_id, pb = u, v, bus_feeder[v], br["branch"]
            else:
                p_bus, c_bus, f_id, pb = v, u, bus_feeder[u], swap_pibranch(br["branch"])
            feeder_ties[f_id].append({
                "id": br["id"],
                "parent_bus": p_bus,
                "child_bus": c_bus,
                "in_service": not is_open_sw,
                "branch": pb,
            })

    composite_file = {
        "id": 0,
        "grid": root_grid,
        "subgrids": [
            {
                "subgrid": {
                    "id": f_id,
                    "grid": feeder_grids[f_id],
                    "subgrids": [],
                },
                "tie_branches": feeder_ties[f_id],
                "cross_q_controls": [],
            }
            for f_id in range(1, 10)
        ],
    }
    with open(os.path.join(out_dir, "composite_feeders.json"), "w", encoding="utf-8") as f:
        json.dump(composite_file, f, indent=2)
    print(f"[Done] Exported native v2 SimBench files to {out_dir}")


if __name__ == "__main__":
    main()
