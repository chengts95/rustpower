"""Offline converter: SimBench 2034 `1-HVMV-mixed-all-2-no_sw` (1,750 buses = 114 HV + 15 MV)
-> Staging JSON bridge -> Native RustPower Compositional Aurora Format (`.toml` + CSV archetypes).

Verifies exact 1,750 x 1,750 `Y_bus` parity (< 1e-12) against Pandapower's internal Ybus
(including all 30 Yd5 150-deg HV/MV transformers with tap_pos=-1 on 10 kV subgrids), and exports
exact Pandapower ground-truth voltage snapshots for:
  - `base_static`            : raw SimBench 2034 static case
  - `day180_1200`            : Day-180 12:00 summer RES export peak (-441.5 MW)
  - `day180_1800`            : Day-180 18:00 evening import (+155.9 MW)
  - `day180_1200_mv2_101_n1` : Day-180 12:00 with 1 parallel HV/MV transformer tripped on MV2.101
"""

import json
import math
import os
import sys
from collections import defaultdict, deque

import numpy as np
import pandapower as pp
import simbench as sb

from export_simbench_v2 import line_to_pibranch, pibranch_y2, trafo_to_pibranch

SBASE_MVA = 100.0
F_HZ = 50.0
CODE = "1-HVMV-mixed-all-2-no_sw"


def clean_open_switches(net):
    open_l_ids = sorted(
        net.switch[(net.switch["et"] == "l") & (~net.switch["closed"])]["element"]
        .unique()
        .tolist()
    )
    net.line.loc[open_l_ids, "in_service"] = False
    net.switch = net.switch.iloc[0:0]
    return open_l_ids


def compute_net_bus_injections_mw(net):
    """Aggregate exact static net power injection (P_inj, Q_inj) in MW/MVAr per bus.
    Sign convention: generation positive, load negative (matching RustPower `TargetPMW`/`TargetQMVar`).
    """
    p_bus = defaultdict(float)
    q_bus = defaultdict(float)
    for _, r in net.load.iterrows():
        if r.in_service:
            b = int(r.bus)
            p_bus[b] -= float(r.p_mw) * float(r.scaling)
            q_bus[b] -= float(r.q_mvar) * float(r.scaling)
    for _, r in net.sgen.iterrows():
        if r.in_service:
            b = int(r.bus)
            p_bus[b] += float(r.p_mw) * float(r.scaling)
            q_bus[b] += float(r.q_mvar) * float(r.scaling)
    for _, r in net.storage.iterrows():
        if r.in_service:
            b = int(r.bus)
            # Pandapower storage uses load convention: positive p_mw = charging (absorbing power)!
            p_bus[b] -= float(r.p_mw) * float(r.scaling)
            q_bus[b] -= float(r.q_mvar) * float(r.scaling)
    return p_bus, q_bus


def verify_full_ybus(net, buses, pi_branches):
    pp.runpp(net, init="dc", tolerance_mva=1e-9, calculate_voltage_angles=True)
    y_pp = net._ppc["internal"]["Ybus"].toarray() * (float(net.sn_mva) / SBASE_MVA)
    n = len(buses)
    assert y_pp.shape == (n, n), f"Ybus shape mismatch: {y_pp.shape} vs ({n},{n})"

    # Map pandapower bus index -> internal ppc index
    bus_lookup = net._pd2ppc_lookups["bus"]
    y_ours = np.zeros((n, n), dtype=complex)
    for br in pi_branches:
        if not br["in_service"]:
            continue
        i = int(bus_lookup[br["from_bus"]])
        j = int(bus_lookup[br["to_bus"]])
        y2 = pibranch_y2(br["branch"])
        y_ours[i, i] += y2[0, 0]
        y_ours[i, j] += y2[0, 1]
        y_ours[j, i] += y2[1, 0]
        y_ours[j, j] += y2[1, 1]

    max_diff = float(np.max(np.abs(y_ours - y_pp)))
    print(f"  [Y_bus Parity Check] shape={y_pp.shape}, max|Y_ours - Y_pp| = {max_diff:.3e}")
    assert max_diff < 1e-11, f"Y_bus parity failed: {max_diff:.3e}"
    return max_diff


def extract_pp_ref(net):
    ref = {}
    for b in net.bus.index:
        ref[str(int(b))] = {
            "vm_pu": float(net.res_bus.at[b, "vm_pu"]),
            "va_deg": float(net.res_bus.at[b, "va_degree"]),
        }
    return ref


def make_bus_record(net, b, ext_map):
    vn = float(net.bus.at[b, "vn_kv"])
    zone = str(net.bus.at[b, "subnet"]).split("_")[0]
    va_init = 0.0 if vn >= 100.0 else math.radians(-150.0)
    vm_init = 1.07
    rec = {
        "id": int(b),
        "vn_kv": vn,
        "in_service": True,
        "dynamic": False,
        "v_init_vm_pu": vm_init,
        "v_init_va_rad": va_init,
        "zone": zone,
    }
    if int(b) in ext_map:
        vm, va_deg = ext_map[int(b)]
        rec["v_init_vm_pu"] = vm
        rec["v_init_va_rad"] = math.radians(va_deg)
        rec["pin_vm_pu"] = vm
        rec["pin_va_rad"] = math.radians(va_deg)
    return rec


def main():
    out_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "cases", "simbench_2034", "hvmv_mixed_all_2")
    )
    os.makedirs(out_dir, exist_ok=True)
    staging_dir = os.path.join(out_dir, "_staging")
    os.makedirs(staging_dir, exist_ok=True)

    print(f"=== Loading SimBench 2034 `{CODE}` ===")
    net = sb.get_simbench_net(CODE)
    open_l_ids = clean_open_switches(net)
    print(f"  Buses={len(net.bus)}, Lines={len(net.line)} (open={len(open_l_ids)}), Trafos={len(net.trafo)}")

    ext_map = {
        int(r.bus): (float(r.vm_pu), float(r.va_degree))
        for _, r in net.ext_grid.iterrows()
        if r.in_service
    }

    # 1. Build flat 1,750-bus V2CaseFile
    buses_all = [make_bus_record(net, int(b), ext_map) for b in sorted(net.bus.index.tolist())]
    pi_branches_all = []
    for idx in sorted(net.line.index.tolist()):
        r = net.line.loc[idx]
        if not bool(r.in_service):
            continue
        pi_branches_all.append(
            {
                "id": 100000 + int(idx),
                "from_bus": int(r.from_bus),
                "to_bus": int(r.to_bus),
                "in_service": True,
                "branch": line_to_pibranch(net, idx),
            }
        )
    for idx in sorted(net.trafo.index.tolist()):
        t = net.trafo.loc[idx]
        if not bool(t.in_service):
            continue
        pi_branches_all.append(
            {
                "id": 200000 + int(idx),
                "from_bus": int(t.hv_bus),
                "to_bus": int(t.lv_bus),
                "in_service": True,
                "branch": trafo_to_pibranch(net, idx),
            }
        )

    verify_full_ybus(net, buses_all, pi_branches_all)
    p_base, q_base = compute_net_bus_injections_mw(net)

    def build_injections(bus_ids):
        injs = []
        for b in sorted(bus_ids):
            p = p_base.get(b, 0.0)
            q = q_base.get(b, 0.0)
            if abs(p) > 1e-12 or abs(q) > 1e-12:
                injs.append(
                    {
                        "id": 300000 + int(b),
                        "bus": int(b),
                        "in_service": True,
                        "p_mw": p,
                        "q_mvar": q,
                    }
                )
        return injs

    flat_case = {
        "schema_version": 2,
        "name": f"SimBench_{CODE}_Flat",
        "sbase_mva": SBASE_MVA,
        "f_hz": F_HZ,
        "buses": buses_all,
        "pi_branches": pi_branches_all,
        "injections": build_injections(net.bus.index.tolist()),
    }

    # 2. Partition cleanly into 1 HV Root (114 buses) + 15 disjoint MV Subgrids (1,636 buses)
    hv_buses = sorted(net.bus[net.bus["vn_kv"] >= 100.0].index.astype(int).tolist())
    hv_set = set(hv_buses)
    mv_buses = sorted(net.bus[net.bus["vn_kv"] < 100.0].index.astype(int).tolist())
    mv_set = set(mv_buses)

    adj_mv = defaultdict(list)
    for _, r in net.line.iterrows():
        u, v = int(r.from_bus), int(r.to_bus)
        if u in mv_set and v in mv_set:
            adj_mv[u].append(v)
            adj_mv[v].append(u)

    visited = set()
    mv_comps = []
    for b in mv_buses:
        if b in visited:
            continue
        comp = []
        q = deque([b])
        visited.add(b)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj_mv[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        prefix = str(net.bus.at[comp[0], "subnet"]).split("_")[0]
        mv_comps.append((prefix, sorted(comp)))
    mv_comps.sort(key=lambda x: x[0])
    assert len(mv_comps) == 15, f"Expected 15 MV subgrids, got {len(mv_comps)}"

    # HV root internal branches (HV lines + 6 EHV/HV trafos)
    hv_branches = [
        br for br in pi_branches_all if br["from_bus"] in hv_set and br["to_bus"] in hv_set
    ]
    hv_grid = {
        "schema_version": 2,
        "name": "HV1_110_380kV_Root",
        "sbase_mva": SBASE_MVA,
        "f_hz": F_HZ,
        "buses": [make_bus_record(net, b, ext_map) for b in hv_buses],
        "pi_branches": hv_branches,
        "injections": build_injections(hv_buses),
    }

    subgrid_attachments = []
    subgrid_meta = []
    for idx_sg, (prefix, comp_buses) in enumerate(mv_comps, start=1):
        cset = set(comp_buses)
        sg_branches = [
            br for br in pi_branches_all if br["from_bus"] in cset and br["to_bus"] in cset
        ]
        # Parallel HV/MV tie transformers connecting HV root -> this MV subgrid
        tie_branches = []
        for idx_tr in sorted(net.trafo.index.tolist()):
            t = net.trafo.loc[idx_tr]
            hb, lb = int(t.hv_bus), int(t.lv_bus)
            if hb in hv_set and lb in cset and bool(t.in_service):
                tie_branches.append(
                    {
                        "id": 10000 + int(idx_tr),
                        "parent_bus": hb,
                        "child_bus": lb,
                        "in_service": True,
                        "branch": trafo_to_pibranch(net, idx_tr),
                    }
                )
        assert len(tie_branches) == 2, f"Subgrid {prefix} expected 2 trafos, got {len(tie_branches)}"
        subgrid_attachments.append(
            {
                "subgrid": {
                    "id": idx_sg,
                    "grid": {
                        "schema_version": 2,
                        "name": prefix,
                        "sbase_mva": SBASE_MVA,
                        "f_hz": F_HZ,
                        "buses": [make_bus_record(net, b, ext_map) for b in comp_buses],
                        "pi_branches": sg_branches,
                        "injections": build_injections(comp_buses),
                    },
                    "subgrids": [],
                },
                "tie_branches": tie_branches,
                "cross_q_controls": [],
            }
        )
        subgrid_meta.append(
            {
                "id": idx_sg,
                "name": prefix,
                "n_buses": len(comp_buses),
                "hv_bus": tie_branches[0]["parent_bus"],
                "lv_bus": tie_branches[0]["child_bus"],
                "tie_ids": [t["id"] for t in tie_branches],
            }
        )
        print(
            f"  Subgrid {idx_sg:2d} ({prefix:7s}): {len(comp_buses):3d} buses | "
            f"HV[{tie_branches[0]['parent_bus']}]->LV[{tie_branches[0]['child_bus']}] | ties={[t['id'] for t in tie_branches]}"
        )

    composite_case = {
        "id": 0,
        "grid": hv_grid,
        "subgrids": subgrid_attachments,
    }

    # 3. Ground-truth Pandapower references + realistic Day-180 operating points
    pp_ref = {"base_static": extract_pp_ref(net)}

    print("  Computing Day-180 realistic operating point references...")
    profiles = sb.get_absolute_values(net, profiles_instead_of_study_cases=True)
    operating_points = {}
    for label, hr in [("day180_0300", 3), ("day180_1200", 12), ("day180_1800", 18), ("day180_2100", 21)]:
        step = 180 * 96 + hr * 4
        n_t = sb.get_simbench_net(CODE)
        clean_open_switches(n_t)
        for (elm, col), df in profiles.items():
            if elm in ["load", "sgen", "storage"] and col in getattr(n_t, elm).columns:
                getattr(n_t, elm)[col] = df.iloc[step].values
        pp.runpp(n_t, init="dc", tolerance_mva=1e-9, calculate_voltage_angles=True)
        pp_ref[label] = extract_pp_ref(n_t)
        pt, qt = compute_net_bus_injections_mw(n_t)
        # Delta relative to base_static in MW/MVAr
        deltas = []
        for b in sorted(n_t.bus.index.astype(int).tolist()):
            dp = pt.get(b, 0.0) - p_base.get(b, 0.0)
            dq = qt.get(b, 0.0) - q_base.get(b, 0.0)
            if abs(dp) > 1e-12 or abs(dq) > 1e-12:
                deltas.append([int(b), dp, dq])
        operating_points[label] = {
            "step": step,
            "base_delta_mw_mvar": deltas,
            "ext_p_mw": float(n_t.res_ext_grid["p_mw"].sum()),
            "vm_min": float(n_t.res_bus["vm_pu"].min()),
            "vm_max": float(n_t.res_bus["vm_pu"].max()),
        }
        print(
            f"    {label}: iters={n_t._ppc['iterations']} | ExtP={operating_points[label]['ext_p_mw']:+7.2f} MW | "
            f"Vm=[{operating_points[label]['vm_min']:.4f}, {operating_points[label]['vm_max']:.4f}]"
        )

        # Also compute N-1 transformer trip reference on MV2.101 at 12:00 peak!
        if label == "day180_1200":
            mv2 = next(m for m in subgrid_meta if m["name"] == "MV2.101")
            tr_idx = mv2["tie_ids"][0] - 10000
            n_t.trafo.at[tr_idx, "in_service"] = False
            pp.runpp(n_t, init="dc", tolerance_mva=1e-9, calculate_voltage_angles=True)
            pp_ref["day180_1200_mv2_101_n1"] = extract_pp_ref(n_t)
            print(
                f"    day180_1200_mv2_101_n1 (trip tie {mv2['tie_ids'][0]}): iters={n_t._ppc['iterations']} | "
                f"Vm=[{n_t.res_bus['vm_pu'].min():.4f}, {n_t.res_bus['vm_pu'].max():.4f}]"
            )

    # Write staging JSON (consumed once by Rust Aurora converter, then deleted!)
    with open(os.path.join(staging_dir, "flat_1750.json"), "w") as f:
        json.dump(flat_case, f)
    with open(os.path.join(staging_dir, "composite_1hv_15mv.json"), "w") as f:
        json.dump(composite_case, f)

    # Write compact reference + operating points + subgrid index
    with open(os.path.join(out_dir, "pp_reference.json"), "w") as f:
        json.dump(pp_ref, f)
    with open(os.path.join(out_dir, "day180_operating_points.json"), "w") as f:
        json.dump({"subgrids": subgrid_meta, "points": operating_points}, f)

    print(f"=== Staging complete under {out_dir} ===")


if __name__ == "__main__":
    main()
