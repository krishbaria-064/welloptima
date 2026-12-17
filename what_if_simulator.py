"""Physics-Based What-If Engineering Simulator for WELLOPTIMA AI.

Evaluates single- and multi-parameter sensitivity scenarios against the original
well snapshot without modifying stored well data, enforcing physical dependencies.
"""
import copy
import math
from typing import Any, Dict, List, Optional
import numpy as np

from app.physics.inflow import compute_ipr, invert_ipr_pwf
from app.physics.nodal_solver import solve_nodal_point
from app.physics.outflow import compute_vlp_curve, oil_sg_from_api
from app.physics.operations import _compute_economics, _vlp_args, evaluate_current_condition


def _apply_what_if_overrides(well: Dict[str, Any], mod: Dict[str, Any]) -> Dict[str, Any]:
    w = copy.deepcopy(well)
    res, pvt, prod, comp, lift = w["reservoir"], w["pvt"], w["production"], w["completion"], w["lift"]

    # Reservoir
    for k in ("current_pressure_psi", "permeability_md", "porosity_pct", "net_pay_ft", "reservoir_temp_f"):
        if mod.get(k) is not None:
            res[k] = float(mod[k])
    if mod.get("reservoir_temp_f") is not None:
        res["temperature_f"] = float(mod["reservoir_temp_f"])
    if mod.get("skin") is not None:
        res["skin_factor"] = float(mod["skin"])

    # PVT
    for k in ("oil_viscosity_cp", "oil_fvf_rb_stb", "solution_gor_scf_stb", "gas_viscosity_cp", "water_viscosity_cp", "bubble_point_psi"):
        if mod.get(k) is not None:
            if k == "bubble_point_psi":
                res["bubble_point_psi"] = float(mod[k])
            pvt[k] = float(mod[k])

    # Production
    for k in ("oil_rate_stbd", "water_rate_stbd", "gas_rate_scfd", "flowing_bhp_psi", "tubing_head_pressure_psi"):
        if mod.get(k) is not None:
            prod[k] = float(mod[k])
    if mod.get("water_cut_pct") is not None:
        wc_target = float(mod["water_cut_pct"])
        qo_cur = float(prod.get("oil_rate_stbd") or 0.0)
        if qo_cur > 0 and wc_target < 99.0:
            prod["water_rate_stbd"] = round(qo_cur * (wc_target / (100.0 - wc_target)), 3)
    if mod.get("gor_scf_stb") is not None:
        gor_target = float(mod["gor_scf_stb"])
        qo_cur = float(prod.get("oil_rate_stbd") or 0.0)
        if qo_cur > 0:
            prod["gas_rate_scfd"] = round(qo_cur * gor_target, 2)

    # Completion & Well
    for k in ("tubing_id_in", "tubing_roughness_in", "md_ft", "tvd_ft", "inclination_deg", "choke_size_64ths"):
        if mod.get(k) is not None:
            comp[k] = float(mod[k])
    if mod.get("tubing_roughness_in") is not None:
        comp["roughness_in"] = float(mod["tubing_roughness_in"])
    if mod.get("md_ft") is not None:
        comp["measured_depth_ft"] = float(mod["md_ft"])
    if mod.get("tubing_condition") is not None:
        comp["tubing_condition"] = str(mod["tubing_condition"])

    # Artificial Lift
    if mod.get("gl_injection_rate_mscfd") is not None:
        lift["gl_injection_rate_mscfd"] = float(mod["gl_injection_rate_mscfd"])
    if mod.get("gl_injection_pressure_psi") is not None:
        lift["gl_injection_pressure_psi"] = float(mod["gl_injection_pressure_psi"])
    if mod.get("esp_frequency_hz") is not None:
        lift["esp_frequency_hz"] = float(mod["esp_frequency_hz"])
    if mod.get("esp_stages") is not None:
        lift["esp_stages"] = int(mod["esp_stages"])
    return w


def simulate_what_if(
    well: Dict[str, Any],
    modified_params: Optional[Dict[str, Any]] = None,
    scenario_name: str = "Custom Scenario",
    economics_params: Optional[Dict[str, Any]] = None,
    ipr_model: str = "auto",
) -> Dict[str, Any]:
    """Run physics-based What-If parameter sensitivity simulation without mutating well."""
    mod = {k: v for k, v in (modified_params or {}).items() if v is not None}
    econ_p = dict(economics_params or {})

    # Physical bounds validation
    invalid: List[str] = []
    if mod.get("current_pressure_psi") is not None and float(mod["current_pressure_psi"]) <= 0:
        invalid.append("Reservoir pressure must be > 0 psi.")
    if mod.get("permeability_md") is not None and float(mod["permeability_md"]) <= 0:
        invalid.append("Permeability must be > 0 mD.")
    if mod.get("net_pay_ft") is not None and float(mod["net_pay_ft"]) <= 0:
        invalid.append("Net pay thickness must be > 0 ft.")
    if mod.get("oil_viscosity_cp") is not None and float(mod["oil_viscosity_cp"]) <= 0:
        invalid.append("Oil viscosity must be > 0 cP.")
    if mod.get("oil_fvf_rb_stb") is not None and float(mod["oil_fvf_rb_stb"]) <= 0:
        invalid.append("Oil FVF must be > 0 RB/STB.")
    if mod.get("water_cut_pct") is not None and not (0.0 <= float(mod["water_cut_pct"]) < 99.0):
        invalid.append("Water cut must be in [0%, 99%).")
    if mod.get("tubing_id_in") is not None and float(mod["tubing_id_in"]) <= 0:
        invalid.append("Tubing ID must be > 0 inches.")
    if mod.get("tubing_head_pressure_psi") is not None and float(mod["tubing_head_pressure_psi"]) < 0:
        invalid.append("Tubing head pressure cannot be negative.")
    if invalid:
        return {"status": "INVALID_INPUT", "warnings": invalid, "missing_parameters": []}

    base_cond = evaluate_current_condition(well, {"ipr_model": ipr_model})
    ipr_b = base_cond["ipr"]
    vlp_b = base_cond["vlp"]
    nodal_b = base_cond["nodal"]
    if ipr_b.get("status") != "ok":
        return {
            "status": "INSUFFICIENT_DATA",
            "missing_parameters": ["valid_ipr (current_pressure_psi, oil_rate_stbd, flowing_bhp_psi)"],
            "warnings": ["Cannot evaluate What-If scenario without valid baseline IPR."],
        }

    w_mod = _apply_what_if_overrides(well, mod)
    res_b, pvt_b, prod_b, comp_b, lift_b = (
        base_cond["effective_well"]["reservoir"],
        base_cond["effective_well"]["pvt"],
        base_cond["effective_well"]["production"],
        base_cond["effective_well"]["completion"],
        base_cond["effective_well"]["lift"],
    )
    res_m, pvt_m, prod_m, comp_m, lift_m = w_mod["reservoir"], w_mod["pvt"], w_mod["production"], w_mod["completion"], w_mod["lift"]

    wc_b = float(base_cond["basics"]["water_cut_pct"] or 0.0)
    gor_b = float(base_cond["basics"]["gor_scf_stb"] or 0.0)
    wc_m = float(mod["water_cut_pct"]) if mod.get("water_cut_pct") is not None else (
        (float(prod_m["water_rate_stbd"]) / (float(prod_m["oil_rate_stbd"]) + float(prod_m["water_rate_stbd"])) * 100.0)
        if (prod_m.get("oil_rate_stbd") is not None and prod_m.get("water_rate_stbd") is not None and (float(prod_m["oil_rate_stbd"]) + float(prod_m["water_rate_stbd"])) > 0)
        else wc_b
    )
    gor_m = float(mod["gor_scf_stb"]) if mod.get("gor_scf_stb") is not None else (
        (float(prod_m["gas_rate_scfd"]) / float(prod_m["oil_rate_stbd"]))
        if (prod_m.get("gas_rate_scfd") is not None and prod_m.get("oil_rate_stbd") and float(prod_m["oil_rate_stbd"]) > 0)
        else gor_b
    )

    pr_b = float(res_b["current_pressure_psi"])
    pr_m = float(res_m["current_pressure_psi"])
    pb_m = res_m.get("bubble_point_psi")
    s_b = float(base_cond["skin"].get("skin_factor") if base_cond["skin"].get("skin_factor") is not None else (res_b.get("skin_factor") or 0.0))
    s_m = float(mod["skin"]) if mod.get("skin") is not None else s_b

    # Determine physical dependencies
    inflow_keys = {"current_pressure_psi", "permeability_md", "net_pay_ft", "skin", "oil_viscosity_cp", "oil_fvf_rb_stb", "bubble_point_psi", "oil_rate_stbd", "flowing_bhp_psi"}
    outflow_keys = {"water_cut_pct", "water_rate_stbd", "gas_rate_scfd", "gor_scf_stb", "tubing_head_pressure_psi", "tubing_id_in", "tubing_roughness_in", "md_ft", "tvd_ft", "inclination_deg", "oil_viscosity_cp", "oil_fvf_rb_stb", "gas_viscosity_cp", "water_viscosity_cp", "reservoir_temp_f", "gl_injection_rate_mscfd", "gl_injection_pressure_psi", "esp_frequency_hz", "esp_stages"}

    ipr_shifted = any(k in mod for k in inflow_keys)
    vlp_shifted = any(k in mod for k in outflow_keys)

    # Recalculate PI & IPR only when inflow-governing parameters changed
    pi_b = float(ipr_b["pi_stbd_psi"])
    pi_m = pi_b
    if ipr_shifted:
        if mod.get("oil_rate_stbd") is not None or mod.get("flowing_bhp_psi") is not None:
            ipr_m = compute_ipr(pr_m, prod_m.get("flowing_bhp_psi"), prod_m.get("oil_rate_stbd"), pb_m, wc_m, ipr_b["model"])
            if ipr_m.get("status") != "ok":
                return {"status": "INVALID_INPUT", "warnings": ipr_m.get("warnings", ["Invalid test point."])}
            pi_m = float(ipr_m["pi_stbd_psi"])
        else:
            re = float(res_m.get("drainage_radius_ft") or 1000.0)
            rw = float(res_m.get("wellbore_radius_ft") or 0.35)
            ln_g = math.log(max(2.0, re / max(0.05, rw))) - 0.75
            k_b = float(res_b.get("permeability_md") or 1.0)
            k_m = float(res_m.get("permeability_md") or k_b)
            h_b = float(res_b.get("net_pay_ft") or 1.0)
            h_m = float(res_m.get("net_pay_ft") or h_b)
            mu_b = float(pvt_b.get("oil_viscosity_cp") or 1.0)
            mu_m = float(pvt_m.get("oil_viscosity_cp") or mu_b)
            bo_b = float(pvt_b.get("oil_fvf_rb_stb") or 1.0)
            bo_m = float(pvt_m.get("oil_fvf_rb_stb") or bo_b)
            if ln_g + s_m <= 0.5:
                return {"status": "INVALID_INPUT", "warnings": [f"Modified skin ({s_m}) is below radial flow singularity limit."]}
            darcy_ratio = (k_m / k_b) * (h_m / h_b) * (mu_b / mu_m) * (bo_b / bo_m) * (max(0.5, ln_g + s_b) / max(0.5, ln_g + s_m))
            pi_m = pi_b * darcy_ratio
            ipr_m = compute_ipr(pr_m, prod_m.get("flowing_bhp_psi"), None, pb_m, wc_m, ipr_b["model"], override_pi=pi_m)
    else:
        ipr_m = ipr_b

    # Recalculate VLP only when outflow-governing parameters changed (or IPR AOFP grew beyond current VLP sweep)
    vlp_m = vlp_b
    max_q = max(float(ipr_b["aofp_stbd"]), float(ipr_m["aofp_stbd"]), 400.0) * 1.05
    if vlp_b.get("status") != "ok":
        # Check if modified inputs now allow VLP
        vlp_m = compute_vlp_curve(**_vlp_args(w_mod, wc_m, gor_m, max_q))
        if vlp_m.get("status") != "ok":
            return {
                "status": "INSUFFICIENT_DATA",
                "missing_parameters": vlp_m.get("missing_parameters", []),
                "warnings": ["VLP & Nodal operating point cannot be calculated due to missing tubing/PVT parameters."],
                "ipr_baseline": ipr_b,
                "ipr_modified": ipr_m,
            }
    elif vlp_shifted or max_q > float(vlp_b["curve"][-1]["oil_rate_stbd"]) * 1.02:
        gl_q = float(mod.get("gl_injection_rate_mscfd") or lift_m.get("gl_injection_rate_mscfd") or 0.0)
        gl_d = float(lift_m.get("gl_valve_depth_ft") or float(comp_m.get("tvd_ft") or 8000.0) * 0.65)
        esp_dp = 0.0
        esp_d = None
        if mod.get("esp_frequency_hz") is not None or mod.get("esp_stages") is not None:
            f_esp = float(mod.get("esp_frequency_hz") or lift_m.get("esp_frequency_hz") or 60.0)
            st_esp = int(mod.get("esp_stages") or lift_m.get("esp_stages") or 85)
            wc_f = wc_m / 100.0
            mix_sg = oil_sg_from_api(float(pvt_m["oil_api"])) * (1.0 - wc_f) + float(pvt_m.get("water_sg") or 1.03) * wc_f
            esp_dp = st_esp * 32.0 * ((f_esp / 60.0) ** 2) * 0.433 * mix_sg
            esp_d = float(lift_m.get("esp_setting_depth_ft") or float(comp_m["tvd_ft"]) * 0.85)
        vlp_m = compute_vlp_curve(
            **_vlp_args(w_mod, wc_m, gor_m, max_q),
            esp_boost_psi=esp_dp,
            esp_depth_ft=esp_d,
            gas_lift_inj_mscfd=gl_q,
            gas_lift_depth_ft=gl_d,
        )

    nodal_m = solve_nodal_point(ipr_m, vlp_m, water_cut_pct=wc_m)

    op_b = nodal_b.get("operating_point")
    op_m = nodal_m.get("operating_point")
    q_b = op_b["oil_rate_stbd"] if op_b else float(prod_b.get("oil_rate_stbd") or 0.0)
    pwf_b = op_b["pwf_psi"] if op_b else float(prod_b.get("flowing_bhp_psi") or 0.0)
    q_m = op_m["oil_rate_stbd"] if op_m else None
    pwf_m = op_m["pwf_psi"] if op_m else None

    qliq_b = round(q_b / max(0.01, 1.0 - wc_b / 100.0), 2)
    qliq_m = round(q_m / max(0.01, 1.0 - wc_m / 100.0), 2) if q_m is not None else None

    # Build overlay curve
    rates = sorted(set(
        [p["oil_rate_stbd"] for p in ipr_b["curve"]]
        + ([p["oil_rate_stbd"] for p in ipr_m["curve"]] if ipr_shifted else [])
        + [p["oil_rate_stbd"] for p in vlp_b["curve"]]
        + ([p["oil_rate_stbd"] for p in vlp_m["curve"]] if vlp_shifted else [])
    ))
    max_ib = max(float(ipr_b["aofp_stbd"]), max((p["oil_rate_stbd"] for p in ipr_b["curve"]), default=0.0))
    max_im = max(float(ipr_m["aofp_stbd"]), max((p["oil_rate_stbd"] for p in ipr_m["curve"]), default=0.0))
    vbr = [p["oil_rate_stbd"] for p in vlp_b["curve"]]; vbp = [p["pwf_psi"] for p in vlp_b["curve"]]
    vmr = [p["oil_rate_stbd"] for p in vlp_m["curve"]]; vmp = [p["pwf_psi"] for p in vlp_m["curve"]]

    overlay = []
    for q in rates:
        pib = invert_ipr_pwf(ipr_b, q) if q <= max_ib else None
        pim = invert_ipr_pwf(ipr_m, q) if (ipr_shifted and q <= max_im) else None
        pvb = float(np.interp(q, vbr, vbp)) if (vbr and vbr[0] <= q <= vbr[-1]) else None
        pvm = float(np.interp(q, vmr, vmp)) if (vlp_shifted and vmr and vmr[0] <= q <= vmr[-1]) else None
        overlay.append({
            "oil_rate_stbd": round(q, 2),
            "ipr_original_pwf_psi": round(pib, 2) if pib is not None else None,
            "ipr_modified_pwf_psi": round(pim, 2) if pim is not None else None,
            "vlp_original_pwf_psi": round(pvb, 2) if pvb is not None else None,
            "vlp_modified_pwf_psi": round(pvm, 2) if pvm is not None else None,
        })

    affected = []
    unchanged = []
    if ipr_shifted:
        affected.append("IPR (Reservoir Inflow)")
    else:
        unchanged.append("IPR unchanged (no reservoir/inflow parameter modified)")
    if vlp_shifted:
        affected.append("VLP (Multiphase Tubing Outflow)")
    else:
        unchanged.append("VLP unchanged (no fluid/tubing/lift parameter modified)")

    dq = round((q_m - q_b), 2) if q_m is not None else None
    explanation = (
        f"Modified {len(mod)} parameter(s): {', '.join(mod.keys()) if mod else 'None'}. "
        f"Updated {', '.join(affected) if affected else 'no curves'}. "
        + (f"Nodal operating oil rate changed from {q_b:.2f} to {q_m:.2f} STB/day ({dq:+.2f} STB/day)." if q_m is not None else "No valid nodal intersection under modified conditions.")
    )

    transparencies = [
        {
            "formula_name": ipr_m["trace"]["title"],
            "model_reference": f"IPR Model: {ipr_m['model'].upper()}",
            "equation": ipr_m["trace"]["equation"],
            "variables": f"Pr={pr_m:.1f} psi, Pb={pb_m or 'N/A'} psi, Skin={s_m:+.2f}, PI={pi_m:.4f} STB/d/psi",
            "unit_conversions": "Field units (psi, STB/d, cP, mD, ft)",
            "substitution": ipr_m["trace"]["substitution"],
            "steps": ipr_m["trace"]["steps"],
            "result": f"AOFP = {ipr_m['aofp_stbd']} STB/d",
            "assumptions": ipr_m["trace"]["assumptions"],
            "limitations": ["Steady/pseudo-steady inflow; invariant reservoir properties unless explicitly modified."],
            "value_classification": "Calculated from original well + hypothetical scenario overrides",
        },
        {
            "formula_name": "Beggs & Brill (1973) Multiphase VLP",
            "model_reference": vlp_m.get("correlation", "Beggs-Brill"),
            "equation": "ΔP_total = ΔP_hydrostatic + ΔP_friction + ΔP_acceleration",
            "variables": f"ID={comp_m.get('tubing_id_in')} in, THP={prod_m.get('tubing_head_pressure_psi')} psi, WC={wc_m:.1f}%, GOR={gor_m:.0f} scf/STB, μo={pvt_m.get('oil_viscosity_cp')} cP",
            "unit_conversions": "Oilfield to ft/s, lbm/ft³, psi",
            "substitution": vlp_m.get("trace", {}).get("substitution", ""),
            "steps": vlp_m.get("trace", {}).get("steps", []),
            "result": f"Nodal Pwf = {pwf_m if pwf_m is not None else 'No Root'} psi",
            "assumptions": vlp_m.get("trace", {}).get("assumptions", []),
            "limitations": ["1D segmented pressure traversal; steady-state flow."],
            "value_classification": "Calculated multiphase tubing traversal",
        },
    ]

    econ = None
    if q_m is not None:
        capex = float(econ_p.get("intervention_cost_usd") or 0.0)
        econ = _compute_economics(
            capex,
            0.0,
            float(econ_p.get("oil_price_usd_bbl") or 70.0),
            float(econ_p.get("discount_rate_pct") or 10.0),
            float(econ_p.get("opex_per_bbl_usd") or 10.0),
            int(econ_p.get("horizon_months") or 36),
            q_b,
            max(0.0, dq or 0.0),
        )

    return {
        "status": "ok",
        "scenario_name": scenario_name,
        "modified_params": mod,
        "ipr_shifted": ipr_shifted,
        "vlp_shifted": vlp_shifted,
        "affected_models": affected,
        "unchanged_models": unchanged,
        "baseline": {
            "oil_rate_stbd": round(q_b, 2),
            "liquid_rate_stbd": qliq_b,
            "water_cut_pct": round(wc_b, 2),
            "gor_scf_stb": round(gor_b, 1),
            "pwf_psi": round(pwf_b, 2),
            "pi_stbd_psi": round(pi_b, 4),
            "skin": round(s_b, 3),
            "aofp_stbd": ipr_b["aofp_stbd"],
        },
        "modified": {
            "oil_rate_stbd": round(q_m, 2) if q_m is not None else None,
            "liquid_rate_stbd": qliq_m,
            "water_cut_pct": round(wc_m, 2),
            "gor_scf_stb": round(gor_m, 1),
            "pwf_psi": round(pwf_m, 2) if pwf_m is not None else None,
            "pi_stbd_psi": round(pi_m, 4),
            "skin": round(s_m, 3),
            "aofp_stbd": ipr_m["aofp_stbd"],
        },
        "differences": {
            "oil_rate_stbd": dq,
            "liquid_rate_stbd": round(qliq_m - qliq_b, 2) if qliq_m is not None else None,
            "water_cut_pct": round(wc_m - wc_b, 2),
            "gor_scf_stb": round(gor_m - gor_b, 1),
            "pwf_psi": round(pwf_m - pwf_b, 2) if pwf_m is not None else None,
            "pi_stbd_psi": round(pi_m - pi_b, 4),
            "skin": round(s_m - s_b, 3),
            "aofp_stbd": round(ipr_m["aofp_stbd"] - ipr_b["aofp_stbd"], 2),
        },
        "nodal_baseline": nodal_b,
        "nodal_modified": nodal_m,
        "overlay_curve": overlay,
        "explanation": explanation,
        "calculation_transparency": transparencies,
        "economics": econ,
        "warnings": nodal_m.get("warnings", []) + ipr_m.get("warnings", []) + vlp_m.get("warnings", []),
    }
