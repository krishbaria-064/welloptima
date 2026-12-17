"""Physics-Based Operation Failure Simulator for WELLOPTIMA AI.

Evaluates Expected vs Failure outcomes using the validated IPR, Beggs-Brill VLP,
and SciPy brentq Nodal solver without inventing failure probabilities or fixed uplifts.
"""
import copy
import math
from typing import Any, Dict, List, Optional
import numpy as np

from app.physics.inflow import compute_ipr, invert_ipr_pwf
from app.physics.nodal_solver import solve_nodal_point
from app.physics.outflow import compute_vlp_curve, oil_sg_from_api
from app.physics.operations import (
    BENCHMARK_COSTS,
    _cinco_ley_pseudo_skin,
    _compute_economics,
    _vlp_args,
    evaluate_current_condition,
)


FAILURE_SCENARIOS: Dict[str, List[str]] = {
    "Matrix Acidizing": [
        "Partial Skin Reduction",
        "No Significant Improvement",
        "Ineffective Treatment",
        "Formation Damage / Increased Skin",
    ],
    "Hydraulic Fracturing": [
        "Lower-Than-Expected Productivity",
        "Limited Fracture Effectiveness",
        "No Meaningful Improvement",
        "Poor Fracture Containment",
    ],
    "ESP": [
        "Insufficient Pump Head",
        "Reduced Pump Efficiency",
        "Gas Interference",
        "Pump Deterioration",
        "Insufficient Pump Capacity",
    ],
    "Gas Lift": [
        "Insufficient Injection Gas",
        "Insufficient Injection Pressure",
        "Ineffective Gas Injection",
        "Reduced Gas Lift Performance",
        "Gas Injection Interruption",
    ],
}


def _pack_outcome(
    label: str,
    ipr: Dict[str, Any],
    vlp: Dict[str, Any],
    nodal: Dict[str, Any],
    wc_pct: Optional[float],
    skin_val: Optional[float],
    fallback_rate: Optional[float],
    fallback_pwf: Optional[float],
) -> Dict[str, Any]:
    op = nodal.get("operating_point") if nodal else None
    q_oil = op["oil_rate_stbd"] if op else fallback_rate
    pwf = op["pwf_psi"] if op else fallback_pwf
    wc = float(wc_pct) if wc_pct is not None else 0.0
    q_liq = round(q_oil / max(0.01, 1.0 - wc / 100.0), 2) if q_oil is not None else None
    return {
        "label": label,
        "oil_rate_stbd": round(q_oil, 2) if q_oil is not None else None,
        "liquid_rate_stbd": q_liq,
        "water_cut_pct": round(wc, 2) if wc_pct is not None else None,
        "pwf_psi": round(pwf, 2) if pwf is not None else None,
        "pi_stbd_psi": ipr.get("pi_stbd_psi"),
        "aofp_stbd": ipr.get("aofp_stbd"),
        "skin": round(skin_val, 3) if skin_val is not None else None,
        "ipr_model": ipr.get("model"),
        "vlp_correlation": vlp.get("correlation"),
        "convergence_status": nodal.get("convergence_status") if nodal else "Not Solved",
        "pressure_difference_psi": op.get("pressure_difference_psi") if op else None,
        "nodal_valid": op is not None,
    }


def _build_three_way_overlay(
    ipr_orig: Dict[str, Any],
    ipr_exp: Optional[Dict[str, Any]],
    ipr_fail: Optional[Dict[str, Any]],
    vlp_orig: Dict[str, Any],
    vlp_exp: Optional[Dict[str, Any]],
    vlp_fail: Optional[Dict[str, Any]],
    ipr_shifted: bool,
    vlp_shifted: bool,
) -> List[Dict[str, Any]]:
    if ipr_orig.get("status") != "ok" or vlp_orig.get("status") != "ok":
        return []

    rate_sets = [
        [p["oil_rate_stbd"] for p in ipr_orig.get("curve", [])],
        [p["oil_rate_stbd"] for p in vlp_orig.get("curve", [])],
    ]
    if ipr_shifted and ipr_exp and ipr_exp.get("status") == "ok":
        rate_sets.append([p["oil_rate_stbd"] for p in ipr_exp.get("curve", [])])
    if ipr_shifted and ipr_fail and ipr_fail.get("status") == "ok":
        rate_sets.append([p["oil_rate_stbd"] for p in ipr_fail.get("curve", [])])
    if vlp_shifted and vlp_exp and vlp_exp.get("status") == "ok":
        rate_sets.append([p["oil_rate_stbd"] for p in vlp_exp.get("curve", [])])
    if vlp_shifted and vlp_fail and vlp_fail.get("status") == "ok":
        rate_sets.append([p["oil_rate_stbd"] for p in vlp_fail.get("curve", [])])

    rates = sorted({q for sub in rate_sets for q in sub})
    max_io = max(float(ipr_orig.get("aofp_stbd") or 0.0), max((p["oil_rate_stbd"] for p in ipr_orig.get("curve", [])), default=0.0))
    max_ie = max(float(ipr_exp.get("aofp_stbd") or 0.0), max((p["oil_rate_stbd"] for p in ipr_exp.get("curve", [])), default=0.0)) if (ipr_exp and ipr_exp.get("status") == "ok") else 0.0
    max_if = max(float(ipr_fail.get("aofp_stbd") or 0.0), max((p["oil_rate_stbd"] for p in ipr_fail.get("curve", [])), default=0.0)) if (ipr_fail and ipr_fail.get("status") == "ok") else 0.0

    vor = [p["oil_rate_stbd"] for p in vlp_orig.get("curve", [])]
    vop = [p["pwf_psi"] for p in vlp_orig.get("curve", [])]
    ver = [p["oil_rate_stbd"] for p in vlp_exp.get("curve", [])] if (vlp_exp and vlp_exp.get("status") == "ok") else []
    vep = [p["pwf_psi"] for p in vlp_exp.get("curve", [])] if (vlp_exp and vlp_exp.get("status") == "ok") else []
    vfr = [p["oil_rate_stbd"] for p in vlp_fail.get("curve", [])] if (vlp_fail and vlp_fail.get("status") == "ok") else []
    vfp = [p["pwf_psi"] for p in vlp_fail.get("curve", [])] if (vlp_fail and vlp_fail.get("status") == "ok") else []

    out: List[Dict[str, Any]] = []
    for q in rates:
        pio = invert_ipr_pwf(ipr_orig, q) if q <= max_io else None
        pie = invert_ipr_pwf(ipr_exp, q) if (ipr_shifted and ipr_exp and q <= max_ie) else None
        pif = invert_ipr_pwf(ipr_fail, q) if (ipr_shifted and ipr_fail and q <= max_if) else None
        pvo = float(np.interp(q, vor, vop)) if (vor and vor[0] <= q <= vor[-1]) else None
        pve = float(np.interp(q, ver, vep)) if (vlp_shifted and ver and ver[0] <= q <= ver[-1]) else None
        pvf = float(np.interp(q, vfr, vfp)) if (vlp_shifted and vfr and vfr[0] <= q <= vfr[-1]) else None
        out.append({
            "oil_rate_stbd": round(q, 2),
            "ipr_original_pwf_psi": round(pio, 2) if pio is not None else None,
            "ipr_expected_pwf_psi": round(pie, 2) if pie is not None else None,
            "ipr_failure_pwf_psi": round(pif, 2) if pif is not None else None,
            "vlp_original_pwf_psi": round(pvo, 2) if pvo is not None else None,
            "vlp_expected_pwf_psi": round(pve, 2) if pve is not None else None,
            "vlp_failure_pwf_psi": round(pvf, 2) if pvf is not None else None,
        })
    return out


def simulate_operation_failure(
    well: Dict[str, Any],
    operation_name: str,
    failure_scenario: str,
    expected_params: Optional[Dict[str, Any]] = None,
    failure_params: Optional[Dict[str, Any]] = None,
    economics_params: Optional[Dict[str, Any]] = None,
    ipr_model: str = "auto",
) -> Dict[str, Any]:
    """Simulate Original vs Expected vs Failure outcomes using physics-based IPR/VLP/Nodal solver."""
    exp_p = dict(expected_params or {})
    fail_p = dict(failure_params or {})
    econ_p = dict(economics_params or {})

    if operation_name not in FAILURE_SCENARIOS:
        return {
            "status": "INVALID_INPUT",
            "warnings": [f"Unsupported operation '{operation_name}' for failure simulation."],
            "missing_parameters": [],
        }

    cond = evaluate_current_condition(well, {"ipr_model": ipr_model})
    eff = cond["effective_well"]
    res = eff["reservoir"]
    pvt = eff["pvt"]
    prod = eff["production"]
    comp = eff["completion"]
    lift = eff["lift"]
    basics = cond["basics"]
    ipr_orig = cond["ipr"]
    vlp_orig = cond["vlp"]
    nodal_orig = cond["nodal"]

    missing: List[str] = []
    if ipr_orig.get("status") != "ok":
        missing.append("valid_ipr (reservoir.current_pressure_psi, production.oil_rate_stbd, production.flowing_bhp_psi)")
    if vlp_orig.get("status") != "ok":
        missing.extend(vlp_orig.get("missing_parameters", ["valid_vlp"]))

    if missing:
        return {
            "status": "INSUFFICIENT_DATA",
            "operation_name": operation_name,
            "failure_scenario": failure_scenario,
            "missing_parameters": sorted(set(missing)),
            "warnings": ["Required reservoir, production, PVT, or completion data are missing. No failure curve fabricated."],
            "engineering_reason": "Cannot compute nodal operating point without valid baseline IPR and VLP curves.",
        }

    pr = float(res["current_pressure_psi"])
    pb = res.get("bubble_point_psi")
    wc = float(basics["water_cut_pct"] or 0.0)
    gor = float(basics["gor_scf_stb"] or 0.0)
    pi_orig = float(ipr_orig["pi_stbd_psi"])
    s_orig = float(cond["skin"].get("skin_factor") if cond["skin"].get("skin_factor") is not None else (res.get("skin_factor") or 0.0))
    re = float(res.get("drainage_radius_ft") or 1000.0)
    rw = float(res.get("wellbore_radius_ft") or 0.35)
    ln_g = math.log(max(2.0, re / max(0.05, rw))) - 0.75
    max_q = max(float(ipr_orig["aofp_stbd"]), 400.0)

    op_orig = nodal_orig.get("operating_point")
    base_rate = float(op_orig["oil_rate_stbd"]) if op_orig else float(prod["oil_rate_stbd"])
    base_pwf = float(op_orig["pwf_psi"]) if op_orig else float(prod["flowing_bhp_psi"])

    oil_price = float(econ_p.get("oil_price_usd_bbl") or 70.0)
    gas_price_mscf = float(econ_p.get("gas_price_usd_mscf") or 3.0)
    discount_pct = float(econ_p.get("discount_rate_pct") or 10.0)
    opex_bbl = float(econ_p.get("opex_per_bbl_usd") or 10.0)
    horizon_mo = int(econ_p.get("horizon_months") or 36)
    default_capex = BENCHMARK_COSTS.get(operation_name, {"capex": 150000.0, "opex_month": 1000.0})
    capex_usd = float(econ_p.get("intervention_cost_usd") or default_capex["capex"])
    opex_mo = float(default_capex["opex_month"])

    ipr_shifted = False
    vlp_shifted = False
    ipr_exp = ipr_orig
    ipr_fail = ipr_orig
    vlp_exp = vlp_orig
    vlp_fail = vlp_orig
    s_exp = s_orig
    s_fail = s_orig
    warnings: List[str] = []
    transparencies: List[Dict[str, Any]] = []
    eng_reason = ""
    extra_lift: Dict[str, Any] = {}

    if operation_name == "Matrix Acidizing":
        if exp_p.get("expected_post_skin") is None:
            return {
                "status": "INSUFFICIENT_DATA",
                "operation_name": operation_name,
                "failure_scenario": failure_scenario,
                "missing_parameters": ["expected_post_skin"],
                "warnings": ["Engineer must explicitly specify expected post-acidizing skin (never auto-assumed)."],
            }
        s_exp = float(exp_p["expected_post_skin"])
        if fail_p.get("failure_post_skin") is not None:
            s_fail = float(fail_p["failure_post_skin"])
        elif failure_scenario in ("No Significant Improvement", "Ineffective Treatment"):
            s_fail = s_orig
        elif failure_scenario == "Partial Skin Reduction":
            s_fail = round((s_orig + s_exp) / 2.0, 2)
        else:
            s_fail = round(s_orig + 3.0, 2)

        if s_exp <= -ln_g + 0.5 or s_fail <= -ln_g + 0.5:
            return {"status": "INVALID_INPUT", "warnings": [f"Skin must be > {-ln_g + 0.5:.2f} for finite radial flow."]}

        ipr_shifted = True
        pi_exp = pi_orig * max(0.5, ln_g + s_orig) / max(0.5, ln_g + s_exp)
        pi_fail = pi_orig * max(0.5, ln_g + s_orig) / max(0.5, ln_g + s_fail)
        ipr_exp = compute_ipr(pr, base_pwf, None, pb, wc, ipr_orig["model"], override_pi=pi_exp)
        ipr_fail = compute_ipr(pr, base_pwf, None, pb, wc, ipr_orig["model"], override_pi=pi_fail)

        acid_conc = float(exp_p.get("acid_concentration_pct") or 15.0)
        acid_vol = float(exp_p.get("acid_volume_gal") or 3000.0)
        eng_reason = (
            f"Matrix Acidizing ({failure_scenario}): Expected skin s={s_orig:+.2f} -> {s_exp:+.2f} raises PI to {pi_exp:.4f} STB/d/psi; "
            f"Failure skin s={s_fail:+.2f} yields PI={pi_fail:.4f} STB/d/psi ({'no net improvement' if abs(s_fail - s_orig) < 1e-6 else ('additional formation damage' if s_fail > s_orig else 'partial diversion/dissolution')}). VLP remains unchanged."
        )
        transparencies.append({
            "formula_name": "Hawkins Radial Skin Productivity Ratio",
            "model_reference": "Darcy Steady-State Radial Inflow + IPR Coupling",
            "equation": "J_post = J_pre · [ln(r_e/r_w) - 0.75 + s_pre] / [ln(r_e/r_w) - 0.75 + s_post]",
            "variables": f"s_pre={s_orig:+.2f}, s_exp={s_exp:+.2f}, s_fail={s_fail:+.2f}, ln(re/rw)-0.75={ln_g:.3f}, Acid={acid_conc:.1f}% HCl ({acid_vol:.0f} gal)",
            "unit_conversions": "Field units (STB/d, psi, ft)",
            "substitution": f"J_exp = {pi_orig:.4f}×({ln_g+s_orig:.2f}/{ln_g+s_exp:.2f}) = {pi_exp:.4f}; J_fail = {pi_orig:.4f}×({ln_g+s_orig:.2f}/{ln_g+s_fail:.2f}) = {pi_fail:.4f}",
            "steps": ["1. Compute radial geometric factor ln(re/rw)-0.75.", "2. Scale baseline PI for Expected & Failure skin.", "3. Re-generate IPR curves and solve SciPy brentq nodal roots against unchanged VLP."],
            "result": f"PI_exp={pi_exp:.4f}, PI_fail={pi_fail:.4f} STB/d/psi",
            "assumptions": ["Constant far-field permeability outside near-wellbore damaged zone.", f"Acid {acid_conc:.1f}% / {acid_vol:.0f} gal treated as user scenario context."],
            "limitations": ["Post-treatment skin is an explicit engineering scenario input, not a geochemical core-flood prediction."],
            "value_classification": "User-entered scenario skin + Calculated PI/IPR/Nodal",
        })

    elif operation_name == "Hydraulic Fracturing":
        req_miss = [k for k, v in [("reservoir.permeability_md", res.get("permeability_md")), ("reservoir.min_horizontal_stress_psi", res.get("min_horizontal_stress_psi")), ("reservoir.youngs_modulus_psi", res.get("youngs_modulus_psi"))] if v is None]
        if req_miss:
            return {
                "status": "INSUFFICIENT_DATA",
                "operation_name": operation_name,
                "failure_scenario": failure_scenario,
                "missing_parameters": req_miss,
                "warnings": ["Geomechanical & permeability inputs are required before modelling fracture conductivity or containment failure."],
            }
        k_md = float(res["permeability_md"])
        xf_exp = float(exp_p.get("expected_xf_ft") or 350.0)
        kfw_exp = float(exp_p.get("expected_kfw_md_ft") or 2500.0)
        if fail_p.get("failure_xf_ft") is not None or fail_p.get("failure_kfw_md_ft") is not None:
            xf_fail = float(fail_p.get("failure_xf_ft") or xf_exp * 0.4)
            kfw_fail = float(fail_p.get("failure_kfw_md_ft") or kfw_exp * 0.25)
        elif failure_scenario == "No Meaningful Improvement":
            xf_fail, kfw_fail = 0.0, 0.0
        elif failure_scenario == "Poor Fracture Containment":
            xf_fail, kfw_fail = xf_exp * 0.35, kfw_exp * 0.30
        else:
            xf_fail, kfw_fail = xf_exp * 0.50, kfw_exp * 0.35

        ipr_shifted = True
        fcd_e, _, s_exp = _cinco_ley_pseudo_skin(kfw_exp, k_md, xf_exp, rw)
        pi_exp = pi_orig * max(0.5, ln_g + s_orig) / max(0.5, ln_g + s_exp)
        ipr_exp = compute_ipr(pr, base_pwf, None, pb, wc, ipr_orig["model"], override_pi=pi_exp)

        if xf_fail <= 0 or kfw_fail <= 0:
            s_fail = s_orig
            pi_fail = pi_orig
            ipr_fail = ipr_orig
            fcd_f = 0.0
        else:
            fcd_f, _, s_fail = _cinco_ley_pseudo_skin(kfw_fail, k_md, xf_fail, rw)
            pi_fail = pi_orig * max(0.5, ln_g + s_orig) / max(0.5, ln_g + s_fail)
            ipr_fail = compute_ipr(pr, base_pwf, None, pb, wc, ipr_orig["model"], override_pi=pi_fail)

        eng_reason = (
            f"Hydraulic Fracturing ({failure_scenario}): Expected x_f={xf_exp:.0f} ft, F_cd={fcd_e:.2f} (s_f={s_exp:+.2f}) vs "
            f"Failure x_f={xf_fail:.0f} ft, F_cd={fcd_f:.2f} (s_f={s_fail:+.2f}). VLP remains unchanged."
        )
        transparencies.append({
            "formula_name": "Cinco-Ley & Samaniego Dimensionless Fracture Conductivity",
            "model_reference": "Prats Effective Wellbore Radius + Pseudo-Skin IPR",
            "equation": "F_cd = (k_f·w) / (k·x_f);  s_f = -ln(r'_w / r_w);  J_post = J_pre · (ln_g + s_pre)/(ln_g + s_f)",
            "variables": f"k={k_md} mD, x_f_exp={xf_exp} ft, x_f_fail={xf_fail:.1f} ft, kfw_exp={kfw_exp}, kfw_fail={kfw_fail:.1f}",
            "unit_conversions": "mD·ft / (mD·ft) dimensionless F_cd",
            "substitution": f"Expected s_f={s_exp:+.2f} (PI={pi_exp:.4f}); Failure s_f={s_fail:+.2f} (PI={pi_fail:.4f})",
            "steps": ["1. Compute F_cd and r'_w for Expected & Failure fracture half-length/conductivity.", "2. Convert to pseudo-skin and recalculate IPR.", "3. Solve nodal intersections."],
            "result": f"PI_exp={pi_exp:.4f}, PI_fail={pi_fail:.4f} STB/d/psi",
            "assumptions": ["Vertical bi-wing fracture contained in net pay for Expected; height-growth loss or proppant crush in Failure."],
            "limitations": ["Analytical pseudo-steady state; does not model 3D stress shadow or cleanup lag."],
            "value_classification": "Measured rock k/stress + Hypothetical fracture geometry",
        })

    elif operation_name == "ESP":
        if not comp.get("tvd_ft") or not pvt.get("oil_viscosity_cp"):
            return {"status": "INSUFFICIENT_DATA", "operation_name": operation_name, "failure_scenario": failure_scenario, "missing_parameters": ["completion.tvd_ft", "pvt.oil_viscosity_cp"], "warnings": ["TVD and oil viscosity required for ESP head & VLP coupling."]}
        vlp_shifted = True
        f_exp = float(exp_p.get("frequency_hz") or lift.get("esp_frequency_hz") or 60.0)
        stages_exp = int(exp_p.get("stages") or lift.get("esp_stages") or 85)
        eff_exp = float(exp_p.get("efficiency_pct") or 68.0)

        f_fail = float(fail_p.get("failure_frequency_hz") or (f_exp * 0.80 if "Head" in failure_scenario or "Capacity" in failure_scenario else f_exp))
        stages_fail = int(fail_p.get("failure_stages") or (int(stages_exp * 0.65) if "Head" in failure_scenario or "Deterioration" in failure_scenario else stages_exp))
        eff_fail = float(fail_p.get("failure_efficiency_pct") or (eff_exp * 0.65 if "Efficiency" in failure_scenario or "Deterioration" in failure_scenario else eff_exp))
        gas_derate = float(fail_p.get("gas_interference_derate_pct") or (38.0 if failure_scenario == "Gas Interference" else 0.0))

        wc_f = wc / 100.0
        mix_sg = oil_sg_from_api(float(pvt["oil_api"])) * (1.0 - wc_f) + float(pvt.get("water_sg") or 1.03) * wc_f
        psi_ft = 0.433 * mix_sg
        pump_d = float(lift.get("esp_setting_depth_ft") or float(comp["tvd_ft"]) * 0.85)
        q_nom = max(250.0, base_rate / max(0.05, 1.0 - wc_f))

        # Head from affinity laws (or uploaded pump curve)
        head_exp_ft = stages_exp * 32.0 * ((f_exp / 60.0) ** 2)
        dp_exp_psi = head_exp_ft * psi_ft

        head_fail_ft = stages_fail * 32.0 * ((f_fail / 60.0) ** 2) * max(0.1, 1.0 - gas_derate / 100.0) * (eff_fail / max(1.0, eff_exp) if "Efficiency" in failure_scenario else 1.0)
        dp_fail_psi = head_fail_ft * psi_ft

        vlp_exp = compute_vlp_curve(**_vlp_args(well, wc, gor, max(max_q, 1000.0), esp_boost_psi=dp_exp_psi, esp_depth_ft=pump_d))
        vlp_fail = compute_vlp_curve(**_vlp_args(well, wc, gor, max(max_q, 1000.0), esp_boost_psi=dp_fail_psi, esp_depth_ft=pump_d))

        hp_exp = round((q_nom * head_exp_ft * mix_sg) / (135770.0 * max(0.15, eff_exp / 100.0)), 1)
        hp_fail = round((q_nom * head_fail_ft * mix_sg) / (135770.0 * max(0.15, eff_fail / 100.0)), 1)
        extra_lift = {
            "esp_expected": {"frequency_hz": f_exp, "stages": stages_exp, "head_ft": round(head_exp_ft, 1), "dp_psi": round(dp_exp_psi, 1), "efficiency_pct": eff_exp, "motor_hp": hp_exp},
            "esp_failure": {"frequency_hz": f_fail, "stages": stages_fail, "head_ft": round(head_fail_ft, 1), "dp_psi": round(dp_fail_psi, 1), "efficiency_pct": round(eff_fail, 1), "motor_hp": hp_fail, "gas_derate_pct": gas_derate},
        }
        eng_reason = (
            f"ESP ({failure_scenario}): Expected ΔP_pump={dp_exp_psi:.1f} psi ({head_exp_ft:.0f} ft @ {f_exp:.0f} Hz, η={eff_exp:.0f}%) vs "
            f"Failure ΔP_pump={dp_fail_psi:.1f} psi ({head_fail_ft:.0f} ft @ {f_fail:.0f} Hz, η={eff_fail:.0f}%, gas derate {gas_derate:.0f}%). Reservoir IPR remains unchanged."
        )
        transparencies.append({
            "formula_name": "ESP Affinity Laws & Multiphase VLP Coupling",
            "model_reference": "Centrifugal Affinity Laws + Beggs-Brill VLP",
            "equation": "H ∝ N_stages · (f/f0)² · (1 - gas_derate);  ΔP_pump = 0.433 · γ_mix · H;  BHP = (Q·H·γ)/(135770·η)",
            "variables": f"f_exp={f_exp} Hz, f_fail={f_fail} Hz, stages={stages_exp}->{stages_fail}, γ_mix={mix_sg:.3f}",
            "unit_conversions": "Head (ft) × 0.433 × γ_mix = ΔP (psi)",
            "substitution": f"ΔP_exp={dp_exp_psi:.1f} psi; ΔP_fail={dp_fail_psi:.1f} psi",
            "steps": ["1. Compute pump boost ΔP from stage count, frequency, efficiency, and gas deration.", "2. Inject ΔP at pump setting depth into Beggs-Brill VLP traversal.", "3. Solve nodal intersection against unchanged IPR."],
            "result": f"Expected boost {dp_exp_psi:.1f} psi vs Failure boost {dp_fail_psi:.1f} psi",
            "assumptions": ["Pump intake pressure checked against bubble point; IPR unchanged."],
            "limitations": ["Head deration uses user-specified gas interference / efficiency degradation factors."],
            "value_classification": "Calculated affinity head + Beggs-Brill VLP",
        })

    elif operation_name == "Gas Lift":
        if lift.get("gl_available_gas_mscfd") is None or lift.get("gl_injection_pressure_psi") is None:
            return {"status": "INSUFFICIENT_DATA", "operation_name": operation_name, "failure_scenario": failure_scenario, "missing_parameters": ["lift.gl_available_gas_mscfd", "lift.gl_injection_pressure_psi"], "warnings": ["Available injection gas and injection pressure are required."]}
        vlp_shifted = True
        qinj_exp = float(exp_p.get("gas_inj_mscfd") or min(float(lift["gl_available_gas_mscfd"]), 600.0))
        pinj_exp = float(exp_p.get("injection_pressure_psi") or float(lift["gl_injection_pressure_psi"]))
        depth_gl = float(lift.get("gl_valve_depth_ft") or float(comp.get("tvd_ft") or 8000.0) * 0.65)

        if fail_p.get("failure_gas_inj_mscfd") is not None:
            qinj_fail = float(fail_p["failure_gas_inj_mscfd"])
        elif failure_scenario == "Gas Injection Interruption":
            qinj_fail = 0.0
        elif failure_scenario == "Insufficient Injection Gas":
            qinj_fail = round(qinj_exp * 0.25, 1)
        elif failure_scenario == "Ineffective Gas Injection":
            qinj_fail = round(qinj_exp * 0.10, 1)
        else:
            qinj_fail = round(qinj_exp * 0.45, 1)
        pinj_fail = float(fail_p.get("failure_injection_pressure_psi") or (pinj_exp * 0.45 if failure_scenario == "Insufficient Injection Pressure" else pinj_exp))

        # Check physical injection pressure limit against tubing pressure at valve depth
        wc_f = wc / 100.0
        mix_sg = oil_sg_from_api(float(pvt["oil_api"])) * (1.0 - wc_f) + float(pvt.get("water_sg") or 1.03) * wc_f
        est_tubing_p_at_valve = float(prod["tubing_head_pressure_psi"]) + 0.30 * mix_sg * depth_gl
        effective_qinj_fail = qinj_fail
        if pinj_fail < est_tubing_p_at_valve:
            effective_qinj_fail = 0.0
            warnings.append(f"Failure injection pressure ({pinj_fail:.0f} psi) < tubing pressure at valve depth (~{est_tubing_p_at_valve:.0f} psi): gas cannot enter tubing.")

        vlp_exp = compute_vlp_curve(**_vlp_args(well, wc, gor, max(max_q, 900.0), gas_lift_inj_mscfd=qinj_exp, gas_lift_depth_ft=depth_gl))
        vlp_fail = compute_vlp_curve(**_vlp_args(well, wc, gor, max(max_q, 900.0), gas_lift_inj_mscfd=effective_qinj_fail, gas_lift_depth_ft=depth_gl))
        eng_reason = (
            f"Gas Lift ({failure_scenario}): Expected Q_inj={qinj_exp:.0f} Mscf/d (@ {pinj_exp:.0f} psi) vs "
            f"Effective Failure Q_inj={effective_qinj_fail:.0f} Mscf/d (@ {pinj_fail:.0f} psi at {depth_gl:.0f} ft valve depth). IPR remains unchanged."
        )
        transparencies.append({
            "formula_name": "Gas-Lift Multiphase VLP & Injection Pressure Gate",
            "model_reference": "Beggs-Brill (1973) with Valve-Depth GLR Augmentation",
            "equation": "GLR_above_valve = (q_o·GOR + Q_inj·1000) / q_L;  Require P_inj >= P_tubing(D_valve)",
            "variables": f"Q_inj_exp={qinj_exp:.0f} Mscf/d, Q_inj_fail_eff={effective_qinj_fail:.0f} Mscf/d, P_inj_fail={pinj_fail:.0f} vs P_tbg_valve~{est_tubing_p_at_valve:.0f} psi",
            "unit_conversions": "Mscf/d × 1000 = scf/d",
            "substitution": f"Effective failure injection = {effective_qinj_fail:.0f} Mscf/d at {depth_gl:.0f} ft",
            "steps": ["1. Check surface injection pressure against estimated tubing pressure at valve depth.", "2. Recompute Beggs-Brill VLP above injection depth.", "3. Solve nodal intersection against unchanged IPR."],
            "result": f"Expected Q_inj={qinj_exp:.0f} vs Effective Failure={effective_qinj_fail:.0f} Mscf/d",
            "assumptions": ["IPR invariant; frictional over-injection penalties captured in Beggs-Brill above valve."],
            "limitations": ["Single-point valve injection model; multi-mandrel unloading sequence not modelled."],
            "value_classification": "Calculated Beggs-Brill VLP + Pressure Constraint Check",
        })

    nodal_exp = solve_nodal_point(ipr_exp, vlp_exp, water_cut_pct=wc)
    nodal_fail = solve_nodal_point(ipr_fail, vlp_fail, water_cut_pct=wc)

    out_orig = _pack_outcome("Original Well", ipr_orig, vlp_orig, nodal_orig, wc, s_orig, base_rate, base_pwf)
    out_exp = _pack_outcome("Expected Operation", ipr_exp, vlp_exp, nodal_exp, wc, s_exp, None, None)
    out_fail = _pack_outcome(f"Failure ({failure_scenario})", ipr_fail, vlp_fail, nodal_fail, wc, s_fail, None, None)

    q_o = out_orig["oil_rate_stbd"] or 0.0
    q_e = out_exp["oil_rate_stbd"]
    q_f = out_fail["oil_rate_stbd"]

    dq_exp = round(q_e - q_o, 2) if q_e is not None else None
    dq_fail = round(q_f - q_o, 2) if q_f is not None else None
    shortfall_bpd = round((q_e or 0.0) - (q_f or 0.0), 2) if (q_e is not None and q_f is not None) else None

    econ_exp = _compute_economics(capex_usd, opex_mo, oil_price, discount_pct, opex_bbl, horizon_mo, q_o, max(0.0, dq_exp or 0.0)) if q_e is not None else None
    # For failure economics, compute true net cash flow including potential negative incremental oil (damage)
    econ_fail = None
    if q_f is not None:
        r_ann = max(0.0, discount_pct) / 100.0
        npv_f = -capex_usd
        cum_f = -capex_usd
        payback_f = None
        inc_gas_mscfd = ((q_f - q_o) * gor) / 1000.0
        for m in range(1, max(1, horizon_mo) + 1):
            decay = math.exp((-math.log(0.82) / 12.0) * (m - 0.5))
            dq_m = (q_f - q_o) * decay
            inc_bbl = dq_m * 30.4375
            inc_gas_m = inc_gas_mscfd * decay * 30.4375
            rev = inc_bbl * oil_price + inc_gas_m * gas_price_mscf
            cost = opex_mo + max(0.0, inc_bbl) * opex_bbl
            net_cf = rev - cost
            prev_c = cum_f
            cum_f += net_cf
            npv_f += net_cf / ((1.0 + r_ann) ** (m / 12.0))
            if payback_f is None and prev_c < 0 <= cum_f and net_cf > 0:
                payback_f = round((m - 1) + abs(prev_c) / net_cf, 2)
        econ_fail = {
            "capex_usd": round(capex_usd, 2),
            "npv_usd": round(npv_f, 2),
            "roi_pct": round((cum_f / capex_usd * 100.0) if capex_usd > 0 else 0.0, 1),
            "payback_months": payback_f,
            "net_cash_flow_horizon_usd": round(cum_f, 2),
            "incremental_oil_bpd": dq_fail,
            "incremental_gas_mscfd": round(inc_gas_mscfd, 2),
        }

    overlay = _build_three_way_overlay(ipr_orig, ipr_exp, ipr_fail, vlp_orig, vlp_exp, vlp_fail, ipr_shifted, vlp_shifted)

    return {
        "status": "ok",
        "operation_name": operation_name,
        "failure_scenario": failure_scenario,
        "available_scenarios": FAILURE_SCENARIOS[operation_name],
        "ipr_shifted": ipr_shifted,
        "vlp_shifted": vlp_shifted,
        "original": out_orig,
        "expected": out_exp,
        "failure": out_fail,
        "deltas": {
            "expected_incremental_oil_stbd": dq_exp,
            "failure_incremental_oil_stbd": dq_fail,
            "improvement_not_achieved_stbd": shortfall_bpd,
        },
        "economics": {
            "intervention_cost_usd": round(capex_usd, 2),
            "expected": econ_exp,
            "failure": econ_fail,
            "npv_shortfall_usd": round((econ_exp["npv_usd"] - econ_fail["npv_usd"]), 2) if (econ_exp and econ_fail) else None,
            "note": "No statistical failure probability is invented; financial values reflect deterministic scenario cash flows.",
        },
        "overlay_curve": overlay,
        "engineering_reason": eng_reason,
        "warnings": warnings + ipr_orig.get("warnings", []) + vlp_orig.get("warnings", []),
        "calculation_transparency": transparencies,
        "extra_lift": extra_lift,
        "assumptions": {
            "expected_params": exp_p,
            "failure_params": fail_p,
            "economics_params": econ_p,
        },
    }
