"""Well Condition Pipeline, Operation Eligibility Screening, Curve Shifts & Economics."""
import copy
import math
from typing import Any, Dict, List, Optional
import numpy as np

from app.physics.fluid_pvt import oil_sg_from_api
from app.physics.inflow import compute_ipr, eval_ipr_rate, invert_ipr_pwf
from app.physics.nodal_solver import solve_nodal_point
from app.physics.outflow import compute_vlp_curve
from app.physics.skin_damage import compute_skin_damage
from app.physics.suitability_explainer import build_suitability_explanation
from app.physics.well_basics import compute_well_basics


BENCHMARK_COSTS = {
    "Matrix Acidizing": {"capex": 140000.0, "opex_month": 500.0},
    "Hydraulic Fracturing": {"capex": 650000.0, "opex_month": 1000.0},
    "Acid Fracturing": {"capex": 380000.0, "opex_month": 800.0},
    "ESP": {"capex": 300000.0, "opex_month": 6500.0},
    "Gas Lift": {"capex": 180000.0, "opex_month": 3500.0},
    "Sucker Rod Pump": {"capex": 120000.0, "opex_month": 2200.0},
    "Workover / Cleanout": {"capex": 85000.0, "opex_month": 0.0},
    "Water Shutoff": {"capex": 125000.0, "opex_month": -400.0},
}


def compute_data_completeness(well: Dict[str, Any]) -> Dict[str, Any]:
    core_checks = [
        ("reservoir.current_pressure_psi", (well.get("reservoir") or {}).get("current_pressure_psi")),
        ("reservoir.permeability_md", (well.get("reservoir") or {}).get("permeability_md")),
        ("reservoir.net_pay_ft", (well.get("reservoir") or {}).get("net_pay_ft")),
        ("reservoir.drainage_radius_ft", (well.get("reservoir") or {}).get("drainage_radius_ft")),
        ("reservoir.wellbore_radius_ft", (well.get("reservoir") or {}).get("wellbore_radius_ft")),
        ("reservoir.bubble_point_psi", (well.get("reservoir") or {}).get("bubble_point_psi")),
        ("reservoir.lithology", (well.get("reservoir") or {}).get("lithology") or None),
        ("pvt.oil_api", (well.get("pvt") or {}).get("oil_api")),
        ("pvt.oil_viscosity_cp", (well.get("pvt") or {}).get("oil_viscosity_cp")),
        ("pvt.oil_fvf_rb_stb", (well.get("pvt") or {}).get("oil_fvf_rb_stb")),
        ("pvt.gas_sg", (well.get("pvt") or {}).get("gas_sg")),
        ("production.oil_rate_stbd", (well.get("production") or {}).get("oil_rate_stbd")),
        ("production.water_rate_stbd", (well.get("production") or {}).get("water_rate_stbd")),
        ("production.gas_rate_scfd", (well.get("production") or {}).get("gas_rate_scfd")),
        ("production.flowing_bhp_psi", (well.get("production") or {}).get("flowing_bhp_psi")),
        ("production.tubing_head_pressure_psi", (well.get("production") or {}).get("tubing_head_pressure_psi")),
        ("completion.tvd_ft", (well.get("completion") or {}).get("tvd_ft") or (well.get("reservoir") or {}).get("tvd_ft")),
        ("completion.tubing_id_in", (well.get("completion") or {}).get("tubing_id_in")),
    ]
    missing = [k for k, v in core_checks if v is None or v == ""]
    score = round(((len(core_checks) - len(missing)) / len(core_checks)) * 100.0, 1)
    return {"completeness_pct": score, "missing_core": missing}


def _vlp_args(well: Dict[str, Any], wc_pct: float, gor: Optional[float], max_q: float) -> Dict[str, Any]:
    res = well.get("reservoir") or {}
    pvt = well.get("pvt") or {}
    prod = well.get("production") or {}
    comp = well.get("completion") or {}
    tvd = comp.get("tvd_ft") or res.get("tvd_ft")
    return {
        "thp_psi": prod.get("tubing_head_pressure_psi"),
        "tubing_id_in": comp.get("tubing_id_in"),
        "tvd_ft": tvd,
        "md_ft": comp.get("measured_depth_ft") or tvd,
        "water_cut_pct": wc_pct,
        "gor_scf_stb": gor,
        "oil_api": pvt.get("oil_api"),
        "oil_viscosity_cp": pvt.get("oil_viscosity_cp"),
        "oil_fvf_rb_stb": pvt.get("oil_fvf_rb_stb"),
        "gas_sg": pvt.get("gas_sg"),
        "water_sg": pvt.get("water_sg") or 1.03,
        "reservoir_temp_f": res.get("temperature_f") or 185.0,
        "roughness_in": comp.get("roughness_in") or 0.0006,
        "gas_viscosity_cp": pvt.get("gas_viscosity_cp"),
        "water_viscosity_cp": pvt.get("water_viscosity_cp"),
        "surface_tension_dynes_cm": pvt.get("surface_tension_dynes_cm"),
        "bubble_point_psi": res.get("bubble_point_psi"),
        "solution_gor_scf_stb": pvt.get("solution_gor_scf_stb"),
        "inclination_deg": comp.get("inclination_deg") or 0.0,
        "max_oil_rate": max_q,
    }


def evaluate_current_condition(well: Dict[str, Any], overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Compute Current Well Condition with optional temporary sensitivity overrides (never mutating stored well)."""
    w = copy.deepcopy(well)
    ov = overrides or {}
    res = w.get("reservoir") or {}
    pvt = w.get("pvt") or {}
    prod = w.get("production") or {}
    comp = w.get("completion") or {}

    pr_base = res.get("current_pressure_psi")
    pwf_base = prod.get("flowing_bhp_psi")
    qo_base = prod.get("oil_rate_stbd")
    k_base = res.get("permeability_md")
    h_base = res.get("net_pay_ft")
    mu_base = pvt.get("oil_viscosity_cp")
    bo_base = pvt.get("oil_fvf_rb_stb")
    re_base = res.get("drainage_radius_ft")
    rw_base = res.get("wellbore_radius_ft")

    base_skin = compute_skin_damage(
        k_base, h_base, pr_base, pwf_base, qo_base, mu_base, bo_base, re_base, rw_base, prod.get("measured_skin")
    )
    s_base = base_skin.get("skin_factor")

    if ov.get("current_pressure_psi") is not None:
        res["current_pressure_psi"] = float(ov["current_pressure_psi"])
    if ov.get("oil_viscosity_cp") is not None:
        pvt["oil_viscosity_cp"] = float(ov["oil_viscosity_cp"])
    if ov.get("tubing_id_in") is not None:
        comp["tubing_id_in"] = float(ov["tubing_id_in"])
    if ov.get("tubing_head_pressure_psi") is not None:
        prod["tubing_head_pressure_psi"] = float(ov["tubing_head_pressure_psi"])

    s_new = float(ov["skin_override"]) if ov.get("skin_override") is not None else s_base
    inflow_perturbed = any(ov.get(k) is not None for k in ("current_pressure_psi", "skin_override", "oil_viscosity_cp"))

    override_pi = None
    if inflow_perturbed and pr_base and pwf_base is not None and qo_base and pr_base > pwf_base:
        ipr_ref = compute_ipr(pr_base, pwf_base, qo_base, res.get("bubble_point_psi"), model_choice=ov.get("ipr_model") or "auto")
        j_base = ipr_ref.get("pi_stbd_psi") or (qo_base / (pr_base - pwf_base))
        scale = 1.0
        if mu_base and pvt.get("oil_viscosity_cp"):
            scale *= (float(mu_base) / float(pvt["oil_viscosity_cp"]))
        if s_base is not None and s_new is not None and re_base and rw_base and float(re_base) > float(rw_base):
            ln_g = math.log(float(re_base) / float(rw_base)) - 0.75
            scale *= max(0.5, ln_g + float(s_base)) / max(0.5, ln_g + float(s_new))
        override_pi = j_base * scale

    basics = compute_well_basics(
        prod.get("oil_rate_stbd"),
        prod.get("water_rate_stbd"),
        prod.get("gas_rate_scfd"),
        res.get("current_pressure_psi"),
        prod.get("flowing_bhp_psi"),
    )
    skin = compute_skin_damage(
        res.get("permeability_md"),
        res.get("net_pay_ft"),
        res.get("current_pressure_psi"),
        prod.get("flowing_bhp_psi"),
        prod.get("oil_rate_stbd"),
        pvt.get("oil_viscosity_cp"),
        pvt.get("oil_fvf_rb_stb"),
        res.get("drainage_radius_ft"),
        res.get("wellbore_radius_ft"),
        s_new if ov.get("skin_override") is not None else prod.get("measured_skin"),
    )
    ipr = compute_ipr(
        res.get("current_pressure_psi"),
        prod.get("flowing_bhp_psi"),
        prod.get("oil_rate_stbd"),
        res.get("bubble_point_psi"),
        basics.get("water_cut_pct") or 0.0,
        model_choice=ov.get("ipr_model") or "auto",
        override_pi=override_pi,
    )
    max_q = max(1000.0, (ipr.get("aofp_stbd") or 800.0) * 1.15)
    vlp = compute_vlp_curve(**_vlp_args(w, basics.get("water_cut_pct") or 0.0, basics.get("gor_scf_stb"), max_q))
    nodal = solve_nodal_point(
        ipr, vlp, prod.get("oil_rate_stbd"), prod.get("flowing_bhp_psi"),
        water_cut_pct=basics.get("water_cut_pct") or 0.0,
    )

    traces = list(basics.get("traces", []))
    for mod in (skin, ipr, vlp, nodal):
        if mod.get("trace"):
            traces.append(mod["trace"])

    return {
        "effective_well": w,
        "quality": compute_data_completeness(w),
        "basics": basics,
        "skin": skin,
        "ipr": ipr,
        "vlp": vlp,
        "nodal": nodal,
        "traces": traces,
        "warnings": list(dict.fromkeys(
            basics.get("warnings", []) + skin.get("warnings", []) + ipr.get("warnings", []) + vlp.get("warnings", []) + nodal.get("warnings", [])
        )),
    }


def screen_all_operations(well: Dict[str, Any], cond: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Evaluate 7 engineering operations independently using explicit conditional rules."""
    res = well.get("reservoir") or {}
    pvt = well.get("pvt") or {}
    prod = well.get("production") or {}
    comp = well.get("completion") or {}
    lift = well.get("lift") or {}
    basics = cond["basics"]
    skin = cond["skin"]
    ipr = cond["ipr"]

    s = skin.get("skin_factor")
    k = res.get("permeability_md")
    h = res.get("net_pay_ft")
    pr = res.get("current_pressure_psi")
    temp = res.get("temperature_f")
    lith = (res.get("lithology") or well.get("formation") or "").strip()
    min_str = (res.get("mineralogy") or "").strip()
    acid_compat = (res.get("acid_compatibility") or "").strip()
    wc = basics.get("water_cut_pct")
    gor = basics.get("gor_scf_stb")
    ql = basics.get("liquid_rate_stbd")
    tvd = comp.get("tvd_ft") or res.get("tvd_ft")
    mu = pvt.get("oil_viscosity_cp")
    tcond = (comp.get("tubing_condition") or "").lower()
    aofp = ipr.get("aofp_stbd")

    results: List[Dict[str, Any]] = []

    def add_op(name: str, cat: str, checked: List[str], sat: List[str], nosat: List[str], miss: List[str], rej: List[str], model: str):
        status = "NOT_SUITABLE" if rej else ("INSUFFICIENT_DATA" if miss else "ELIGIBLE")
        expl = build_suitability_explanation(name, status, well, cond, sat, nosat, miss, rej, model)
        results.append({
            "operation_name": name,
            "category": cat,
            "status": status,
            "suitability_status": expl["suitability_status"],
            "conditions_checked": checked,
            "conditions_satisfied": sat,
            "conditions_not_satisfied": nosat,
            "missing_parameters": miss,
            "rejection_reasons": rej,
            "applicable_model": model,
            "supporting_factors": expl["supporting_factors"],
            "limiting_factors": expl["limiting_factors"],
            "missing_inputs": expl["missing_inputs"],
            "engineering_concerns": expl["engineering_concerns"],
            "conclusion": expl["conclusion"],
        })

    # 1. Matrix Acidizing
    checked = ["Skin > 2.0", "Mineralogy / acid compatibility known", "k >= 0.5 mD", "T <= 300°F", "Tubing intact"]
    sat, nosat, miss, rej = [], [], [], []
    if s is None:
        miss.append("skin_factor")
    elif s <= 2.0:
        m = f"Skin ({s:+.2f}) <= 2.0; no significant near-wellbore damage."
        nosat.append(m); rej.append(m)
    else:
        sat.append(f"Positive skin damage (s = {s:+.2f} > 2.0)")
    if not lith:
        miss.append("reservoir.lithology")
    if not min_str and not acid_compat:
        miss.append("reservoir.mineralogy / acid_compatibility")
    elif "incompatible" in acid_compat.lower():
        m = f"Acid incompatibility flagged ({acid_compat})."
        nosat.append(m); rej.append(m)
    else:
        sat.append(f"Mineralogy/acid compatibility confirmed ({acid_compat or min_str})")
    if k is None:
        miss.append("reservoir.permeability_md")
    elif k < 0.5:
        m = f"Low permeability ({k} mD < 0.5 mD) limits matrix acid injectivity below frac pressure."
        nosat.append(m); rej.append(m)
    else:
        sat.append(f"Permeability k = {k} mD supports matrix injection")
    if temp is not None and temp > 300:
        m = f"Temperature ({temp}°F) > 300°F excess acid corrosion risk."
        nosat.append(m); rej.append(m)
    if "leak" in tcond:
        m = "Tubing leak prevents safe bullhead acid placement."
        nosat.append(m); rej.append(m)
    add_op("Matrix Acidizing", "Stimulation", checked, sat, nosat, miss, rej, "Hawkins/Darcy Skin-Modified Radial Flow")

    # 2. Hydraulic Fracturing
    checked = ["k <= 150 mD", "h >= 5 ft", "Pr >= 500 psi", "WC <= 80%", "Min stress, E, nu supplied"]
    sat, nosat, miss, rej = [], [], [], []
    for fn, fv in [("permeability_md", k), ("net_pay_ft", h), ("current_pressure_psi", pr),
                   ("min_horizontal_stress_psi", res.get("min_horizontal_stress_psi")),
                   ("youngs_modulus_psi", res.get("youngs_modulus_psi")),
                   ("poissons_ratio", res.get("poissons_ratio"))]:
        if fv is None:
            miss.append(f"reservoir.{fn}")
    if k is not None:
        if k > 150.0:
            m = f"High permeability ({k} mD > 150 mD); conventional propped frac not warranted."
            nosat.append(m); rej.append(m)
        else:
            sat.append(f"Permeability ({k} mD <= 150 mD) within screening window")
    if h is not None and h < 5.0:
        m = f"Thin pay ({h} ft < 5 ft) risks poor containment."
        nosat.append(m); rej.append(m)
    if pr is not None and pr < 500.0:
        m = f"Low reservoir pressure ({pr} psi < 500 psi) limits cleanup."
        nosat.append(m); rej.append(m)
    if wc is not None and wc > 80.0:
        m = f"High water cut ({wc}% > 80%) risks frac into water zone."
        nosat.append(m); rej.append(m)
    if not miss and not rej:
        sat.append("Geomechanical stress & elasticity properties supplied")
    add_op("Hydraulic Fracturing", "Stimulation", checked, sat, nosat, miss, rej, "Cinco-Ley & Samaniego Dimensionless Conductivity Fcd")

    # 3. Acid Fracturing
    checked = ["Carbonate lithology", "k <= 15 mD (leakoff control)", "Mineralogy & min stress supplied"]
    sat, nosat, miss, rej = [], [], [], []
    if not lith:
        miss.append("reservoir.lithology")
    elif not any(t in lith.lower() for t in ("carb", "limestone", "dolomite", "chalk")):
        m = f"Formation '{lith}' is non-carbonate; acid cannot etch conductive fracture faces."
        nosat.append(m); rej.append(m)
    else:
        sat.append(f"Carbonate lithology ({lith})")
    if k is None:
        miss.append("reservoir.permeability_md")
    elif k > 15.0:
        m = f"Permeability ({k} mD > 15 mD) causes rapid live-acid leakoff; favors Matrix Acidizing."
        nosat.append(m); rej.append(m)
    else:
        sat.append(f"Permeability ({k} mD) controls leakoff for acid etching")
    if not min_str and not acid_compat:
        miss.append("reservoir.mineralogy / acid_compatibility")
    if res.get("min_horizontal_stress_psi") is None:
        miss.append("reservoir.min_horizontal_stress_psi")
    add_op("Acid Fracturing", "Stimulation", checked, sat, nosat, miss, rej, "Carbonate Acid-Etched Half-Length & Nierode-Kruk Conductivity")

    # 4. ESP
    checked = ["TVD <= 15,000 ft", "mu_o <= 300 cP", "GOR <= 2,000 scf/STB", "Electrical power / pump specs confirmed"]
    sat, nosat, miss, rej = [], [], [], []
    if tvd is None:
        miss.append("completion.tvd_ft")
    elif tvd > 15000.0:
        m = f"TVD ({tvd} ft) > 15,000 ft motor/cable limit."
        nosat.append(m); rej.append(m)
    else:
        sat.append(f"Depth TVD = {tvd} ft within ESP limit")
    if mu is None:
        miss.append("pvt.oil_viscosity_cp")
    elif mu > 300.0:
        m = f"Viscosity ({mu} cP) > 300 cP derates centrifugal stages."
        nosat.append(m); rej.append(m)
    else:
        sat.append(f"Viscosity ({mu} cP) acceptable")
    if gor is not None and gor > 2000.0:
        m = f"GOR ({gor} scf/STB > 2,000) risks gas lock without separator."
        nosat.append(m); rej.append(m)
    has_curve = bool(lift.get("esp_pump_curve") and len(lift["esp_pump_curve"]) >= 4)
    if lift.get("esp_electrical_available") is False:
        m = "Surface electrical power unavailable."
        nosat.append(m); rej.append(m)
    elif lift.get("esp_electrical_available") is None and not has_curve:
        miss.append("lift.esp_electrical_available or esp_pump_curve")
    else:
        sat.append("Surface power & ESP curve/parameters available")
    if ipr.get("status") != "ok":
        miss.append("valid_ipr")
    add_op("ESP", "Artificial Lift", checked, sat, nosat, miss, rej, "ESP Affinity Laws + Beggs-Brill VLP Nodal Coupling")

    # 5. Gas Lift
    checked = ["Available gas >= 150 Mscf/d", "Injection pressure >= 600 psi", "Valid VLP & IPR"]
    sat, nosat, miss, rej = [], [], [], []
    ag = lift.get("gl_available_gas_mscfd")
    ip = lift.get("gl_injection_pressure_psi")
    if ag is None:
        miss.append("lift.gl_available_gas_mscfd")
    elif ag < 150.0:
        m = f"Available gas ({ag} Mscf/d) < 150 Mscf/d minimum."
        nosat.append(m); rej.append(m)
    else:
        sat.append(f"Lift gas available ({ag} Mscf/d)")
    if ip is None:
        miss.append("lift.gl_injection_pressure_psi")
    elif ip < 600.0:
        m = f"Injection pressure ({ip} psi) < 600 psi unloading floor."
        nosat.append(m); rej.append(m)
    else:
        sat.append(f"Injection pressure ({ip} psi) adequate")
    if cond["vlp"].get("status") != "ok":
        miss.append("complete_vlp_inputs")
    add_op("Gas Lift", "Artificial Lift", checked, sat, nosat, miss, rej, "Dynamic Injected GLR Beggs-Brill VLP + Marginal Yield Cutoff")

    # 6. Sucker Rod Pump
    checked = ["TVD <= 10,000 ft", "Liquid rate <= 1,200 BFPD", "Inclination <= 25 deg", "GOR <= 1,500 scf/STB"]
    sat, nosat, miss, rej = [], [], [], []
    if tvd is None:
        miss.append("completion.tvd_ft")
    elif tvd > 10000.0:
        m = f"TVD ({tvd} ft) > 10,000 ft rod stress limit."
        nosat.append(m); rej.append(m)
    else:
        sat.append(f"TVD ({tvd} ft) within rod limit")
    if ql is not None and ql > 1200.0:
        m = f"Liquid rate ({ql} BFPD) > 1,200 BFPD SRP capacity."
        nosat.append(m); rej.append(m)
    inc = comp.get("inclination_deg") or 0.0
    if inc > 25.0:
        m = f"Inclination ({inc} deg) > 25 deg risks rod-tubing wear."
        nosat.append(m); rej.append(m)
    if gor is not None and gor > 1500.0:
        m = f"GOR ({gor} scf/STB) > 1,500 risks gas interference."
        nosat.append(m); rej.append(m)
    if ipr.get("status") != "ok":
        miss.append("valid_ipr")
    add_op("Sucker Rod Pump", "Artificial Lift", checked, sat, nosat, miss, rej, "Positive-Displacement Plunger Equation PD = 0.1166·Dp²·S·N·η")

    # 7. Workover / Cleanout
    checked = ["Tubing restriction, scale buildup, or completion damage recorded"]
    sat, nosat, miss, rej = [], [], [], []
    if not (comp.get("tubing_condition") or "").strip():
        miss.append("completion.tubing_condition")
    elif any(tok in tcond for tok in ("scale", "restriction", "plug", "paraffin", "debris")):
        sat.append(f"Completion condition '{comp.get('tubing_condition')}' indicates remediable wellbore restriction")
    else:
        m = f"Tubing condition is '{comp.get('tubing_condition', 'Good')}'; no restriction model supports VLP cleanout shift."
        nosat.append(m); rej.append(m)
    add_op("Workover / Cleanout", "Workover", checked, sat, nosat, miss, rej, "Clean-Tubing ID & Roughness Restoral VLP Model")

    # 8. Water Shutoff
    checked = ["Water cut >= 35%", "PLT water entry confirmed", "Zonal isolation feasible"]
    sat, nosat, miss, rej = [], [], [], []
    if wc is None:
        miss.append("water_cut")
    elif wc < 35.0:
        m = f"Water cut ({wc:.1f}%) < 35.0%; shutoff not warranted."
        nosat.append(m); rej.append(m)
    else:
        sat.append(f"Elevated water cut ({wc:.1f}%)")
    if prod.get("plt_water_entry_confirmed") is not True:
        miss.append("production.plt_water_entry_confirmed (must confirm thief zone via PLT; high WC alone is insufficient)")
    if comp.get("zonal_isolation_feasible") is not True:
        miss.append("completion.zonal_isolation_feasible")
    add_op("Water Shutoff", "Conformance", checked, sat, nosat, miss, rej, "Hydrostatic Water-Cut Reduction Multiphase VLP Scenario")

    return results


def _cinco_ley_pseudo_skin(kf_w: float, k: float, xf: float, rw: float):
    fcd = max(0.05, kf_w / max(1e-6, k * xf))
    u = math.log(fcd)
    denom = 1.0 + 0.18 * u + 0.064 * (u ** 2) + 0.005 * (u ** 3)
    f_val = max(0.69315, min(4.6, (1.65 - 0.328 * u + 0.116 * (u ** 2)) / max(0.2, denom)))
    rw_eff = max(rw, xf * math.exp(-f_val))
    return fcd, rw_eff, -math.log(rw_eff / rw)


def _compute_economics(
    capex: float,
    opex_mo: float,
    oil_price: float,
    discount_pct: float,
    opex_bbl: float,
    horizon_months: int,
    q_base: float,
    dq0: float,
) -> Dict[str, Any]:
    r_ann = max(0.0, discount_pct) / 100.0
    d_mo = -math.log(0.82) / 12.0  # 18%/yr baseline nominal decay
    npv = -capex
    cum = -capex
    payback = None
    series = [{"month": 0, "cumulative_cf_usd": round(cum, 2), "npv_cum_usd": round(npv, 2)}]

    for m in range(1, max(1, horizon_months) + 1):
        decay = math.exp(-d_mo * (m - 0.5))
        dq_m = max(0.0, dq0 * decay) if (q_base + dq0) * decay >= 15.0 else 0.0
        inc_bbl = dq_m * 30.4375
        net_cf = (inc_bbl * oil_price) - (opex_mo + inc_bbl * opex_bbl)
        prev = cum
        cum += net_cf
        npv += net_cf / ((1.0 + r_ann) ** (m / 12.0))
        if payback is None and prev < 0 <= cum and net_cf > 0:
            payback = round((m - 1) + abs(prev) / net_cf, 2)
        series.append({"month": m, "cumulative_cf_usd": round(cum, 2), "npv_cum_usd": round(npv, 2)})

    roi = (cum / capex * 100.0) if capex > 0 else 0.0
    return {
        "capex_usd": round(capex, 2),
        "npv_usd": round(npv, 2),
        "payback_months": payback,
        "roi_pct": round(roi, 1),
        "cash_flow_series": series,
    }


def simulate_operation_impact(
    well: Dict[str, Any],
    operation_name: Optional[str] = None,
    parameters: Optional[Dict[str, Any]] = None,
    oil_price_usd_bbl: float = 70.0,
    discount_rate_pct: float = 10.0,
    opex_per_bbl_usd: float = 10.0,
    horizon_months: int = 36,
    capex_override_usd: Optional[float] = None,
    ipr_model: str = "auto",
) -> Dict[str, Any]:
    """Compute eligibility + Before-vs-After Curve Shift & Nodal impact for selected operation."""
    cond = evaluate_current_condition(well, {"ipr_model": ipr_model})
    elig_list = screen_all_operations(well, cond)
    elig_map = {e["operation_name"]: e for e in elig_list}
    eligible_ops = [e for e in elig_list if e["status"] == "ELIGIBLE"]

    sel_op = operation_name or (eligible_ops[0]["operation_name"] if eligible_ops else "Matrix Acidizing")
    elig = elig_map.get(sel_op)
    if not elig:
        return {"status": "invalid", "error": f"Unknown operation {sel_op}", "eligibility_list": elig_list}

    ipr_b = cond["ipr"]
    vlp_b = cond["vlp"]
    nodal_b = cond["nodal"]
    skin_b = cond["skin"]
    basics = cond["basics"]

    if elig["status"] != "ELIGIBLE":
        return {
            "status": "blocked",
            "selected_operation": sel_op,
            "eligibility": elig,
            "eligibility_list": elig_list,
            "current_condition": cond,
            "ipr_shifted": False,
            "vlp_shifted": False,
            "reason": f"{sel_op} is {elig['status']}; no curve shift fabricated until prerequisites are satisfied.",
            "overlay_curve": [],
        }

    if ipr_b.get("status") != "ok":
        return {"status": "insufficient_data", "selected_operation": sel_op, "eligibility": elig, "eligibility_list": elig_list, "reason": "Valid baseline IPR required."}

    params = parameters or {}
    res = well.get("reservoir") or {}
    prod = well.get("production") or {}
    pvt = well.get("pvt") or {}
    comp = well.get("completion") or {}
    lift = well.get("lift") or {}

    nat_op = nodal_b.get("operating_point")
    base_rate = nat_op["oil_rate_stbd"] if nat_op else (basics.get("oil_rate_stbd") or 0.0)
    base_pwf = nat_op["pwf_psi"] if nat_op else prod.get("flowing_bhp_psi")
    pr = float(res["current_pressure_psi"])
    pb = res.get("bubble_point_psi")
    wc = basics.get("water_cut_pct") or 0.0
    gor = basics.get("gor_scf_stb") or 350.0
    pi_b = float(ipr_b["pi_stbd_psi"])
    s_pre = float(skin_b.get("skin_factor") or 0.0)

    ipr_after = ipr_b
    vlp_after = vlp_b
    ipr_shifted = False
    vlp_shifted = False
    rep_type = "ipr_vlp_nodal"
    extra: Dict[str, Any] = {}
    after_op_override = None
    post_skin = s_pre
    reason = ""
    eq_trace = None

    max_q = max(1200.0, float(ipr_b["aofp_stbd"]) * 1.15)
    ln_g = math.log(float(res.get("drainage_radius_ft") or 1000.0) / float(res.get("wellbore_radius_ft") or 0.35)) - 0.75

    if sel_op in ("Matrix Acidizing", "Hydraulic Fracturing", "Acid Fracturing"):
        ipr_shifted = True
        vlp_shifted = False
        if sel_op == "Matrix Acidizing":
            is_carb = any(t in (res.get("lithology") or "").lower() for t in ("carb", "limestone", "dolomite"))
            default_s_post = max(-0.5, s_pre * 0.05) if is_carb else max(0.5, s_pre * 0.15)
            post_skin = float(params["target_post_skin"]) if params.get("target_post_skin") is not None else default_s_post
            foi = max(0.5, ln_g + s_pre) / max(0.5, ln_g + post_skin)
            pi_after = pi_b * foi
            reason = f"Matrix acidizing removes skin damage ({s_pre:+.2f} → {post_skin:+.2f}, FOI={foi:.2f}×), shifting IPR rightward; tubing VLP stays unchanged."
            eq_trace = {
                "title": "Matrix Acidizing Skin Shift",
                "equation": "FOI = [ln(r_e/r_w) - 0.75 + s_pre] / [ln(r_e/r_w) - 0.75 + s_post];  J_post = J_pre · FOI",
                "substitution": f"FOI = ({ln_g:.2f} + {s_pre:.2f}) / ({ln_g:.2f} + {post_skin:.2f}) = {foi:.3f};  J_post = {pi_b:.4f} × {foi:.3f} = {pi_after:.4f} STB/d/psi",
            }
        elif sel_op == "Hydraulic Fracturing":
            xf = min(float(params.get("target_xf_ft") or 250.0), float(res.get("drainage_radius_ft") or 1000.0) * 0.85)
            kf_w = float(params.get("proppant_perm_md") or 60000.0) * (float(params.get("frac_width_in") or 0.18) / 12.0)
            fcd, rw_eff, post_skin = _cinco_ley_pseudo_skin(kf_w, float(res["permeability_md"]), xf, float(res.get("wellbore_radius_ft") or 0.35))
            foi = max(0.5, ln_g + s_pre) / max(0.5, ln_g + post_skin)
            pi_after = pi_b * foi
            reason = f"Hydraulic fracture (x_f={xf:.0f} ft, F_cd={fcd:.2f}, s_f={post_skin:+.2f}) increases effective wellbore radius and shifts IPR; VLP stays unchanged."
            eq_trace = {
                "title": "Hydraulic Fracturing (Cinco-Ley)",
                "equation": "F_cd = (k_f·w_f)/(k·x_f);  s_f = -ln(r'_w/r_w);  J_post = J_pre·[(ln_g+s_pre)/(ln_g+s_f)]",
                "substitution": f"F_cd = {kf_w:.0f}/({res['permeability_md']}×{xf:.0f}) = {fcd:.2f}, r'_w={rw_eff:.2f} ft ⇒ s_f={post_skin:.2f}, FOI={foi:.3f}×",
            }
        else:
            k_f = float(res["permeability_md"])
            xf = max(45.0, 175.0 / (1.0 + math.log10(max(1.0, k_f)) * 0.5))
            kf_w = 14000.0
            fcd, rw_eff, post_skin = _cinco_ley_pseudo_skin(kf_w, k_f, xf, float(res.get("wellbore_radius_ft") or 0.35))
            foi = max(0.5, ln_g + s_pre) / max(0.5, ln_g + post_skin)
            pi_after = pi_b * foi
            reason = f"Carbonate acid etching (x_f={xf:.0f} ft, s_f={post_skin:+.2f}) shifts IPR rightward; VLP remains unchanged."
            eq_trace = {
                "title": "Acid Fracturing Productivity",
                "equation": "s_f = -ln(r'_w/r_w);  J_post = J_pre · FOI",
                "substitution": f"Etched x_f={xf:.0f} ft, F_cd={fcd:.2f} ⇒ s_f={post_skin:.2f}, FOI={foi:.3f}×",
            }

        ipr_after = compute_ipr(pr, base_pwf, None, pb, wc, ipr_b["model"], override_pi=pi_after)
        new_max_q = max(max_q, float(ipr_after["aofp_stbd"]) * 0.98)
        if vlp_b.get("status") == "ok" and new_max_q > max_q * 1.05:
            vlp_after = compute_vlp_curve(**_vlp_args(well, wc, gor, new_max_q))

    elif sel_op == "ESP":
        ipr_shifted = False
        vlp_shifted = True
        freq_design = float(lift.get("esp_frequency_hz") or 60.0)
        freq_t = float(params.get("frequency_hz") or freq_design)
        f_ratio = max(0.5, min(1.3, freq_t / max(1.0, freq_design)))
        stages = int(params.get("stages") or lift.get("esp_stages") or 85)
        wc_f = wc / 100.0
        mix_sg = oil_sg_from_api(pvt["oil_api"]) * (1.0 - wc_f) + float(pvt.get("water_sg") or 1.03) * wc_f
        psi_ft = 0.433 * mix_sg

        if lift.get("esp_pump_curve") and len(lift["esp_pump_curve"]) >= 4:
            base_pts = sorted(lift["esp_pump_curve"], key=lambda x: x["flow_stbd"])
            curve_src = "User-Supplied Pump Curve"
        else:
            q_bep = max(350.0, min(6000.0, (ipr_b["aofp_stbd"] / max(0.05, 1.0 - wc_f)) * 0.5))
            base_pts = [
                {"flow_stbd": q_bep * f, "head_ft": max(120.0, stages * 32.0 * (1.28 - 0.28 * (f ** 1.85))), "efficiency_pct": max(15.0, 72.0 * (1.0 - ((f - 1.0) / 0.85) ** 2))}
                for f in (0.2, 0.45, 0.7, 1.0, 1.25)
            ]
            curve_src = "Generic Dimensionless Screening Envelope (No Vendor Curve Uploaded)"

        pump_curve = []
        for p in base_pts:
            qf = p["flow_stbd"] * f_ratio
            hf = p["head_ft"] * (f_ratio ** 2)
            pump_curve.append({
                "flow_stbd": round(qf, 1),
                "head_ft": round(hf, 1),
                "dp_psi": round(hf * psi_ft, 1),
                "efficiency_pct": round(p["efficiency_pct"], 1),
            })

        boost = float(max(pump_curve, key=lambda x: x["efficiency_pct"])["dp_psi"])
        q_arr = [x["flow_stbd"] for x in pump_curve]
        dp_arr = [x["dp_psi"] for x in pump_curve]
        s_depth = float(lift.get("esp_setting_depth_ft") or ((comp.get("measured_depth_ft") or res.get("tvd_ft") or 8000.0) * 0.82))
        n_esp = None
        for _ in range(4):
            vlp_after = compute_vlp_curve(**_vlp_args(well, wc, gor, max_q), esp_boost_psi=boost, esp_depth_ft=s_depth)
            n_esp = solve_nodal_point(ipr_b, vlp_after, water_cut_pct=wc)
            if n_esp.get("operating_point"):
                ql_op = n_esp["operating_point"]["oil_rate_stbd"] / max(0.05, 1.0 - wc_f)
                nb = float(np.interp(ql_op, q_arr, dp_arr))
                if abs(nb - boost) < 1.0:
                    boost = nb
                    break
                boost = nb
        op_esp = n_esp.get("operating_point") if n_esp else None
        op_liq_esp = (op_esp["oil_rate_stbd"] / max(0.05, 1.0 - wc_f)) if op_esp else None
        eff_op = float(np.interp(op_liq_esp, q_arr, [x["efficiency_pct"] for x in pump_curve])) if op_liq_esp else None
        head_op = float(np.interp(op_liq_esp, q_arr, [x["head_ft"] for x in pump_curve])) if op_liq_esp else None
        hp_op = round((op_liq_esp * head_op * mix_sg) / (135775.0 * max(0.05, (eff_op or 60.0) / 100.0)), 2) if (op_liq_esp and head_op) else None
        extra["pump_curve"] = pump_curve
        extra["esp_curve_source"] = curve_src
        extra["esp_operating_point"] = {
            "liquid_rate_stbd": round(op_liq_esp, 1) if op_liq_esp else None,
            "head_ft": round(head_op, 1) if head_op else None,
            "dp_psi": round(boost, 1),
            "efficiency_pct": round(eff_op, 1) if eff_op else None,
            "motor_power_hp": hp_op,
            "frequency_hz": freq_t,
            "setting_depth_ft": round(s_depth, 0),
        }
        reason = f"ESP adds {boost:.1f} psi centrifugal pressure boost at {s_depth:.0f} ft, shifting outflow VLP downward; reservoir IPR stays strictly unchanged."
        eq_trace = {
            "title": "ESP Affinity & Outflow Shift",
            "equation": "Q_f = Q_0(f/f_0);  H_f = H_0(f/f_0)²;  ΔP_pump = 0.433 · γ_mix · H_f",
            "substitution": f"ΔP_pump = {boost:.1f} psi ({head_op or 0:.0f} ft head, η={eff_op or 0:.1f}%, {hp_op or 0:.1f} HP) at {s_depth:.0f} ft ({freq_t:.0f} Hz, {curve_src})",
        }

    elif sel_op == "Gas Lift":
        ipr_shifted = False
        vlp_shifted = True
        avail = float(lift.get("gl_available_gas_mscfd") or 800.0)
        q_inj_req = float(params.get("injection_rate_mscfd") or min(600.0, avail))
        q_inj = min(avail, q_inj_req)
        inj_d = float(lift.get("gl_injection_depth_ft") or ((comp.get("measured_depth_ft") or res.get("tvd_ft") or 8000.0) * 0.72))

        gl_sweep = []
        gl_vlp_family = {}
        rates_to_run = sorted(set([0.0, avail * 0.35, avail * 0.7, avail, q_inj]))
        for gi in rates_to_run:
            vg = compute_vlp_curve(**_vlp_args(well, wc, gor, max_q), gas_lift_inj_mscfd=gi, gas_lift_depth_ft=inj_d, n_points=30)
            ng = solve_nodal_point(ipr_b, vg, water_cut_pct=wc)
            gl_sweep.append({
                "gas_injection_mscfd": round(gi, 1),
                "oil_rate_stbd": ng["operating_point"]["oil_rate_stbd"] if ng.get("operating_point") else 0.0,
            })
            if gi in (0.0, round(avail * 0.5, 1), q_inj, avail):
                gl_vlp_family[f"{int(round(gi))} Mscf/d"] = vg.get("curve", [])
        vlp_after = compute_vlp_curve(**_vlp_args(well, wc, gor, max_q), gas_lift_inj_mscfd=q_inj, gas_lift_depth_ft=inj_d)
        extra["gas_lift_curve"] = gl_sweep
        extra["gas_lift_vlp_family"] = gl_vlp_family
        reason = f"Injecting {q_inj:.0f} Mscf/d gas above {inj_d:.0f} ft lightens tubing hydrostatic head and shifts VLP downward; reservoir IPR stays unchanged."
        eq_trace = {
            "title": "Gas Lift Dynamic GLR Shift",
            "equation": "GLR_above_valve(q_L) = GLR_form + (1000 · Q_g,inj) / q_L",
            "substitution": f"Q_g,inj = {q_inj:.0f} Mscf/d (cap {avail:.0f} Mscf/d) injected at {inj_d:.0f} ft",
        }

    elif sel_op == "Sucker Rod Pump":
        ipr_shifted = False
        vlp_shifted = False
        rep_type = "pump_capacity_vs_inflow"
        dp = float(lift.get("srp_plunger_diameter_in") or 1.75)
        st = float(lift.get("srp_stroke_length_in") or 120.0)
        spm = float(params.get("spm") or lift.get("srp_spm") or 8.0)
        eta = float(lift.get("srp_efficiency_pct") or 75.0)
        wc_f = wc / 100.0
        mix_sg = oil_sg_from_api(pvt.get("oil_api") or 32.0) * (1.0 - wc_f) + float(pvt.get("water_sg") or 1.03) * wc_f
        min_pwf = min(pr * 0.9, 180.0 + float(prod.get("tubing_head_pressure_psi") or 100.0) * 0.4)
        q_in_oil = eval_ipr_rate(ipr_b, min_pwf) or 0.0
        pd_liq = 0.1166 * (dp ** 2) * st * spm * (eta / 100.0)
        op_oil = min(pd_liq * (1.0 - wc_f), q_in_oil)
        op_pwf = invert_ipr_pwf(ipr_b, op_oil) or min_pwf
        after_op_override = {"oil_rate_stbd": round(op_oil, 2), "pwf_psi": round(op_pwf, 2), "solver": "Displacement vs Inflow"}
        extra["capacity_curve"] = [
            {
                "spm": sp_i,
                "pump_oil_stbd": round(0.1166 * (dp ** 2) * st * sp_i * (eta / 100.0) * (1.0 - wc_f), 2),
                "inflow_limit_stbd": round(q_in_oil, 2),
                "achievable_oil_stbd": round(min(0.1166 * (dp ** 2) * st * sp_i * (eta / 100.0) * (1.0 - wc_f), q_in_oil), 2),
            }
            for sp_i in sorted(set([4.0, 6.0, 8.0, 10.0, 12.0, spm]))
        ]
        reason = "SRP uses positive-displacement plunger capacity vs inflow at minimum submergence pressure rather than a centrifugal ESP-style VLP curve; reservoir IPR remains unchanged."
        eq_trace = {
            "title": "Sucker Rod Pump Displacement",
            "equation": "PD_liq = 0.1166 · D_p² · S · N · (η_v / 100);  q_op = min(PD_oil, q_inflow(P_wf,min))",
            "substitution": f"PD_liq = 0.1166 × {dp}² × {st} × {spm} × {eta/100:.2f} = {pd_liq:.1f} BFPD ⇒ q_o = {op_oil:.2f} STB/d",
        }

    elif sel_op == "Workover / Cleanout":
        ipr_shifted = False
        tid_b = float(comp.get("tubing_id_in") or 2.441)
        clean_tid = float(params.get("restored_tubing_id_in") or (tid_b * 1.15))
        vlp_shifted = True
        args_clean = _vlp_args(well, wc, gor, max_q)
        args_clean["tubing_id_in"] = clean_tid
        args_clean["roughness_in"] = 0.0006
        vlp_after = compute_vlp_curve(**args_clean)
        reason = f"Workover cleanout restores effective tubing ID ({tid_b:.3f} → {clean_tid:.3f} in) and reduces wall roughness, shifting VLP friction losses downward; reservoir IPR remains unchanged."
        eq_trace = {
            "title": "Workover Cleanout VLP Restoral",
            "equation": "ΔP_fric ∝ f_tp · v_m² / D_tubing",
            "substitution": f"Effective tubing ID restored from {tid_b:.3f} in to {clean_tid:.3f} in (ε = 0.0006 in)",
        }
        wc_after = wc

    else:  # Water Shutoff (never assumes automatic WC drop without user scenario assumption)
        ipr_shifted = False
        red_pct = float(params.get("water_reduction_pct") or 0.0)
        red_pct = max(0.0, min(90.0, red_pct))
        qw_new = float(prod.get("water_rate_stbd") or 0.0) * (1.0 - red_pct / 100.0)
        qo_cur = float(prod.get("oil_rate_stbd") or base_rate or 1.0)
        wc_after = (qw_new / max(1e-6, qo_cur + qw_new)) * 100.0
        vlp_shifted = red_pct > 0.0
        if vlp_shifted:
            vlp_after = compute_vlp_curve(**_vlp_args(well, wc_after, gor, max_q))
            reason = f"User-entered zonal water reduction ({red_pct:.0f}%) lowers water cut ({wc:.1f}% → {wc_after:.1f}%), lightening tubing hydrostatic head."
        else:
            reason = "Water cut is not automatically assumed to drop; enter a validated zonal Water Reduction (%) scenario to evaluate VLP shift."
        eq_trace = {
            "title": "Water Shutoff Zonal Water-Cut Scenario",
            "equation": "WC_after = [q_w·(1 - R)] / [q_o + q_w·(1 - R)] × 100",
            "substitution": f"R = {red_pct:.0f}% (User Scenario Assumption) ⇒ WC: {wc:.1f}% → {wc_after:.1f}%",
        }

    wc_final = wc_after if sel_op in ("Workover / Cleanout", "Water Shutoff") else wc
    nodal_after = (
        {"status": "ok", "operating_point": after_op_override, "convergence_status": "Positive-Displacement Match"}
        if after_op_override
        else solve_nodal_point(ipr_after, vlp_after, water_cut_pct=wc_final)
    )
    new_op = nodal_after.get("operating_point") or {
        "oil_rate_stbd": round(eval_ipr_rate(ipr_after, base_pwf or 0.0) or base_rate, 2),
        "pwf_psi": base_pwf,
    }
    dq = round(new_op["oil_rate_stbd"] - base_rate, 2)
    uplift_pct = round((dq / max(1.0, base_rate)) * 100.0, 1) if base_rate > 0 else 0.0

    q_liq_before = round(base_rate / max(0.01, 1.0 - wc / 100.0), 2) if base_rate is not None else None
    q_liq_after = round(new_op["oil_rate_stbd"] / max(0.01, 1.0 - wc_final / 100.0), 2) if new_op.get("oil_rate_stbd") is not None else None
    d_liq = round(q_liq_after - q_liq_before, 2) if (q_liq_after is not None and q_liq_before is not None) else None
    d_wc = round(wc_final - wc, 2)
    d_pwf = round((new_op.get("pwf_psi") or 0.0) - (base_pwf or 0.0), 2) if (new_op.get("pwf_psi") is not None and base_pwf is not None) else None
    d_skin = round(post_skin - s_pre, 3)
    d_pi = round(float(ipr_after["pi_stbd_psi"]) - pi_b, 4)

    # Build unified overlay curve
    overlay = []
    if rep_type == "ipr_vlp_nodal" and vlp_b.get("status") == "ok":
        v_after_pts = vlp_after.get("curve", []) if vlp_shifted else []
        rates = sorted(set(
            [p["oil_rate_stbd"] for p in ipr_b["curve"]]
            + ([p["oil_rate_stbd"] for p in ipr_after["curve"]] if ipr_shifted else [])
            + [p["oil_rate_stbd"] for p in vlp_b["curve"]]
            + [p["oil_rate_stbd"] for p in v_after_pts]
        ))
        max_ib = max(float(ipr_b["aofp_stbd"]), max((p["oil_rate_stbd"] for p in ipr_b["curve"]), default=0.0))
        max_ia = max(float(ipr_after["aofp_stbd"]), max((p["oil_rate_stbd"] for p in ipr_after["curve"]), default=0.0))
        vbr = [p["oil_rate_stbd"] for p in vlp_b["curve"]]; vbp = [p["pwf_psi"] for p in vlp_b["curve"]]
        var = [p["oil_rate_stbd"] for p in vlp_after["curve"]]; vap = [p["pwf_psi"] for p in vlp_after["curve"]]
        for q in rates:
            pib = invert_ipr_pwf(ipr_b, q) if q <= max_ib else None
            pia = invert_ipr_pwf(ipr_after, q) if (ipr_shifted and q <= max_ia) else None
            pvb = float(np.interp(q, vbr, vbp)) if (vbr and vbr[0] <= q <= vbr[-1]) else None
            pva = float(np.interp(q, var, vap)) if (vlp_shifted and var and var[0] <= q <= var[-1]) else None
            overlay.append({
                "oil_rate_stbd": round(q, 2),
                "ipr_before_pwf_psi": round(pib, 2) if pib is not None else None,
                "ipr_after_pwf_psi": round(pia, 2) if pia is not None else None,
                "vlp_before_pwf_psi": round(pvb, 2) if pvb is not None else None,
                "vlp_after_pwf_psi": round(pva, 2) if pva is not None else None,
            })

    cost_cfg = BENCHMARK_COSTS.get(sel_op, {"capex": 150000.0, "opex_month": 1000.0})
    capex_used = float(capex_override_usd) if capex_override_usd is not None else cost_cfg["capex"]
    econ = _compute_economics(capex_used, cost_cfg["opex_month"], oil_price_usd_bbl, discount_rate_pct, opex_per_bbl_usd, horizon_months, base_rate, max(0.0, dq))

    return {
        "status": "ok",
        "selected_operation": sel_op,
        "eligibility": elig,
        "eligibility_list": elig_list,
        "representation_type": rep_type,
        "ipr_shifted": ipr_shifted,
        "vlp_shifted": vlp_shifted,
        "reason": reason,
        "equation_trace": eq_trace,
        "before": {
            "oil_rate_stbd": round(base_rate, 2),
            "liquid_rate_stbd": q_liq_before,
            "water_cut_pct": round(wc, 2),
            "pwf_psi": base_pwf,
            "pi_stbd_psi": pi_b,
            "skin": round(s_pre, 3),
            "aofp_stbd": ipr_b["aofp_stbd"],
        },
        "after": {
            "oil_rate_stbd": new_op["oil_rate_stbd"],
            "liquid_rate_stbd": q_liq_after,
            "water_cut_pct": round(wc_final, 2),
            "pwf_psi": new_op["pwf_psi"],
            "pi_stbd_psi": ipr_after["pi_stbd_psi"],
            "skin": round(post_skin, 3),
            "aofp_stbd": ipr_after["aofp_stbd"],
        },
        "differences": {
            "oil_rate_stbd": dq,
            "liquid_rate_stbd": d_liq,
            "water_cut_pct": d_wc,
            "pwf_psi": d_pwf,
            "skin": d_skin,
            "pi_stbd_psi": d_pi,
        },
        "nodal_before": nodal_b,
        "nodal_after": nodal_after,
        "incremental_oil_stbd": dq,
        "uplift_pct": uplift_pct,
        "overlay_curve": overlay,
        "extra_curves": extra,
        "economics": econ,
        "current_condition": cond,
        "disclaimer": "Simulated screening prediction from analytical/empirical models; validate field execution parameters prior to deployment.",
    }
