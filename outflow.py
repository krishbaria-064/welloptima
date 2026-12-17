"""Vertical Lift Performance (VLP): Segmented Beggs & Brill (1973) Multiphase Traversal."""
import math
from typing import Any, Dict, List, Optional
import numpy as np
from app.physics.fluid_pvt import (
    haaland_friction_factor,
    local_gas_density_lb_ft3,
    local_gas_fvf_cf_scf,
    oil_sg_from_api,
    papay_z_factor,
)


def beggs_brill_traverse(
    thp_psi: float,
    tubing_id_in: float,
    tvd_ft: float,
    md_ft: float,
    oil_rate_stbd: float,
    water_cut_pct: float,
    gor_scf_stb: float,
    oil_api: float,
    oil_viscosity_cp: float,
    oil_fvf_rb_stb: float,
    gas_sg: float,
    water_sg: float = 1.03,
    reservoir_temp_f: float = 185.0,
    surface_temp_f: float = 85.0,
    roughness_in: float = 0.0006,
    gas_viscosity_cp: Optional[float] = 0.016,
    water_viscosity_cp: Optional[float] = 0.6,
    surface_tension_dynes_cm: Optional[float] = 28.0,
    bubble_point_psi: Optional[float] = None,
    solution_gor_scf_stb: Optional[float] = None,
    inclination_deg: Optional[float] = None,
    esp_boost_psi: float = 0.0,
    esp_depth_ft: Optional[float] = None,
    gas_lift_inj_mscfd: float = 0.0,
    gas_lift_depth_ft: Optional[float] = None,
    n_seg: int = 30,
) -> Dict[str, Any]:
    """March from surface THP to bottom-hole MD using Beggs & Brill (1973)."""
    d_ft = float(tubing_id_in) / 12.0
    area = math.pi * (d_ft ** 2) / 4.0
    rel_rough = float(roughness_in) / max(0.1, float(tubing_id_in))

    wc_f = max(0.0, min(0.99, float(water_cut_pct) / 100.0))
    q_liq = float(oil_rate_stbd) / max(0.01, 1.0 - wc_f)
    q_wat = q_liq * wc_f

    rho_o = oil_sg_from_api(oil_api) * 62.4
    rho_w = float(water_sg or 1.03) * 62.4
    mu_g = float(gas_viscosity_cp or 0.016)
    mu_w = float(water_viscosity_cp or 0.6)
    sigma_dynes = max(5.0, float(surface_tension_dynes_cm or 28.0))

    cos_geom = min(1.0, max(0.1, float(tvd_ft) / max(float(tvd_ft), float(md_ft))))
    if inclination_deg is not None and float(inclination_deg) > 0 and abs(float(tvd_ft) - float(md_ft)) < 1.0:
        cos_inc = max(0.1, math.cos(math.radians(min(84.0, float(inclination_deg)))))
    else:
        cos_inc = cos_geom
    theta_rad = math.asin(cos_inc)

    dl = float(md_ft) / n_seg
    p_curr = max(14.7, float(thp_psi))
    tot_hh = tot_fr = tot_acc = 0.0
    esp_done = False
    gl_d = float(gas_lift_depth_ft) if gas_lift_depth_ft else float(md_ft) * 0.72
    pump_d = float(esp_depth_ft) if esp_depth_ft else float(md_ft) * 0.85

    inj_glr = (float(gas_lift_inj_mscfd) * 1000.0 / max(1.0, q_liq)) if gas_lift_inj_mscfd > 0 else 0.0
    pb_ref = float(bubble_point_psi) if bubble_point_psi and float(bubble_point_psi) > 50 else 2200.0
    rs_ref = float(solution_gor_scf_stb) if solution_gor_scf_stb is not None else float(gor_scf_stb)

    for seg in range(n_seg):
        d_mid = (seg + 0.5) * dl
        t_degf = surface_temp_f + (d_mid / max(1.0, float(md_ft))) * (reservoir_temp_f - surface_temp_f)
        eff_gor = float(gor_scf_stb) + (inj_glr / max(0.01, 1.0 - wc_f) if (inj_glr > 0 and d_mid <= gl_d) else 0.0)

        p_psia = p_curr + 14.7
        z = papay_z_factor(p_psia, t_degf, gas_sg)
        bg = local_gas_fvf_cf_scf(p_psia, t_degf, z)
        rs_cap = min(eff_gor, rs_ref)
        rs_est = min(eff_gor, rs_cap * min(1.0, p_psia / pb_ref))
        free_gas = max(0.0, (eff_gor - rs_est) * float(oil_rate_stbd))

        bo_loc = max(1.0, 1.0 + (float(oil_fvf_rb_stb) - 1.0) * (rs_est / max(1.0, rs_cap)))
        q_l_cfs = max(1e-6, ((float(oil_rate_stbd) * bo_loc + q_wat * 1.02) * 5.615) / 86400.0)
        q_g_cfs = (free_gas * bg) / 86400.0

        v_sl = q_l_cfs / area
        v_sg = q_g_cfs / area
        v_m = max(0.05, v_sl + v_sg)
        lam_l = max(0.01, min(1.0, v_sl / v_m))

        rho_l = (rho_o * (1.0 - wc_f) / bo_loc) + (rho_w * wc_f)
        rho_g = local_gas_density_lb_ft3(p_psia, t_degf, gas_sg, z)

        n_fr = (v_m ** 2) / (32.174 * d_ft)
        l1 = 316.0 * (lam_l ** 0.302)
        l2 = 0.0009252 * (lam_l ** -2.4684)
        l3 = 0.10 * (lam_l ** -1.4516)
        l4 = 0.5 * (lam_l ** -6.738)

        if (lam_l < 0.01 and n_fr < l1) or (lam_l >= 0.01 and n_fr < l2):
            regime, a, b, c = "segregated", 0.98, 0.4846, 0.0868
        elif lam_l >= 0.01 and l2 <= n_fr <= l3:
            regime, a, b, c = "transition", 0.845, 0.5351, 0.0173
        elif (0.01 <= lam_l < 0.4 and l3 < n_fr <= l1) or (lam_l >= 0.4 and l3 < n_fr <= l4):
            regime, a, b, c = "intermittent", 0.845, 0.5351, 0.0173
        else:
            regime, a, b, c = "distributed", 1.065, 0.5824, 0.0609

        hl0 = max(lam_l, min(1.0, a * (lam_l ** b) / max(1e-4, n_fr ** c)))
        if regime == "distributed":
            psi = 1.0
        else:
            # Beggs & Brill (1973) oilfield liquid velocity number: rho_L in lbm/ft3, sigma in dynes/cm
            n_lv = 1.938 * v_sl * ((rho_l / sigma_dynes) ** 0.25)
            d_c, e_c, f_c, g_c = (0.011, -3.768, 3.539, -1.614) if regime == "segregated" else (2.96, 0.305, -0.4473, 0.0978)
            c_inc = max(0.0, (1.0 - lam_l) * math.log(max(1e-6, d_c * (lam_l ** e_c) * (max(0.05, n_lv) ** f_c) * (max(1e-4, n_fr) ** g_c))))
            psi = 1.0 + c_inc * (math.sin(1.8 * theta_rad) - 0.333 * (math.sin(1.8 * theta_rad) ** 3))

        hl = max(lam_l, min(1.0, hl0 * psi))
        rho_s = rho_l * hl + rho_g * (1.0 - hl)
        rho_ns = rho_l * lam_l + rho_g * (1.0 - lam_l)

        mu_l = float(oil_viscosity_cp) * (1.0 - wc_f) + mu_w * wc_f
        mu_ns = mu_l * lam_l + mu_g * (1.0 - lam_l)
        re_ns = (rho_ns * v_m * d_ft) / max(1e-6, mu_ns * 0.000672)
        f_ns = haaland_friction_factor(re_ns, rel_rough)

        y = lam_l / max(1e-4, hl ** 2)
        if 1.0 < y < 1.2:
            s_exp = math.log(max(1e-6, 2.2 * y - 1.2))
        else:
            ln_y = math.log(max(1e-6, y))
            s_exp = max(-2.0, min(3.5, ln_y / (-0.0523 + 3.182 * ln_y - 0.8725 * (ln_y ** 2) + 0.01853 * (ln_y ** 4))))
        f_tp = f_ns * math.exp(s_exp)

        dp_hh = (rho_s * cos_inc * dl) / 144.0
        dp_fr = (f_tp * rho_ns * (v_m ** 2) * dl) / (2.0 * 32.174 * d_ft * 144.0)
        e_k = min(0.5, (rho_s * v_m * v_sg) / (32.174 * p_psia * 144.0))
        dp_ac = ((dp_hh + dp_fr) * e_k) / max(0.5, 1.0 - e_k)

        tot_hh += dp_hh
        tot_fr += dp_fr
        tot_acc += dp_ac
        p_curr += dp_hh + dp_fr + dp_ac

        if esp_boost_psi > 0 and not esp_done and (seg + 1) * dl >= pump_d:
            p_curr = max(14.7, p_curr - float(esp_boost_psi))
            esp_done = True

    return {
        "required_pwf_psi": round(p_curr, 2),
        "hydrostatic_psi": round(tot_hh, 2),
        "friction_psi": round(tot_fr, 2),
        "acceleration_psi": round(tot_acc, 2),
        "total_dp_psi": round(tot_hh + tot_fr + tot_acc - (float(esp_boost_psi) if esp_done else 0.0), 2),
    }


def compute_vlp_curve(
    thp_psi: Optional[float],
    tubing_id_in: Optional[float],
    tvd_ft: Optional[float],
    md_ft: Optional[float],
    water_cut_pct: Optional[float],
    gor_scf_stb: Optional[float],
    oil_api: Optional[float],
    oil_viscosity_cp: Optional[float],
    oil_fvf_rb_stb: Optional[float],
    gas_sg: Optional[float],
    water_sg: float = 1.03,
    reservoir_temp_f: float = 185.0,
    roughness_in: float = 0.0006,
    gas_viscosity_cp: Optional[float] = None,
    water_viscosity_cp: Optional[float] = None,
    surface_tension_dynes_cm: Optional[float] = None,
    bubble_point_psi: Optional[float] = None,
    solution_gor_scf_stb: Optional[float] = None,
    inclination_deg: Optional[float] = None,
    max_oil_rate: float = 2000.0,
    esp_boost_psi: float = 0.0,
    esp_depth_ft: Optional[float] = None,
    gas_lift_inj_mscfd: float = 0.0,
    gas_lift_depth_ft: Optional[float] = None,
    n_points: int = 40,
) -> Dict[str, Any]:
    missing = [
        k for k, v in [
            ("production.tubing_head_pressure_psi", thp_psi),
            ("completion.tubing_id_in", tubing_id_in),
            ("completion.tvd_ft", tvd_ft),
            ("pvt.oil_api", oil_api),
            ("pvt.oil_viscosity_cp", oil_viscosity_cp),
            ("pvt.oil_fvf_rb_stb", oil_fvf_rb_stb),
            ("pvt.gas_sg", gas_sg),
        ]
        if v is None
    ]
    if missing:
        return {"status": "insufficient_data", "missing_inputs": missing, "warnings": [f"Cannot calculate VLP: missing {', '.join(missing)}"], "curve": []}

    md = float(md_ft) if (md_ft is not None and float(md_ft) >= float(tvd_ft)) else float(tvd_ft)
    wc = float(water_cut_pct or 0.0)
    wc_f = max(0.0, min(0.99, wc / 100.0))
    gor = float(gor_scf_stb) if gor_scf_stb is not None else float(solution_gor_scf_stb or 350.0)

    assumptions = ["Beggs & Brill (1973) 30-segment multiphase correlation with Haaland friction factor and linear geothermal temperature profile."]
    if gas_viscosity_cp is None:
        assumptions.append("Gas viscosity defaulted to 0.016 cP (not provided).")
    if water_viscosity_cp is None:
        assumptions.append("Water viscosity defaulted to 0.60 cP (not provided).")
    if surface_tension_dynes_cm is None:
        assumptions.append("Interfacial surface tension defaulted to 28 dynes/cm (not provided).")

    q_start = max(2.0, min(15.0, max_oil_rate * 0.005))
    rates = np.linspace(q_start, max(80.0, max_oil_rate), n_points)
    curve = []
    for q in rates:
        res = beggs_brill_traverse(
            thp_psi=float(thp_psi), tubing_id_in=float(tubing_id_in), tvd_ft=float(tvd_ft), md_ft=md,
            oil_rate_stbd=float(q), water_cut_pct=wc, gor_scf_stb=gor,
            oil_api=float(oil_api), oil_viscosity_cp=float(oil_viscosity_cp), oil_fvf_rb_stb=float(oil_fvf_rb_stb),
            gas_sg=float(gas_sg), water_sg=water_sg, reservoir_temp_f=reservoir_temp_f,
            roughness_in=roughness_in, gas_viscosity_cp=gas_viscosity_cp or 0.016,
            water_viscosity_cp=water_viscosity_cp or 0.6,
            surface_tension_dynes_cm=surface_tension_dynes_cm or 28.0,
            bubble_point_psi=bubble_point_psi, solution_gor_scf_stb=solution_gor_scf_stb,
            inclination_deg=inclination_deg, esp_boost_psi=esp_boost_psi, esp_depth_ft=esp_depth_ft,
            gas_lift_inj_mscfd=gas_lift_inj_mscfd, gas_lift_depth_ft=gas_lift_depth_ft,
        )
        q_liq = float(q) / max(0.01, 1.0 - wc_f)
        curve.append({
            "oil_rate_stbd": round(float(q), 2),
            "liquid_rate_stbd": round(q_liq, 2),
            "water_rate_stbd": round(q_liq * wc_f, 2),
            "pwf_psi": res["required_pwf_psi"],
            "hydrostatic_psi": res["hydrostatic_psi"],
            "friction_psi": res["friction_psi"],
            "acceleration_psi": res["acceleration_psi"],
            "total_dp_psi": res["total_dp_psi"],
        })

    mid = curve[len(curve) // 2]
    trace = {
        "key": "vlp",
        "title": "Vertical Lift Performance (Beggs & Brill 1973)",
        "equation": "P_wf,req = THP + Σ_i=1..30 (ΔP_hydrostatic,i + ΔP_friction,i + ΔP_accel,i)",
        "reason": "Segmented three-phase (oil-water-gas) vertical/inclined tubing correlation handling holdup slip, Haaland roughness friction, and kinetic acceleration.",
        "variables": [
            {"name": "THP / ID", "val": f"{float(thp_psi):.0f} psi / {float(tubing_id_in):.3f} in", "unit": "psi / in"},
            {"name": "TVD / MD / ε", "val": f"{float(tvd_ft):.0f} / {md:.0f} ft / {roughness_in}", "unit": "ft / in"},
            {"name": "WC / GOR / μ_o", "val": f"{wc:.1f}% / {gor:.0f} / {float(oil_viscosity_cp):.2f}", "unit": "% / scf/STB / cP"},
        ],
        "substitution": f"At q_o = {mid['oil_rate_stbd']} STB/d: P_wf,req = {float(thp_psi):.0f} + {mid['hydrostatic_psi']:.1f} (hh) + {mid['friction_psi']:.1f} (fric) + {mid['acceleration_psi']:.1f} (acc) = {mid['pwf_psi']:.1f} psi",
        "steps": [
            f"1. Discretized MD = {md:.0f} ft into 30 segments from surface THP ({float(thp_psi):.0f} psi) with linear geothermal T profile.",
            "2. Evaluated slip liquid holdup H_L(θ) using N_Lv = 1.938·v_sL·(ρ_L/σ)^0.25 and two-phase Haaland friction.",
        ],
        "output": f"{mid['pwf_psi']:.1f} psi @ {mid['oil_rate_stbd']} STB/d",
        "value_type": "Calculated",
        "assumptions": assumptions,
    }

    return {
        "status": "ok",
        "correlation": "Beggs & Brill (1973) Segmented Multiphase",
        "pressure_reference": "psig (Bottom-Hole Gauge)",
        "rate_basis": "oil_rate_stbd",
        "tubing_id_in": float(tubing_id_in),
        "roughness_in": float(roughness_in),
        "tvd_ft": float(tvd_ft),
        "md_ft": md,
        "thp_psi": float(thp_psi),
        "water_cut_pct": round(wc, 2),
        "gor_scf_stb": round(gor, 2),
        "oil_viscosity_cp": float(oil_viscosity_cp),
        "gas_viscosity_cp": float(gas_viscosity_cp or 0.016),
        "water_viscosity_cp": float(water_viscosity_cp or 0.6),
        "surface_tension_dynes_cm": float(surface_tension_dynes_cm or 28.0),
        "assumptions": assumptions,
        "curve": curve,
        "trace": trace,
    }
