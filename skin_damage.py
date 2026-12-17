"""Radial Darcy Inflow, Analytical vs Measured Skin, and Flow Efficiency."""
import math
from typing import Any, Dict, List, Optional


def classify_damage(skin: float) -> str:
    if skin > 10.0:
        return "Severe Formation Damage"
    if skin > 3.0:
        return "Moderate Formation Damage"
    if skin > 0.5:
        return "Slight Damage"
    if skin >= -0.5:
        return "Undamaged Wellbore"
    return "Stimulated (Negative Skin)"


def compute_skin_damage(
    permeability_md: Optional[float],
    net_pay_ft: Optional[float],
    current_pressure_psi: Optional[float],
    flowing_bhp_psi: Optional[float],
    oil_rate_stbd: Optional[float],
    oil_viscosity_cp: Optional[float],
    oil_fvf_rb_stb: Optional[float],
    drainage_radius_ft: Optional[float],
    wellbore_radius_ft: Optional[float],
    measured_skin: Optional[float] = None,
) -> Dict[str, Any]:
    """Pseudo-steady-state Darcy radial flow productivity and skin diagnostics."""
    req = {
        "reservoir.permeability_md": permeability_md,
        "reservoir.net_pay_ft": net_pay_ft,
        "reservoir.current_pressure_psi": current_pressure_psi,
        "production.flowing_bhp_psi": flowing_bhp_psi,
        "production.oil_rate_stbd": oil_rate_stbd,
        "pvt.oil_viscosity_cp": oil_viscosity_cp,
        "pvt.oil_fvf_rb_stb": oil_fvf_rb_stb,
        "reservoir.drainage_radius_ft": drainage_radius_ft,
        "reservoir.wellbore_radius_ft": wellbore_radius_ft,
    }
    missing = [k for k, v in req.items() if v is None]
    warnings: List[str] = []

    if missing:
        if measured_skin is not None:
            s_val = float(measured_skin)
            return {
                "status": "partial",
                "skin_factor": round(s_val, 3),
                "skin_source": "Measured (Well Test)",
                "damage_class": classify_damage(s_val),
                "missing_inputs": missing,
                "warnings": [f"Using measured skin ({s_val:+.2f}); Darcy analytical skin cross-check skipped due to missing: {', '.join(missing)}."],
                "trace": None,
            }
        return {
            "status": "insufficient_data",
            "skin_factor": None,
            "skin_source": "Unavailable",
            "missing_inputs": missing,
            "warnings": [f"Skin cannot be inferred without rock/PVT/pressure inputs. Missing: {', '.join(missing)}."],
            "trace": None,
        }

    k = float(permeability_md)
    h = float(net_pay_ft)
    pr = float(current_pressure_psi)
    pwf = float(flowing_bhp_psi)
    qo = float(oil_rate_stbd)
    mu = float(oil_viscosity_cp)
    bo = float(oil_fvf_rb_stb)
    re = float(drainage_radius_ft)
    rw = float(wellbore_radius_ft)

    if any(x <= 0 for x in (k, h, qo, mu, bo, re, rw)) or re <= rw or pr <= pwf:
        return {
            "status": "invalid",
            "skin_factor": None,
            "skin_source": "Invalid",
            "warnings": ["Inputs must satisfy positive k, h, q_o, mu_o, B_o, r_e > r_w, and P_r > P_wf."],
            "trace": None,
        }

    dp = pr - pwf
    ln_geom = math.log(re / rw) - 0.75
    ideal_pi = (0.00708 * k * h) / (mu * bo * ln_geom)
    calc_skin = ((0.00708 * k * h * dp) / (qo * mu * bo)) - ln_geom

    if measured_skin is not None:
        s_eff = float(measured_skin)
        s_source = "Measured (Well Test)"
        if abs(calc_skin - s_eff) > 2.5:
            warnings.append(
                f"Measured well-test skin ({s_eff:+.2f}) differs from steady-state Darcy skin ({calc_skin:+.2f}); verify k*h, viscosity, or partial completion."
            )
    else:
        s_eff = calc_skin
        s_source = "Calculated (Darcy Radial Flow)"

    denom_eff = max(0.5, ln_geom + s_eff)
    darcy_pi = (0.00708 * k * h) / (mu * bo * denom_eff)
    flow_eff_pct = (ln_geom / denom_eff) * 100.0
    dp_skin = (qo * mu * bo * s_eff) / (0.00708 * k * h)

    trace = {
        "key": "skin_productivity",
        "title": "Darcy Radial Productivity & Skin",
        "equation": "s_Darcy = [0.00708·k·h·(P_r - P_wf) / (q_o·μ_o·B_o)] - (ln(r_e/r_w) - 0.75);  FE = (ln(r_e/r_w) - 0.75) / (ln(r_e/r_w) - 0.75 + s)",
        "reason": "Distinguishes formation permeability capacity from near-wellbore skin restriction using oilfield pseudo-steady Darcy flow.",
        "variables": [
            {"name": "k · h", "val": round(k * h, 1), "unit": "mD-ft"},
            {"name": "μ_o · B_o", "val": round(mu * bo, 3), "unit": "cP·RB/STB"},
            {"name": "ln(r_e/r_w) - 0.75", "val": round(ln_geom, 3), "unit": "-"},
            {"name": "s_eff", "val": round(s_eff, 3), "unit": "-"},
        ],
        "substitution": f"Darcy s = {calc_skin:+.3f};  Active s = {s_eff:+.3f} ({s_source});  FE = {ln_geom:.3f} / ({ln_geom:.3f} + {s_eff:.2f}) = {flow_eff_pct:.2f}%",
        "steps": [
            f"1. Radial shape factor ln({re:.0f}/{rw:.3f}) - 0.75 = {ln_geom:.3f}.",
            f"2. Zero-skin ideal PI = {ideal_pi:.4f} STB/d/psi; Darcy PI at active skin = {darcy_pi:.4f} STB/d/psi.",
            f"3. Flow Efficiency = {flow_eff_pct:.2f}%, Skin pressure loss ΔP_skin = {dp_skin:.1f} psi.",
        ],
        "output": f"s = {s_eff:+.2f} ({classify_damage(s_eff)}), FE = {flow_eff_pct:.2f}%",
        "value_type": "Measured" if measured_skin is not None else "Calculated",
        "assumptions": ["Isotropic pseudo-steady radial oil flow within circular drainage radius r_e."],
    }

    return {
        "status": "ok",
        "skin_factor": round(s_eff, 3),
        "calculated_darcy_skin": round(calc_skin, 3),
        "measured_skin": round(float(measured_skin), 3) if measured_skin is not None else None,
        "skin_source": s_source,
        "damage_class": classify_damage(s_eff),
        "ideal_pi_stbd_psi": round(ideal_pi, 4),
        "darcy_pi_stbd_psi": round(darcy_pi, 4),
        "flow_efficiency_pct": round(flow_eff_pct, 2),
        "delta_p_skin_psi": round(dp_skin, 2),
        "ln_geom": round(ln_geom, 3),
        "warnings": warnings,
        "trace": trace,
    }
