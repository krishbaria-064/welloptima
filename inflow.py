"""Inflow Performance Relationship (IPR): Linear Darcy, Vogel (1968), & Composite."""
import math
from typing import Any, Dict, List, Optional
import numpy as np


def _vogel_term(pwf: float, p_ref: float) -> float:
    if p_ref <= 0:
        return 0.0
    u = max(0.0, min(1.0, pwf / p_ref))
    return 1.0 - 0.2 * u - 0.8 * (u ** 2)


def _invert_vogel(q_frac: float) -> float:
    qf = max(0.0, min(1.0, q_frac))
    disc = 0.04 + 3.2 * (1.0 - qf)
    return max(0.0, min(1.0, (-0.2 + math.sqrt(max(0.0, disc))) / 1.6))


def compute_ipr(
    reservoir_pressure_psi: Optional[float],
    flowing_bhp_test_psi: Optional[float],
    oil_rate_test_stbd: Optional[float],
    bubble_point_psi: Optional[float] = None,
    water_cut_pct: Optional[float] = 0.0,
    model_choice: str = "auto",
    override_pi: Optional[float] = None,
    n_points: int = 60,
) -> Dict[str, Any]:
    """Generate smooth >= 50-point IPR curve and exact analytical Pwf(q) inversion."""
    missing: List[str] = []
    if reservoir_pressure_psi is None:
        missing.append("reservoir.current_pressure_psi")
    if override_pi is None:
        if flowing_bhp_test_psi is None:
            missing.append("production.flowing_bhp_psi")
        if oil_rate_test_stbd is None:
            missing.append("production.oil_rate_stbd")
    if missing:
        return {
            "status": "insufficient_data",
            "missing_inputs": missing,
            "warnings": [f"Cannot calculate IPR: missing {', '.join(missing)}."],
            "curve": [],
        }

    pr = float(reservoir_pressure_psi)
    if pr <= 0:
        return {"status": "invalid", "warnings": ["Reservoir pressure must be positive."], "curve": []}

    pb = float(bubble_point_psi) if bubble_point_psi is not None else None
    wc = max(0.0, min(99.0, float(water_cut_pct or 0.0)))
    warnings: List[str] = []

    req = model_choice.lower().strip()
    if req not in ("auto", "linear", "vogel", "composite"):
        req = "auto"

    if req == "auto":
        if pb is None:
            selected = "vogel"
            warnings.append("Bubble point pressure Pb missing; defaulting to Vogel IPR.")
        elif pr <= pb:
            selected = "vogel"
        else:
            selected = "composite"
    else:
        selected = req

    if selected == "composite" and (pb is None or pr <= pb):
        warnings.append("Composite IPR reduces to Vogel because Pb is missing or Pr <= Pb.")
        selected = "vogel"
    if selected == "linear" and pb is not None and flowing_bhp_test_psi is not None and float(flowing_bhp_test_psi) < pb:
        warnings.append(f"Linear PI applied at Pwf ({float(flowing_bhp_test_psi):.0f} psi) < Pb ({pb:.0f} psi); overpredicts rate at low Pwf.")
    if selected == "vogel" and pb is not None and pr > pb:
        warnings.append(f"Vogel selected while Pr ({pr:.0f} psi) > Pb ({pb:.0f} psi); Composite IPR recommended.")

    pwf_t = float(flowing_bhp_test_psi) if flowing_bhp_test_psi is not None else pr * 0.65
    if override_pi is not None:
        pi_j = float(override_pi)
        if pi_j <= 0:
            return {"status": "invalid", "warnings": ["PI must be positive."], "curve": []}
        if selected == "linear":
            q_max = pi_j * pr
            qb = None
        elif selected == "vogel":
            q_max = (pi_j * pr) / 1.8
            qb = None
        else:
            assert pb is not None
            qb = pi_j * (pr - pb)
            q_max = qb + (pi_j * pb) / 1.8
    else:
        qo_t = float(oil_rate_test_stbd)
        if pwf_t < 0 or pwf_t >= pr or qo_t <= 0:
            return {"status": "invalid", "warnings": ["Test point requires 0 <= Pwf < Pr and q_o > 0."], "curve": []}
        if selected == "linear":
            pi_j = qo_t / (pr - pwf_t)
            q_max = pi_j * pr
            qb = None
        elif selected == "vogel":
            denom = _vogel_term(pwf_t, pr)
            q_max = qo_t / max(1e-6, denom)
            pi_j = (1.8 * q_max) / pr
            qb = None
        else:
            assert pb is not None
            if pwf_t >= pb:
                pi_j = qo_t / (pr - pwf_t)
            else:
                pi_j = qo_t / ((pr - pb) + (pb / 1.8) * _vogel_term(pwf_t, pb))
            qb = pi_j * (pr - pb)
            q_max = qb + (pi_j * pb) / 1.8

    pwf_grid = np.linspace(pr, 0.0, max(50, int(n_points)))
    if selected == "composite" and pb is not None and 0 < pb < pr:
        pwf_grid = np.unique(np.sort(np.append(pwf_grid, pb)))[::-1]

    wc_f = wc / 100.0
    curve: List[Dict[str, float]] = []
    for p in pwf_grid:
        pf = float(p)
        if selected == "linear":
            qo_v = max(0.0, pi_j * (pr - pf))
        elif selected == "vogel":
            qo_v = max(0.0, q_max * _vogel_term(pf, pr))
        else:
            assert pb is not None and qb is not None
            qo_v = max(0.0, pi_j * (pr - pf)) if pf >= pb else max(0.0, qb + (pi_j * pb / 1.8) * _vogel_term(pf, pb))
        ql_v = qo_v / (1.0 - wc_f) if wc_f < 0.99 else qo_v
        curve.append({
            "pwf_psi": round(pf, 2),
            "oil_rate_stbd": round(qo_v, 2),
            "liquid_rate_stbd": round(ql_v, 2),
        })

    if selected == "linear":
        eq = "q_o(P_wf) = J · (P_r - P_wf);   AOFP = J · P_r"
        sub = f"J = {pi_j:.4f} STB/d/psi;  AOFP = {pi_j:.4f} × {pr:.1f} = {q_max:.2f} STB/d"
        reason = "Linear single-phase Darcy inflow selected."
    elif selected == "vogel":
        eq = "q_o / q_max = 1 - 0.2(P_wf/P_r) - 0.8(P_wf/P_r)²"
        sub = f"q_max = {q_max:.2f} STB/d (tangent PI J = 1.8·q_max/P_r = {pi_j:.4f} STB/d/psi)"
        reason = "Vogel saturated solution-gas drive selected."
    else:
        eq = "P_wf >= P_b: q_o = J(P_r - P_wf);  P_wf < P_b: q_o = q_b + (J·P_b/1.8)[1 - 0.2(P_wf/P_b) - 0.8(P_wf/P_b)²]"
        sub = f"P_r ({pr:.0f}) > P_b ({pb:.0f} psi): J = {pi_j:.4f}, q_b = {qb:.2f} STB/d, AOFP = {q_max:.2f} STB/d"
        reason = "Composite Linear-Vogel IPR selected because reservoir is undersaturated (Pr > Pb) while wellbore can draw down below Pb."

    trace = {
        "key": "ipr",
        "title": f"Inflow Performance Relationship ({selected.title()})",
        "equation": eq,
        "reason": reason,
        "variables": [
            {"name": "P_r / P_b", "val": f"{pr:.0f} / {pb:.0f}" if pb else f"{pr:.0f} / Missing", "unit": "psi"},
            {"name": "J (PI)", "val": round(pi_j, 4), "unit": "STB/d/psi"},
            {"name": "AOFP (q_max)", "val": round(q_max, 2), "unit": "STB/d"},
        ],
        "substitution": sub,
        "steps": [f"Evaluated {len(curve)} points across P_wf from {pr:.0f} psi down to 0 psi."],
        "output": f"AOFP = {q_max:.2f} STB/d (J = {pi_j:.4f} STB/d/psi)",
        "value_type": "Calculated",
        "assumptions": ["Constant fluid viscosity and relative permeability envelope outside two-phase Vogel region."],
    }

    return {
        "status": "ok",
        "model": selected,
        "pressure_reference": "psig (Bottom-Hole Gauge)",
        "rate_basis": "oil_rate_stbd (with liquid_rate_stbd from current WC)",
        "valid_pwf_range_psi": [round(pb, 2), round(pr, 2)] if (selected == "linear" and pb is not None and pb < pr) else [0.0, round(pr, 2)],
        "reservoir_pressure_psi": round(pr, 2),
        "bubble_point_psi": round(pb, 2) if pb is not None else None,
        "pi_stbd_psi": round(pi_j, 4),
        "rate_at_pb_stbd": round(qb, 2) if qb is not None else None,
        "aofp_stbd": round(q_max, 2),
        "curve": curve,
        "warnings": warnings,
        "trace": trace,
    }


def eval_ipr_rate(ipr: Dict[str, Any], pwf: float) -> Optional[float]:
    if ipr.get("status") != "ok":
        return None
    pr = float(ipr["reservoir_pressure_psi"])
    if pwf >= pr:
        return 0.0
    p = max(0.0, float(pwf))
    m = ipr["model"]
    if m == "linear":
        return max(0.0, float(ipr["pi_stbd_psi"]) * (pr - p))
    if m == "vogel":
        return max(0.0, float(ipr["aofp_stbd"]) * _vogel_term(p, pr))
    pb = float(ipr["bubble_point_psi"])
    pi_j = float(ipr["pi_stbd_psi"])
    qb = float(ipr["rate_at_pb_stbd"])
    if p >= pb:
        return max(0.0, pi_j * (pr - p))
    return max(0.0, qb + (pi_j * pb / 1.8) * _vogel_term(p, pb))


def invert_ipr_pwf(ipr: Dict[str, Any], oil_rate: float) -> Optional[float]:
    if ipr.get("status") != "ok":
        return None
    pr = float(ipr["reservoir_pressure_psi"])
    qmax = float(ipr["aofp_stbd"])
    q = float(oil_rate)
    if q <= 0:
        return pr
    if q >= qmax:
        return 0.0
    m = ipr["model"]
    if m == "linear":
        return max(0.0, pr - q / max(1e-9, float(ipr["pi_stbd_psi"])))
    if m == "vogel":
        return pr * _invert_vogel(q / max(1e-9, qmax))
    pb = float(ipr["bubble_point_psi"])
    pi_j = float(ipr["pi_stbd_psi"])
    qb = float(ipr["rate_at_pb_stbd"])
    if q <= qb:
        return max(0.0, pr - q / max(1e-9, pi_j))
    return pb * _invert_vogel((q - qb) / max(1e-9, (pi_j * pb) / 1.8))
