"""Nodal Operating Point Solver combining Inflow (IPR) & Outflow (VLP) via SciPy brentq."""
from typing import Any, Dict, List, Optional
import numpy as np
from scipy.optimize import brentq
from app.physics.inflow import invert_ipr_pwf


def solve_nodal_point(
    ipr: Dict[str, Any],
    vlp: Dict[str, Any],
    measured_oil_rate: Optional[float] = None,
    measured_pwf: Optional[float] = None,
    water_cut_pct: float = 0.0,
) -> Dict[str, Any]:
    if ipr.get("status") != "ok" or vlp.get("status") != "ok":
        missing_parts = []
        if ipr.get("status") != "ok":
            missing_parts.append(f"IPR unavailable ({ipr.get('status')})")
        if vlp.get("status") != "ok":
            missing_parts.append(f"VLP unavailable ({vlp.get('status')})")
        return {
            "status": "insufficient_data",
            "convergence_status": "Cannot Solve (Missing Curve)",
            "operating_point": None,
            "combined_curve": [],
            "diagnosis": "; ".join(missing_parts),
            "warnings": missing_parts,
            "trace": None,
        }

    ipr_c = sorted(ipr["curve"], key=lambda x: x["oil_rate_stbd"])
    vlp_c = sorted(vlp["curve"], key=lambda x: x["oil_rate_stbd"])
    ipr_rates = [p["oil_rate_stbd"] for p in ipr_c]
    vlp_rates = [p["oil_rate_stbd"] for p in vlp_c]
    vlp_pwfs = [p["pwf_psi"] for p in vlp_c]
    vlp_hh = [p["hydrostatic_psi"] for p in vlp_c]
    vlp_fr = [p["friction_psi"] for p in vlp_c]
    vlp_ac = [p["acceleration_psi"] for p in vlp_c]

    q_min = max(ipr_rates[0], vlp_rates[0])
    q_max = min(ipr_rates[-1], vlp_rates[-1])

    def diff_fn(q: float) -> float:
        p_in = invert_ipr_pwf(ipr, q)
        p_out = float(np.interp(q, vlp_rates, vlp_pwfs))
        return (p_in if p_in is not None else 0.0) - p_out

    op_point = None
    warnings: List[str] = []
    conv_status = "No Natural Flow Intersection"

    if q_max <= q_min:
        conv_status = "Curves Do Not Overlap"
        warnings.append(f"IPR rate range [{ipr_rates[0]}, {ipr_rates[-1]}] and VLP rate range [{vlp_rates[0]}, {vlp_rates[-1]}] do not overlap.")
    else:
        grid = np.linspace(q_min, q_max, 120)
        vals = [diff_fn(float(x)) for x in grid]
        roots = []
        for i in range(len(grid) - 1):
            if vals[i] == 0.0:
                q_r = float(grid[i])
                p_in_r = float(invert_ipr_pwf(ipr, q_r) or 0.0)
                p_out_r = float(np.interp(q_r, vlp_rates, vlp_pwfs))
                roots.append((q_r, p_in_r, p_out_r))
            elif vals[i] * vals[i + 1] < 0.0:
                q_r = float(brentq(diff_fn, float(grid[i]), float(grid[i + 1]), xtol=1e-4, rtol=1e-6, maxiter=150))
                p_in_r = float(invert_ipr_pwf(ipr, q_r) or 0.0)
                p_out_r = float(np.interp(q_r, vlp_rates, vlp_pwfs))
                roots.append((q_r, p_in_r, p_out_r))
        if roots:
            q_op, p_ipr_op, p_vlp_op = roots[-1]
            dp_res = abs(p_ipr_op - p_vlp_op)
            wc_f = max(0.0, min(0.99, float(water_cut_pct) / 100.0))
            hh_op = float(np.interp(q_op, vlp_rates, vlp_hh))
            fr_op = float(np.interp(q_op, vlp_rates, vlp_fr))
            ac_op = float(np.interp(q_op, vlp_rates, vlp_ac))
            conv_status = f"Converged (SciPy brentq, |ΔP| = {dp_res:.4f} psi)"
            op_point = {
                "oil_rate_stbd": round(q_op, 2),
                "liquid_rate_stbd": round(q_op / max(0.01, 1.0 - wc_f), 2),
                "pwf_psi": round((p_ipr_op + p_vlp_op) / 2.0, 2),
                "ipr_pwf_at_intersection_psi": round(p_ipr_op, 2),
                "vlp_pwf_at_intersection_psi": round(p_vlp_op, 2),
                "pressure_difference_psi": round(dp_res, 4),
                "solver": "SciPy brentq",
                "convergence_status": conv_status,
                "vlp_breakdown": {
                    "thp_psi": vlp.get("thp_psi"),
                    "hydrostatic_psi": round(hh_op, 2),
                    "friction_psi": round(fr_op, 2),
                    "acceleration_psi": round(ac_op, 2),
                    "total_dp_psi": round(hh_op + fr_op + ac_op, 2),
                    "required_pwf_psi": round(p_vlp_op, 2),
                },
            }
        else:
            conv_status = "No Root Found (Outflow Exceeds Inflow)"
            warnings.append("VLP lies above IPR across all common flow rates; well cannot sustain natural flow under current THP/tubing/lift.")

    all_q = sorted(set(ipr_rates + vlp_rates))
    combined = []
    for q in all_q:
        p_i = invert_ipr_pwf(ipr, q) if q <= ipr_rates[-1] else None
        p_v = float(np.interp(q, vlp_rates, vlp_pwfs)) if vlp_rates[0] <= q <= vlp_rates[-1] else None
        combined.append({
            "oil_rate_stbd": round(q, 2),
            "ipr_pwf_psi": round(p_i, 2) if p_i is not None else None,
            "vlp_pwf_psi": round(p_v, 2) if p_v is not None else None,
        })

    if op_point:
        util = (op_point["oil_rate_stbd"] / max(1.0, ipr["aofp_stbd"])) * 100.0
        diag = (
            "Outflow / Lift Constrained (low drawdown utilization)" if util < 35.0
            else ("Inflow / Reservoir Constrained" if util > 75.0 else "Balanced Inflow-Outflow Coupling")
        )
        if measured_oil_rate is not None and abs(op_point["oil_rate_stbd"] - measured_oil_rate) > max(25.0, 0.15 * measured_oil_rate):
            warnings.append(f"Nodal operating rate ({op_point['oil_rate_stbd']} STB/d) differs from measured ({measured_oil_rate} STB/d); inspect skin, choke, or tubing condition.")
    else:
        diag = conv_status

    trace = {
        "key": "nodal",
        "title": "Nodal Operating Point (IPR ∩ VLP)",
        "equation": "f(q_o) = P_wf,IPR(q_o) - P_wf,VLP(q_o) = 0",
        "reason": "Finds numerical equilibrium wellbore flow rate where reservoir inflow P_wf equals tubing outflow requirement.",
        "variables": [
            {"name": "IPR Model", "val": ipr["model"].upper(), "unit": "-"},
            {"name": "VLP Model", "val": vlp.get("correlation", "Beggs-Brill"), "unit": "-"},
            {"name": "Convergence", "val": conv_status, "unit": "-"},
        ],
        "substitution": (
            f"brentq over [{q_min:.1f}, {q_max:.1f}] STB/d → q* = {op_point['oil_rate_stbd']} STB/d: "
            f"P_wf,IPR = {op_point['ipr_pwf_at_intersection_psi']} psi, P_wf,VLP = {op_point['vlp_pwf_at_intersection_psi']} psi (|ΔP| = {op_point['pressure_difference_psi']} psi)"
            if op_point
            else f"{conv_status} across [{q_min:.1f}, {q_max:.1f}] STB/d."
        ),
        "steps": [f"Root bracketed with 120 samples across [{q_min:.1f}, {q_max:.1f}] STB/d and refined via scipy.optimize.brentq."],
        "output": f"{op_point['oil_rate_stbd']} STB/d @ {op_point['pwf_psi']} psi" if op_point else conv_status,
        "value_type": "Calculated",
        "assumptions": ["Bottom-hole node equilibrium on stock-tank oil rate basis."],
    }

    return {
        "status": "ok",
        "convergence_status": conv_status,
        "operating_point": op_point,
        "measured_point": (
            {"oil_rate_stbd": measured_oil_rate, "pwf_psi": measured_pwf}
            if (measured_oil_rate is not None and measured_pwf is not None) else None
        ),
        "diagnosis": diag,
        "combined_curve": combined,
        "warnings": warnings,
        "trace": trace,
    }
