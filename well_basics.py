"""Basic Production Rates, Drawdown, Water Cut, GOR & Productivity Index."""
from typing import Any, Dict, List, Optional


def _trace(
    key: str,
    title: str,
    equation: str,
    reason: str,
    variables: List[Dict[str, Any]],
    substitution: str,
    steps: List[str],
    output: str,
    value_type: str = "Calculated",
    assumptions: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return {
        "key": key,
        "title": title,
        "equation": equation,
        "reason": reason,
        "variables": variables,
        "substitution": substitution,
        "steps": steps,
        "output": output,
        "value_type": value_type,
        "assumptions": assumptions or [],
    }


def compute_well_basics(
    oil_rate_stbd: Optional[float],
    water_rate_stbd: Optional[float],
    gas_rate_scfd: Optional[float],
    reservoir_pressure_psi: Optional[float],
    flowing_bhp_psi: Optional[float],
) -> Dict[str, Any]:
    """Compute basic surface & bottomhole metrics with strict missing-data preservation."""
    missing: List[str] = []
    warnings: List[str] = []
    traces: List[Dict[str, Any]] = []

    if oil_rate_stbd is None:
        missing.append("production.oil_rate_stbd")
    if water_rate_stbd is None:
        missing.append("production.water_rate_stbd")
    if gas_rate_scfd is None:
        missing.append("production.gas_rate_scfd")
    if reservoir_pressure_psi is None:
        missing.append("reservoir.current_pressure_psi")
    if flowing_bhp_psi is None:
        missing.append("production.flowing_bhp_psi")

    qo = float(oil_rate_stbd) if (oil_rate_stbd is not None and float(oil_rate_stbd) >= 0) else None
    qw = float(water_rate_stbd) if (water_rate_stbd is not None and float(water_rate_stbd) >= 0) else None
    qg = float(gas_rate_scfd) if (gas_rate_scfd is not None and float(gas_rate_scfd) >= 0) else None
    pr = float(reservoir_pressure_psi) if (reservoir_pressure_psi is not None and float(reservoir_pressure_psi) > 0) else None
    pwf = float(flowing_bhp_psi) if (flowing_bhp_psi is not None and float(flowing_bhp_psi) >= 0) else None

    if oil_rate_stbd is not None and float(oil_rate_stbd) < 0:
        warnings.append("Negative oil rate rejected.")
    if water_rate_stbd is not None and float(water_rate_stbd) < 0:
        warnings.append("Negative water rate rejected.")
    if gas_rate_scfd is not None and float(gas_rate_scfd) < 0:
        warnings.append("Negative gas rate rejected.")

    q_liq = (qo + qw) if (qo is not None and qw is not None) else None
    wc_pct = ((qw / q_liq) * 100.0) if (q_liq is not None and q_liq > 0 and qw is not None) else None
    if q_liq is not None and q_liq == 0:
        warnings.append("Total liquid rate q_L = 0; water cut is undefined.")

    gor = (qg / qo) if (qg is not None and qo is not None and qo > 0) else None
    if qg is not None and qo is not None and qo == 0:
        warnings.append("Oil rate q_o = 0; producing GOR is undefined.")

    glr = (qg / q_liq) if (qg is not None and q_liq is not None and q_liq > 0) else None

    drawdown = (pr - pwf) if (pr is not None and pwf is not None) else None
    pi_oil = None
    if drawdown is not None:
        if drawdown <= 0:
            warnings.append(f"Drawdown Pr - Pwf = {drawdown:.2f} psi <= 0; Productivity Index undefined.")
        elif qo is not None:
            pi_oil = qo / drawdown

    # Populate transparent equation traces
    if q_liq is not None and wc_pct is not None:
        traces.append(_trace(
            "water_cut",
            "Liquid Rate & Water Cut",
            "q_L = q_o + q_w;   WC = [q_w / q_L] × 100",
            "Separates oil and produced water volume fractions for lift gradient and conformance evaluation.",
            [{"name": "q_o", "val": qo, "unit": "STB/d"}, {"name": "q_w", "val": qw, "unit": "STB/d"}],
            f"q_L = {qo:.2f} + {qw:.2f} = {q_liq:.2f} STB/d;  WC = ({qw:.2f} / {q_liq:.2f}) × 100 = {wc_pct:.2f}%",
            [f"1. Sum surface liquid volumes = {q_liq:.2f} STB/d.", f"2. Water share = {wc_pct:.2f}%."],
            f"{wc_pct:.2f} % ({q_liq:.2f} BFPD)",
        ))

    if gor is not None:
        traces.append(_trace(
            "gor",
            "Producing Gas-Oil Ratio (GOR)",
            "GOR = q_g / q_o",
            "Determines gas expansion in tubing multiphase pressure traversal and gas-lift/ESP free-gas handling.",
            [{"name": "q_g", "val": qg, "unit": "scf/d"}, {"name": "q_o", "val": qo, "unit": "STB/d"}],
            f"GOR = {qg:,.1f} / {qo:.2f} = {gor:.2f} scf/STB",
            [f"Divide separator gas rate by stock-tank oil rate = {gor:.2f} scf/STB."],
            f"{gor:.2f} scf/STB",
        ))

    if drawdown is not None:
        traces.append(_trace(
            "drawdown",
            "Pressure Drawdown (ΔP)",
            "ΔP = P_r - P_wf",
            "Driving pressure differential from reservoir average pressure to wellbore flowing pressure.",
            [{"name": "P_r", "val": pr, "unit": "psi"}, {"name": "P_wf", "val": pwf, "unit": "psi"}],
            f"ΔP = {pr:.1f} - {pwf:.1f} = {drawdown:.1f} psi",
            [f"Subtract flowing BHP ({pwf:.1f} psi) from reservoir pressure ({pr:.1f} psi)."],
            f"{drawdown:.1f} psi",
        ))

    if pi_oil is not None and drawdown is not None:
        traces.append(_trace(
            "pi",
            "Productivity Index (PI)",
            "PI = q_o / (P_r - P_wf)",
            "Empirical deliverability slope linking stabilized flow rate to bottom-hole drawdown.",
            [{"name": "q_o", "val": qo, "unit": "STB/d"}, {"name": "ΔP", "val": drawdown, "unit": "psi"}],
            f"PI = {qo:.2f} / {drawdown:.2f} = {pi_oil:.4f} STB/d/psi",
            [f"Divide oil rate {qo:.2f} STB/d by drawdown {drawdown:.2f} psi = {pi_oil:.4f} STB/d/psi."],
            f"{pi_oil:.4f} STB/d/psi",
        ))

    return {
        "oil_rate_stbd": round(qo, 2) if qo is not None else None,
        "water_rate_stbd": round(qw, 2) if qw is not None else None,
        "gas_rate_scfd": round(qg, 1) if qg is not None else None,
        "liquid_rate_stbd": round(q_liq, 2) if q_liq is not None else None,
        "water_cut_pct": round(wc_pct, 2) if wc_pct is not None else None,
        "gor_scf_stb": round(gor, 2) if gor is not None else None,
        "glr_scf_stb": round(glr, 2) if glr is not None else None,
        "drawdown_psi": round(drawdown, 2) if drawdown is not None else None,
        "pi_stbd_psi": round(pi_oil, 4) if pi_oil is not None else None,
        "missing_inputs": missing,
        "warnings": warnings,
        "traces": traces,
    }
