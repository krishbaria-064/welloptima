"""Dynamic, Data-Driven Operation Suitability Explanation Engine for WELLOPTIMA AI.

Generates Petroleum Production Engineer explanations directly from well inputs,
calculated baseline parameters, and screening rule outcomes.
"""
from typing import Any, Dict, List


_MISSING_EXPLANATIONS: Dict[str, tuple[str, str]] = {
    "skin_factor": ("Quantifies near-wellbore flow restriction (Hawkins/Darcy radial flow).", "Cannot confirm whether low productivity stems from skin damage vs. low reservoir permeability."),
    "reservoir.lithology": ("Determines matrix reactivity with HCl vs. HF acid systems or acid-etching feasibility.", "Cannot select acid chemistry or confirm carbonate etching."),
    "reservoir.mineralogy / acid_compatibility": ("Verifies calcite/dolomite vs. clay/iron content and prevents sludging/precipitation.", "Cannot validate acid compatibility; treatment remains screening-level only."),
    "reservoir.permeability_md": ("Controls matrix injectivity, leakoff rate, and propped vs. acid fracture suitability.", "Cannot evaluate injectivity or fracture conductivity contrast."),
    "reservoir.net_pay_ft": ("Determines vertical pay height for fracture containment and radial flow capacity.", "Cannot verify fracture height containment."),
    "reservoir.current_pressure_psi": ("Sets reservoir driving energy for cleanup and nodal inflow.", "Cannot evaluate post-treatment flowback energy."),
    "reservoir.min_horizontal_stress_psi": ("Governs fracture closure pressure, breakdown pressure, and containment.", "Cannot design fracture treating pressure or confirm containment."),
    "reservoir.youngs_modulus_psi": ("Controls fracture width and proppant embedment.", "Cannot model analytical fracture width/conductivity."),
    "reservoir.poissons_ratio": ("Determines horizontal-to-vertical stress contrast.", "Cannot evaluate stress-barrier containment."),
    "completion.tvd_ft": ("Sets hydrostatic head, cable/rod depth limits, and pump setting depth.", "Cannot verify lift equipment depth rating or intake pressure."),
    "pvt.oil_viscosity_cp": ("Governs centrifugal stage deration, rod drag, and tubing friction.", "Cannot verify pump efficiency or viscous drag limits."),
    "lift.esp_electrical_available or esp_pump_curve": ("Confirms surface power availability and manufacturer head-rate-efficiency envelope.", "Cannot verify ESP operating point against a real pump curve."),
    "lift.gl_available_gas_mscfd": ("Confirms continuous lift gas supply volume.", "Cannot verify achievable GLR augmentation."),
    "lift.gl_injection_pressure_psi": ("Must exceed tubing pressure at valve depth to inject gas into tubing.", "Cannot confirm gas entry at operating valve depth."),
    "completion.tubing_condition": ("Identifies scale, paraffin, debris, or mechanical tubing restriction.", "Cannot justify wellbore cleanout/workover."),
    "water_cut": ("Measures produced water fraction.", "Cannot evaluate water management need."),
    "production.plt_water_entry_confirmed (must confirm thief zone via PLT; high WC alone is insufficient)": ("Identifies which perforation/zone is producing water vs. oil.", "High water cut alone cannot distinguish coning/channeling from uniform sweep."),
    "completion.zonal_isolation_feasible": ("Confirms packer, cement, or plug isolation is mechanically possible.", "Cannot confirm shutoff placement without risking oil zones."),
    "valid_ipr": ("Provides inflow deliverability curve for lift coupling.", "Cannot compute nodal operating point."),
    "valid_vlp": ("Provides multiphase tubing outflow curve.", "Cannot compute nodal operating point."),
}


def build_suitability_explanation(
    name: str,
    status: str,
    well: Dict[str, Any],
    cond: Dict[str, Any],
    sat: List[str],
    nosat: List[str],
    miss: List[str],
    rej: List[str],
    model: str,
) -> Dict[str, Any]:
    """Generate structured, data-grounded suitability explanation matching screening status."""
    res = cond.get("effective_well", well).get("reservoir") or {}
    pvt = cond.get("effective_well", well).get("pvt") or {}
    prod = cond.get("effective_well", well).get("production") or {}
    comp = cond.get("effective_well", well).get("completion") or {}
    lift = cond.get("effective_well", well).get("lift") or {}
    basics = cond.get("basics") or {}
    skin_info = cond.get("skin") or {}
    ipr = cond.get("ipr") or {}

    s = skin_info.get("skin_factor")
    k = res.get("permeability_md")
    h = res.get("net_pay_ft")
    pr = res.get("current_pressure_psi")
    pwf = prod.get("flowing_bhp_psi")
    temp = res.get("temperature_f")
    lith = (res.get("lithology") or well.get("formation") or "").strip()
    min_str = (res.get("mineralogy") or "").strip()
    acid_compat = (res.get("acid_compatibility") or "").strip()
    wc = basics.get("water_cut_pct")
    gor = basics.get("gor_scf_stb")
    qo = prod.get("oil_rate_stbd")
    ql = basics.get("liquid_rate_stbd")
    pi_val = basics.get("pi_stbd_psi")
    tvd = comp.get("tvd_ft") or res.get("tvd_ft")
    tubing_id = comp.get("tubing_id_in")
    mu = pvt.get("oil_viscosity_cp")
    tcond = (comp.get("tubing_condition") or "").strip()

    supporting: List[Dict[str, str]] = []
    limiting: List[Dict[str, str]] = []
    missing_items: List[Dict[str, str]] = []
    concerns: List[str] = []

    def add_sup(param: str, val: Any, interp: str, eff: str) -> None:
        supporting.append({"parameter": param, "value": str(val), "interpretation": interp, "effect": eff})

    def add_lim(param: str, val: Any, interp: str, eff: str) -> None:
        limiting.append({"parameter": param, "value": str(val), "interpretation": interp, "effect": eff})

    for m in miss:
        why, eff = _MISSING_EXPLANATIONS.get(m, (f"Required input '{m}' for {model}.", "Limits engineering confidence."))
        missing_items.append({"parameter": m, "why_required": why, "effect_on_suitability": eff})

    conditional_notes: List[str] = []

    if name == "Matrix Acidizing":
        if s is not None:
            if s > 2.0:
                add_sup("Skin Factor", f"{s:+.2f}", "Elevated positive skin indicates near-wellbore flow restriction.", "Supports stimulation candidate screening.")
            else:
                add_lim("Skin Factor", f"{s:+.2f}", "Skin <= +2.0 shows minimal near-wellbore damage.", "Rejects matrix acidizing; little upside.")
        if k is not None:
            if k >= 0.5:
                add_sup("Permeability", f"{k} mD", "Sufficient matrix injectivity below fracturing pressure.", "Supports matrix acid placement.")
            else:
                add_lim("Permeability", f"{k} mD", "Tight rock (< 0.5 mD) restricts matrix injection rate.", "Favors fracturing over matrix acidizing.")
        if lith:
            add_sup("Formation / Lithology", lith, "Defines acid chemistry (HCl vs. mud acid).", "Informs reactive fluid selection.")
        if min_str or acid_compat:
            if "incompatible" in acid_compat.lower():
                add_lim("Acid Compatibility", acid_compat, "Fluid incompatibility / sludge risk flagged.", "Rejects acidizing until compatible recipe is proven.")
            else:
                add_sup("Mineralogy / Compatibility", acid_compat or min_str, "Compatibility input provided.", "Supports screening-level acid evaluation.")
                if "assumed" in (acid_compat or "").lower() or not acid_compat:
                    conditional_notes.append("Lab core-flood / sludge test is not yet confirmed; compatibility is screening-level.")
        if temp is not None and temp > 300:
            add_lim("Reservoir Temp", f"{temp} °F", "Exceeds 300 °F corrosion inhibition window.", "Increases tubular corrosion risk.")
        concerns.append("High skin alone does not prove acidizing success; verify damage is acid-soluble (not mechanical plugging or fines) and ensure zonal diversion.")

    elif name == "Hydraulic Fracturing":
        if k is not None:
            if k <= 150.0:
                add_sup("Permeability", f"{k} mD", "Within propped-fracture applicability window (<= 150 mD).", "Supports conductive fracture bypass.")
            else:
                add_lim("Permeability", f"{k} mD", "High permeability (> 150 mD) limits incremental frac benefit.", "Conventional propped frac not warranted.")
        if h is not None:
            if h >= 5.0:
                add_sup("Net Pay Thickness", f"{h} ft", "Adequate pay height (>= 5 ft) for fracture placement.", "Supports containment.")
            else:
                add_lim("Net Pay Thickness", f"{h} ft", "Thin pay (< 5 ft) risks out-of-zone height growth.", "Limits containment.")
        if pr is not None:
            if pr >= 500.0:
                add_sup("Reservoir Pressure", f"{pr} psi", "Adequate reservoir energy for frac-fluid cleanup.", "Supports post-frac flowback.")
            else:
                add_lim("Reservoir Pressure", f"{pr} psi", "Depleted pressure (< 500 psi) hinders cleanup.", "Rejects conventional fracturing.")
        if wc is not None and wc > 80.0:
            add_lim("Water Cut", f"{wc:.1f}%", "Very high water cut (> 80%) risks fracturing into water-bearing intervals.", "Unsuitable without water-zone barrier confirmation.")
        if res.get("min_horizontal_stress_psi") is not None:
            add_sup("Min Horizontal Stress", f"{res['min_horizontal_stress_psi']} psi", "Stress baseline supplied for closure pressure.", "Enables Cinco-Ley screening.")
        if res.get("youngs_modulus_psi") is not None and res.get("poissons_ratio") is not None:
            add_sup("Elasticity (E / ν)", f"{res['youngs_modulus_psi']:,.0f} psi / {res['poissons_ratio']}", "Geomechanical stiffness supplied.", "Supports width & containment check.")
        concerns.append("Low oil rate alone does not justify hydraulic fracturing; confirm whether near-wellbore skin or low formation k is the true bottleneck.")

    elif name == "Acid Fracturing":
        if lith:
            if any(t in lith.lower() for t in ("carb", "limestone", "dolomite", "chalk")):
                add_sup("Lithology", lith, "Carbonate rock reacts with HCl to etch conductive channels.", "Supports acid etching.")
            else:
                add_lim("Lithology", lith, "Non-carbonate rock cannot be acid-etched.", "Unsuitable for acid fracturing.")
        if k is not None:
            if k <= 15.0:
                add_sup("Permeability", f"{k} mD", "Low leakoff (<= 15 mD) allows live acid penetration.", "Supports etched half-length.")
            else:
                add_lim("Permeability", f"{k} mD", "Permeability > 15 mD causes excessive acid leakoff.", "Favors Matrix Acidizing instead.")
        if min_str or acid_compat:
            add_sup("Mineralogy / Compatibility", acid_compat or min_str, "Acid reactivity context available.", "Supports screening.")
        concerns.append("Acid fracturing requires leakoff control and closure-stress-resistant etched conductivity; distinguish from matrix acidizing below frac gradient.")

    elif name == "ESP":
        if tvd is not None:
            if tvd <= 15000.0:
                add_sup("True Vertical Depth", f"{tvd} ft", "Within 15,000 ft ESP cable/motor limit.", "Mechanically feasible depth.")
            else:
                add_lim("True Vertical Depth", f"{tvd} ft", "Exceeds 15,000 ft ESP depth limit.", "Rejects ESP.")
        if mu is not None:
            if mu <= 300.0:
                add_sup("Oil Viscosity", f"{mu} cP", "Within centrifugal stage viscosity envelope (<= 300 cP).", "Acceptable hydraulic efficiency.")
            else:
                add_lim("Oil Viscosity", f"{mu} cP", "High viscosity (> 300 cP) severely derates centrifugal head.", "Unsuitable; favors PCP.")
        if gor is not None:
            if gor <= 2000.0:
                add_sup("Producing GOR", f"{gor:.0f} scf/STB", "Manageable free-gas fraction at pump intake.", "Acceptable with gas separator check.")
            else:
                add_lim("Producing GOR", f"{gor:.0f} scf/STB", "High GOR (> 2,000 scf/STB) risks gas lock.", "Unsuitable without rotary gas separator.")
        has_curve = bool(lift.get("esp_pump_curve") and len(lift["esp_pump_curve"]) >= 4)
        if has_curve:
            add_sup("ESP Pump Curve", f"{len(lift['esp_pump_curve'])} curve points", "Vendor head-rate-efficiency curve supplied.", "Enables exact operating-point match.")
        else:
            conditional_notes.append("No 4+ point vendor ESP pump curve uploaded; current evaluation uses dimensionless screening parameters only.")
        if ql is not None:
            add_sup("Current Liquid Rate", f"{ql:.1f} STB/d", "Establishes baseline lift capacity requirement.", "Guides stage count & BEP selection.")
        concerns.append("ESP suitability requires matching pump intake pressure above bubble point or verifying free-gas handling at pump setting depth.")

    elif name == "Gas Lift":
        ag = lift.get("gl_available_gas_mscfd")
        ip = lift.get("gl_injection_pressure_psi")
        if ag is not None:
            if ag >= 150.0:
                add_sup("Available Lift Gas", f"{ag} Mscf/d", "Meets >= 150 Mscf/d continuous gas-lift threshold.", "Supports GLR augmentation.")
            else:
                add_lim("Available Lift Gas", f"{ag} Mscf/d", "Below 150 Mscf/d minimum supply.", "Insufficient lift gas.")
        if ip is not None:
            if ip >= 600.0:
                add_sup("Injection Pressure", f"{ip} psi", "Meets >= 600 psi surface header threshold.", "Supports unloading & valve injection check.")
            else:
                add_lim("Injection Pressure", f"{ip} psi", "Below 600 psi minimum; cannot overcome tubing pressure at valve depth.", "Rejects gas lift.")
        if tubing_id is not None and tvd is not None:
            add_sup("Tubing ID / TVD", f"{tubing_id} in / {tvd} ft", "Defines multiphase tubing gradient & unloading depth.", "Enables Beggs-Brill VLP sweep.")
        if not lift.get("gl_valve_depth_ft"):
            conditional_notes.append("Gas-lift valve mandrel depth not specified; screening assumes 65% of TVD.")
        concerns.append("Available gas alone does not prove suitability; injection pressure must exceed flowing tubing pressure at valve depth without excessive frictional backpressure.")

    elif name == "Sucker Rod Pump":
        if tvd is not None:
            if tvd <= 12000.0:
                add_sup("True Vertical Depth", f"{tvd} ft", "Within 12,000 ft rod-string tensile limit.", "Supports beam pumping.")
            else:
                add_lim("True Vertical Depth", f"{tvd} ft", "Exceeds 12,000 ft rod-string depth limit.", "Rejects SRP.")
        if ql is not None:
            if ql <= 1800.0:
                add_sup("Liquid Rate", f"{ql:.1f} STB/d", "Within rod-pump volumetric displacement capacity (<= 1,800 BFPD).", "Supports SRP sizing.")
            else:
                add_lim("Liquid Rate", f"{ql:.1f} STB/d", "Exceeds 1,800 BFPD SRP capacity.", "Favors ESP.")
        if gor is not None and gor > 1500.0:
            add_lim("Producing GOR", f"{gor:.0f} scf/STB", "High GOR (> 1,500 scf/STB) risks gas interference/locking.", "Reduces volumetric efficiency.")
        concerns.append("Verify dogleg severity / borehole deviation and downhole gas anchor sizing before finalizing rod string design.")

    elif name == "Workover / Cleanout":
        if tcond:
            if any(tok in tcond.lower() for tok in ("scale", "restriction", "plug", "paraffin", "debris")):
                add_sup("Tubing Condition", tcond, "Recorded wellbore restriction / deposition.", "Supports mechanical/chemical cleanout.")
            else:
                add_lim("Tubing Condition", tcond, "No scale, paraffin, or mechanical restriction recorded.", "Workover VLP shift not justified.")
        if pi_val is not None:
            add_sup("Productivity Index", f"{pi_val:.4f} STB/d/psi", f"Current drawdown Pr={pr} - Pwf={pwf} psi.", "Baseline deliverability reference.")
        concerns.append("Cleanout only restores wellbore ID/roughness; it will not improve formation permeability or reservoir pressure.")

    elif name == "Water Shutoff":
        if wc is not None:
            if wc >= 35.0:
                add_sup("Water Cut", f"{wc:.1f}%", "Elevated water cut (>= 35%) indicates material water handling burden.", "Warrants diagnostic water-entry check.")
            else:
                add_lim("Water Cut", f"{wc:.1f}%", "Water cut < 35%; shutoff intervention not warranted.", "Unsuitable at current water cut.")
        if prod.get("plt_water_entry_confirmed") is True:
            add_sup("PLT Water Entry", "Confirmed", "Production logging identified discrete water-producing interval.", "Supports targeted shutoff.")
        if comp.get("zonal_isolation_feasible") is True:
            add_sup("Zonal Isolation", "Feasible", "Completion allows mechanical/chemical zonal isolation.", "Supports safe placement.")
        concerns.append("High water cut alone never justifies water shutoff; without PLT confirmation and zonal isolation, treatment can shut off oil pay.")

    # Add baseline production context if available
    if qo is not None and pr is not None and pwf is not None and not supporting and not limiting:
        add_sup("Current Rate / Drawdown", f"{qo} STB/d @ {pr}-{pwf} psi", "Measured operating point.", "Provides baseline nodal anchor.")

    # Map 3-way Suitability Classification strictly aligned with screening rules & data completeness
    if status == "NOT_SUITABLE":
        suit_status = "UNSUITABLE"
    elif status == "INSUFFICIENT_DATA" or conditional_notes:
        suit_status = "CONDITIONALLY SUITABLE"
    else:
        suit_status = "SUITABLE"

    if suit_status == "UNSUITABLE":
        conclusion = f"{name} is UNSUITABLE under current well conditions: {'; '.join(rej or nosat)}."
    elif suit_status == "CONDITIONALLY SUITABLE":
        reasons_txt = "; ".join(miss + conditional_notes)
        conclusion = f"{name} is CONDITIONALLY SUITABLE: screening checks pass where data exist, but requires additional data/validation ({reasons_txt}) before execution."
    else:
        conclusion = f"{name} is SUITABLE for further engineering design: all screening criteria are satisfied by the selected well's parameters (model: {model})."

    return {
        "suitability_status": suit_status,
        "supporting_factors": supporting,
        "limiting_factors": limiting,
        "missing_inputs": missing_items,
        "engineering_concerns": concerns + conditional_notes,
        "conclusion": conclusion,
    }
