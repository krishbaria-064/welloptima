"""Independent Unit & API Integration Tests for WELLOPTIMA AI."""
import math
from fastapi.testclient import TestClient

from app.main import app
from app.storage import WellOptimaStore, build_illustrative_well_payload
from app.physics.well_basics import compute_well_basics
from app.physics.inflow import compute_ipr, invert_ipr_pwf
from app.physics.outflow import compute_vlp_curve
from app.physics.skin_damage import compute_skin_damage
from app.physics.operations import evaluate_current_condition, simulate_operation_impact
from app.physics.failure_simulator import simulate_operation_failure
from app.physics.what_if_simulator import simulate_what_if


def _sample_well():
    return build_illustrative_well_payload()


def test_basics_hand_calculation_and_zero_safety():
    res = compute_well_basics(240.0, 60.0, 120000.0, 3200.0, 2600.0)
    assert res["liquid_rate_stbd"] == 300.0
    assert res["water_cut_pct"] == 20.0
    assert res["gor_scf_stb"] == 500.0
    assert res["drawdown_psi"] == 600.0
    assert abs(res["pi_stbd_psi"] - 0.4) < 1e-4
    assert len(res["traces"]) == 4

    # Zero oil rate / zero drawdown must not crash
    bad = compute_well_basics(0.0, 0.0, 5000.0, 2000.0, 2100.0)
    assert bad["water_cut_pct"] is None
    assert bad["gor_scf_stb"] is None
    assert bad["pi_stbd_psi"] is None


def test_ipr_models_and_analytical_inversion():
    # Saturated Vogel
    v = compute_ipr(2200.0, 1400.0, 300.0, bubble_point_psi=2500.0)
    assert v["status"] == "ok"
    assert v["model"] == "vogel"
    assert len(v["curve"]) >= 50
    u = 1400.0 / 2200.0
    expected_qmax = 300.0 / (1.0 - 0.2 * u - 0.8 * (u ** 2))
    assert abs(v["aofp_stbd"] - expected_qmax) < 0.5
    assert abs(invert_ipr_pwf(v, 300.0) - 1400.0) < 1.0

    # Composite Linear-Vogel
    c = compute_ipr(3200.0, 2600.0, 240.0, bubble_point_psi=1800.0)
    assert c["model"] == "composite"
    assert abs(c["rate_at_pb_stbd"] - 560.0) < 0.2
    assert abs(c["aofp_stbd"] - 960.0) < 0.2


def test_skin_and_missing_data_refusal():
    sk = compute_skin_damage(35.0, 35.0, 3200.0, 2600.0, 240.0, 2.2, 1.25, 1000.0, 0.35)
    assert sk["status"] == "ok"
    ln_g = math.log(1000.0 / 0.35) - 0.75
    expected_s = ((0.00708 * 35.0 * 35.0 * 600.0) / (240.0 * 2.2 * 1.25)) - ln_g
    assert abs(sk["skin_factor"] - expected_s) < 0.01

    miss = compute_skin_damage(None, 35.0, 3200.0, 2600.0, 240.0, None, 1.25, 1000.0, 0.35)
    assert miss["status"] == "insufficient_data"
    assert miss["skin_factor"] is None


def test_condition_sensitivity_and_nodal_equilibrium():
    w = _sample_well()
    base = evaluate_current_condition(w)
    assert base["nodal"]["status"] == "ok"
    op_b = base["nodal"]["operating_point"]
    assert op_b is not None

    # Check Nodal residual near zero
    p_in = invert_ipr_pwf(base["ipr"], op_b["oil_rate_stbd"])
    assert abs(p_in - op_b["pwf_psi"]) < 2.0

    # Higher reservoir pressure boosts AOFP & operating rate
    high_pr = evaluate_current_condition(w, {"current_pressure_psi": 3550.0})
    assert high_pr["ipr"]["aofp_stbd"] > base["ipr"]["aofp_stbd"]
    assert high_pr["nodal"]["operating_point"]["oil_rate_stbd"] > op_b["oil_rate_stbd"]

    # Lower skin improves PI & operating rate
    low_skin = evaluate_current_condition(w, {"skin_override": 1.0})
    assert low_skin["ipr"]["pi_stbd_psi"] > base["ipr"]["pi_stbd_psi"]
    assert low_skin["nodal"]["operating_point"]["oil_rate_stbd"] > op_b["oil_rate_stbd"]


def test_curve_shift_invariance_and_eligibility_blocking():
    w = _sample_well()
    # Acidizing shifts IPR only (VLP constant)
    acid = simulate_operation_impact(w, "Matrix Acidizing", {"target_post_skin": 1.0})
    assert acid["status"] == "ok"
    assert acid["ipr_shifted"] is True
    assert acid["vlp_shifted"] is False
    assert acid["after"]["oil_rate_stbd"] > acid["before"]["oil_rate_stbd"]

    # ESP shifts VLP only (IPR constant)
    esp = simulate_operation_impact(w, "ESP")
    assert esp["status"] == "ok"
    assert esp["ipr_shifted"] is False
    assert esp["vlp_shifted"] is True
    assert esp["after"]["oil_rate_stbd"] > esp["before"]["oil_rate_stbd"]

    # SRP renders displacement capacity vs inflow (no fake ESP VLP)
    srp = simulate_operation_impact(w, "Sucker Rod Pump")
    assert srp["status"] == "ok"
    assert srp["representation_type"] == "pump_capacity_vs_inflow"
    assert srp["ipr_shifted"] is False and srp["vlp_shifted"] is False

    # Water shutoff rejected because WC < 35% and PLT is False
    ws = simulate_operation_impact(w, "Water Shutoff")
    assert ws["status"] == "blocked"
    assert ws["eligibility"]["status"] == "NOT_SUITABLE"


def test_api_sqlite_crud_and_simulation(tmp_path, monkeypatch):
    tmp_store = WellOptimaStore(db_path=tmp_path / "test_wo.db")
    monkeypatch.setattr("app.main.store", tmp_store)
    client = TestClient(app)

    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/wells").json() == []

    # Load illustrative well
    r = client.post("/api/v1/wells/sample")
    assert r.status_code == 200
    wid = r.json()["id"]

    # Patch incomplete missing stress & verify Hydraulic Fracturing flips to INSUFFICIENT_DATA
    client.patch(f"/api/v1/wells/{wid}", json={"reservoir": {"min_horizontal_stress_psi": None}})
    cond = client.post(f"/api/v1/wells/{wid}/condition", json={}).json()
    frac_e = next(e for e in cond["eligibility"] if e["operation_name"] == "Hydraulic Fracturing")
    assert frac_e["status"] == "INSUFFICIENT_DATA"

    # Simulate Matrix Acidizing & persist
    sim = client.post(f"/api/v1/wells/{wid}/simulate", json={"operation_name": "Matrix Acidizing", "save_simulation": True}).json()
    assert sim["status"] == "ok"
    assert len(client.get(f"/api/v1/wells/{wid}/simulations").json()) == 1

    # Delete well
    assert client.delete(f"/api/v1/wells/{wid}").status_code == 200
    assert client.get("/api/v1/wells").json() == []


def test_linear_vogel_composite_ipr_modes_and_bounds():
    # 1. Linear PI IPR (undersaturated)
    lin = compute_ipr(3200.0, 2600.0, 240.0, bubble_point_psi=1800.0, model_choice="linear")
    assert lin["status"] == "ok"
    assert lin["model"] == "linear"
    assert abs(lin["pi_stbd_psi"] - 0.4) < 1e-4
    assert abs(lin["aofp_stbd"] - 1280.0) < 0.2
    assert lin["pressure_reference"] == "psig (Bottom-Hole Gauge)"
    assert lin["rate_basis"].startswith("oil_rate_stbd")
    # Verify monotonic decrease in Pwf as qo increases
    rates = [p["oil_rate_stbd"] for p in lin["curve"]]
    pressures = [p["pwf_psi"] for p in lin["curve"]]
    assert all(rates[i] <= rates[i + 1] for i in range(len(rates) - 1))
    assert all(pressures[i] >= pressures[i + 1] for i in range(len(pressures) - 1))

    # 2. Vogel IPR (saturated)
    vog = compute_ipr(2200.0, 1400.0, 300.0, bubble_point_psi=2500.0, model_choice="vogel")
    assert vog["status"] == "ok"
    assert vog["model"] == "vogel"
    assert len(vog["curve"]) >= 50

    # 3. Composite IPR (Pr > Pb > Pwf)
    comp = compute_ipr(3200.0, 1400.0, 720.0, bubble_point_psi=1800.0, model_choice="composite")
    assert comp["status"] == "ok"
    assert comp["model"] == "composite"
    assert abs(invert_ipr_pwf(comp, 720.0) - 1400.0) < 1.0


def test_multiphase_vlp_losses_and_parameter_sensitivity():
    base_vlp = compute_vlp_curve(
        thp_psi=350.0,
        tubing_id_in=2.441,
        tvd_ft=8500.0,
        md_ft=8700.0,
        water_cut_pct=20.0,
        gor_scf_stb=500.0,
        oil_api=32.0,
        oil_viscosity_cp=2.2,
        oil_fvf_rb_stb=1.25,
        gas_sg=0.72,
        water_sg=1.05,
        reservoir_temp_f=190.0,
        roughness_in=0.0006,
        water_viscosity_cp=0.5,
        surface_tension_dynes_cm=28.0,
        max_oil_rate=960.0,
    )
    assert base_vlp["status"] == "ok"
    assert len(base_vlp["curve"]) >= 12
    pt_mid = base_vlp["curve"][len(base_vlp["curve"]) // 2]
    assert pt_mid["hydrostatic_psi"] > 0.0
    assert pt_mid["friction_psi"] > 0.0
    assert pt_mid["acceleration_psi"] >= 0.0
    assert abs((pt_mid["hydrostatic_psi"] + pt_mid["friction_psi"] + pt_mid["acceleration_psi"]) - pt_mid["total_dp_psi"]) < 0.5

    # Smaller tubing ID increases friction & required Pwf at high rate
    tight_vlp = compute_vlp_curve(
        thp_psi=350.0, tubing_id_in=1.995, tvd_ft=8500.0, md_ft=8700.0,
        water_cut_pct=20.0, gor_scf_stb=500.0, oil_api=32.0, oil_viscosity_cp=2.2,
        oil_fvf_rb_stb=1.25, gas_sg=0.72, water_sg=1.05, reservoir_temp_f=190.0,
        roughness_in=0.0006, water_viscosity_cp=0.5, surface_tension_dynes_cm=28.0, max_oil_rate=960.0,
    )
    assert tight_vlp["curve"][-1]["pwf_psi"] > base_vlp["curve"][-1]["pwf_psi"]

    # Higher water cut increases hydrostatic gradient & required Pwf
    wet_vlp = compute_vlp_curve(
        thp_psi=350.0, tubing_id_in=2.441, tvd_ft=8500.0, md_ft=8700.0,
        water_cut_pct=50.0, gor_scf_stb=500.0, oil_api=32.0, oil_viscosity_cp=2.2,
        oil_fvf_rb_stb=1.25, gas_sg=0.72, water_sg=1.05, reservoir_temp_f=190.0,
        roughness_in=0.0006, water_viscosity_cp=0.5, surface_tension_dynes_cm=28.0, max_oil_rate=960.0,
    )
    assert wet_vlp["curve"][0]["hydrostatic_psi"] > base_vlp["curve"][0]["hydrostatic_psi"]


def test_nodal_brentq_convergence_and_missing_data_handling():
    w = _sample_well()
    cond = evaluate_current_condition(w)
    nodal = cond["nodal"]
    assert nodal["status"] == "ok"
    assert nodal["convergence_status"].startswith("Converged")
    op = nodal["operating_point"]
    assert op["pressure_difference_psi"] < 0.05
    assert abs(op["ipr_pwf_at_intersection_psi"] - op["vlp_pwf_at_intersection_psi"]) < 0.05
    assert op["vlp_breakdown"] is not None

    # Missing tubing ID refuses VLP cleanly without fabricating curve
    w_missing = _sample_well()
    w_missing["completion"]["tubing_id_in"] = None
    cond_miss = evaluate_current_condition(w_missing)
    assert cond_miss["vlp"]["status"] == "insufficient_data"
    assert cond_miss["vlp"]["curve"] == []
    assert cond_miss["nodal"]["status"] == "insufficient_data"


def test_fracturing_gas_lift_and_water_shutoff_rules():
    w = _sample_well()
    # Hydraulic Fracturing shifts IPR only, keeps VLP identical
    frac = simulate_operation_impact(w, "Hydraulic Fracturing", {"xf_ft": 350.0, "kf_w_md_ft": 2500.0})
    assert frac["status"] == "ok"
    assert frac["ipr_shifted"] is True
    assert frac["vlp_shifted"] is False
    assert frac["after"]["oil_rate_stbd"] > frac["before"]["oil_rate_stbd"]
    assert {"oil_rate_stbd", "liquid_rate_stbd", "water_cut_pct", "pwf_psi", "skin", "pi_stbd_psi"}.issubset(set(frac["before"].keys()))

    # Gas Lift shifts VLP only, generates multi-rate family, keeps IPR identical
    gl = simulate_operation_impact(w, "Gas Lift", {"gas_inj_mscfd": 600.0})
    assert gl["status"] == "ok"
    assert gl["ipr_shifted"] is False
    assert gl["vlp_shifted"] is True
    assert gl["extra_curves"]["gas_lift_vlp_family"] is not None
    assert len(gl["extra_curves"]["gas_lift_vlp_family"]) >= 3
    assert gl["after"]["oil_rate_stbd"] > gl["before"]["oil_rate_stbd"]

    # Water Shutoff with PLT & high WC must NOT assume automatic WC drop when water_reduction_pct=0
    w_wet = _sample_well()
    w_wet["production"]["water_rate_stbd"] = 360.0  # WC = 60%
    w_wet["production"]["plt_water_entry_confirmed"] = True
    w_wet["completion"]["zonal_isolation_feasible"] = True
    ws_zero = simulate_operation_impact(w_wet, "Water Shutoff", {"water_reduction_pct": 0.0})
    assert ws_zero["status"] == "ok"
    assert ws_zero["vlp_shifted"] is False
    assert abs(ws_zero["after"]["water_cut_pct"] - ws_zero["before"]["water_cut_pct"]) < 0.01
    ws_50 = simulate_operation_impact(w_wet, "Water Shutoff", {"water_reduction_pct": 50.0})
    assert ws_50["vlp_shifted"] is True
    assert ws_50["after"]["water_cut_pct"] < ws_50["before"]["water_cut_pct"]


def test_overlay_curve_completeness_for_matrix_acidizing():
    w = _sample_well()
    sim = simulate_operation_impact(w, "Matrix Acidizing", {"target_post_skin": 0.575})
    assert sim["status"] == "ok"
    ov = sim["overlay_curve"]
    assert len(ov) >= 50
    ipr_b_pts = [p for p in ov if p["ipr_before_pwf_psi"] is not None]
    ipr_a_pts = [p for p in ov if p["ipr_after_pwf_psi"] is not None]
    vlp_b_pts = [p for p in ov if p["vlp_before_pwf_psi"] is not None]
    assert len(ipr_b_pts) >= 40
    assert len(ipr_a_pts) >= 50
    assert len(vlp_b_pts) >= 30
    # IPR starts at Pr at q=0 and monotonically decreases
    assert ipr_b_pts[0]["oil_rate_stbd"] == 0.0
    assert abs(ipr_b_pts[0]["ipr_before_pwf_psi"] - w["reservoir"]["current_pressure_psi"]) < 0.5
    assert all(ipr_b_pts[i]["ipr_before_pwf_psi"] >= ipr_b_pts[i + 1]["ipr_before_pwf_psi"] for i in range(len(ipr_b_pts) - 1))
    assert all(ipr_a_pts[i]["ipr_after_pwf_psi"] >= ipr_a_pts[i + 1]["ipr_after_pwf_psi"] for i in range(len(ipr_a_pts) - 1))
    # No NaN or infinite values
    for p in ov:
        for k, v in p.items():
            if v is not None:
                assert math.isfinite(v)


def test_operation_failure_simulator_cases_1_and_2():
    w = _sample_well()
    w["reservoir"]["skin_factor"] = 8.0

    # Test 1: Acidizing failure (skin +8 -> expected +2, failure +5)
    res1 = simulate_operation_failure(
        w,
        operation_name="Matrix Acidizing",
        failure_scenario="Partial Skin Reduction",
        expected_params={"expected_post_skin": 2.0},
        failure_params={"failure_post_skin": 5.0},
        economics_params={"intervention_cost_usd": 120000.0},
    )
    assert res1["status"] == "ok"
    assert res1["ipr_shifted"] is True
    assert res1["vlp_shifted"] is False
    assert res1["expected"]["oil_rate_stbd"] > res1["failure"]["oil_rate_stbd"] > res1["original"]["oil_rate_stbd"]
    assert res1["deltas"]["improvement_not_achieved_stbd"] > 0

    # Test 2: Acidizing ineffective (failure skin == original skin, zero invented uplift)
    orig_skin_calc = res1["original"]["skin"]
    res2 = simulate_operation_failure(
        w,
        operation_name="Matrix Acidizing",
        failure_scenario="Ineffective Treatment",
        expected_params={"expected_post_skin": 2.0},
        failure_params={"failure_post_skin": orig_skin_calc},
        economics_params={"intervention_cost_usd": 120000.0},
    )
    assert res2["status"] == "ok"
    assert abs(res2["failure"]["oil_rate_stbd"] - res2["original"]["oil_rate_stbd"]) < 0.05
    assert abs(res2["deltas"]["failure_incremental_oil_stbd"]) < 0.05
    assert res2["economics"]["failure"]["net_cash_flow_horizon_usd"] < 0


def test_what_if_simulator_cases_3_4_5_and_6():
    w = _sample_well()
    w["reservoir"]["skin_factor"] = 8.0
    w["reservoir"]["current_pressure_psi"] = 3200.0
    w["production"]["oil_rate_stbd"] = 240.0
    w["production"]["water_rate_stbd"] = 60.0  # WC = 20%

    # Test 3: Skin +8 -> +3
    r3 = simulate_what_if(w, {"skin": 3.0}, "Skin +3")
    assert r3["status"] == "ok"
    assert r3["ipr_shifted"] is True and r3["vlp_shifted"] is False
    assert r3["modified"]["oil_rate_stbd"] > r3["baseline"]["oil_rate_stbd"]

    # Test 4: Reservoir pressure 3200 -> 3000 psi (reduced flowing rate) and 2800 psi (well dies under natural flow)
    r4_3000 = simulate_what_if(w, {"current_pressure_psi": 3000.0}, "Pr 3000")
    assert r4_3000["status"] == "ok"
    assert r4_3000["ipr_shifted"] is True and r4_3000["vlp_shifted"] is False
    assert r4_3000["modified"]["oil_rate_stbd"] < r4_3000["baseline"]["oil_rate_stbd"]

    r4_2800 = simulate_what_if(w, {"current_pressure_psi": 2800.0}, "Pr 2800")
    assert r4_2800["status"] == "ok"
    assert r4_2800["modified"]["aofp_stbd"] < r4_2800["baseline"]["aofp_stbd"]
    assert r4_2800["modified"]["oil_rate_stbd"] is None  # Outflow > Inflow at 350 psi THP; no fake operating point!

    # Test 5: Water cut 20% -> 40%
    r5 = simulate_what_if(w, {"water_cut_pct": 40.0}, "WC 40%")
    assert r5["status"] == "ok"
    assert r5["ipr_shifted"] is False and r5["vlp_shifted"] is True
    assert r5["modified"]["water_cut_pct"] == 40.0
    assert r5["modified"]["oil_rate_stbd"] < r5["baseline"]["oil_rate_stbd"]

    # Test 6: Insufficient data (missing tubing ID)
    w_miss = _sample_well()
    w_miss["completion"]["tubing_id_in"] = None
    f_miss = simulate_operation_failure(w_miss, "Matrix Acidizing", "Ineffective Treatment", {"expected_post_skin": 2.0})
    assert f_miss["status"] == "INSUFFICIENT_DATA"
    assert len(f_miss["missing_parameters"]) > 0
    wi_miss = simulate_what_if(w_miss, {"skin": 3.0}, "Missing Tubing")
    assert wi_miss["status"] == "INSUFFICIENT_DATA"


def test_scenario_persistence_api_and_well_immutability(tmp_path, monkeypatch):
    tmp_store = WellOptimaStore(db_path=tmp_path / "test_scenarios.db")
    monkeypatch.setattr("app.main.store", tmp_store)
    client = TestClient(app)

    w = client.post("/api/v1/wells/sample").json()
    wid = w["id"]
    orig_k = w["reservoir"]["permeability_md"]
    orig_pr = w["reservoir"]["current_pressure_psi"]

    # Save failure scenario
    f_resp = client.post(f"/api/v1/wells/{wid}/simulate-failure", json={
        "operation_name": "Matrix Acidizing",
        "failure_scenario": "Partial Skin Reduction",
        "expected_params": {"expected_post_skin": 2.0},
        "failure_params": {"failure_post_skin": 5.0},
        "save_scenario": True,
    })
    assert f_resp.status_code == 200
    assert f_resp.json()["saved_scenario"]["id"] > 0

    # Save what-if scenario
    wi_resp = client.post(f"/api/v1/wells/{wid}/simulate-what-if", json={
        "scenario_name": "Depletion 2800",
        "modified_params": {"current_pressure_psi": 2800.0},
        "save_scenario": True,
    })
    assert wi_resp.status_code == 200
    wi_sid = wi_resp.json()["saved_scenario"]["id"]

    # List scenarios
    all_sc = client.get(f"/api/v1/wells/{wid}/scenarios").json()
    assert len(all_sc) == 2

    # Original well record must be completely untouched
    w_after = client.get(f"/api/v1/wells/{wid}").json()
    assert w_after["reservoir"]["permeability_md"] == orig_k
    assert w_after["reservoir"]["current_pressure_psi"] == orig_pr

    # Delete scenario does not delete well
    assert client.delete(f"/api/v1/scenarios/{wi_sid}").status_code == 200
    assert len(client.get(f"/api/v1/wells/{wid}/scenarios").json()) == 1
    assert client.get(f"/api/v1/wells/{wid}").status_code == 200


def test_operation_suitability_analysis_explanations():
    from app.physics.operations import screen_all_operations

    w = _sample_well()
    cond = evaluate_current_condition(w)
    elig = screen_all_operations(w, cond)
    assert len(elig) == 8
    for op in elig:
        assert op["suitability_status"] in {"SUITABLE", "UNSUITABLE", "CONDITIONALLY SUITABLE"}
        assert isinstance(op["supporting_factors"], list)
        assert isinstance(op["limiting_factors"], list)
        assert isinstance(op["missing_inputs"], list)
        assert isinstance(op["engineering_concerns"], list)
        assert len(op["conclusion"]) > 20

    # Matrix Acidizing should cite actual skin (+11.50) and permeability (35 mD)
    acid = next(e for e in elig if e["operation_name"] == "Matrix Acidizing")
    assert acid["suitability_status"] in {"SUITABLE", "CONDITIONALLY SUITABLE"}
    assert any("11.5" in f["value"] for f in acid["supporting_factors"])

    # Water Shutoff should be UNSUITABLE with WC < 35% cited
    ws = next(e for e in elig if e["operation_name"] == "Water Shutoff")
    assert ws["suitability_status"] == "UNSUITABLE"
    assert any("17." in f["value"] for f in ws["limiting_factors"])

    # Changing skin override to 1.0 dynamically flips Matrix Acidizing to UNSUITABLE
    cond_low_skin = evaluate_current_condition(w, {"skin_override": 1.0})
    elig_low_skin = screen_all_operations(w, cond_low_skin)
    acid_low = next(e for e in elig_low_skin if e["operation_name"] == "Matrix Acidizing")
    assert acid_low["suitability_status"] == "UNSUITABLE"
    assert any("1.0" in f["value"] for f in acid_low["limiting_factors"])




