"""Independent FastAPI Application for WELLOPTIMA AI (Port 8050)."""
from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Any, Dict, Optional

from app.models import ConditionRequest, FailureSimRequest, OperationSimRequest, WellPatchPayload, WellPayload, WhatIfSimRequest
from app.physics.failure_simulator import simulate_operation_failure
from app.physics.operations import evaluate_current_condition, screen_all_operations, simulate_operation_impact
from app.physics.what_if_simulator import simulate_what_if
from app.storage import WellOptimaStore, build_illustrative_well_payload

app = FastAPI(title="WELLOPTIMA AI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

store = WellOptimaStore()


@app.get("/api/v1/health")
def health() -> Dict[str, str]:
    return {"status": "healthy", "app": "WELLOPTIMA AI", "version": "1.0.0"}


@app.get("/api/v1/wells")
def list_wells():
    return store.list_wells()


@app.post("/api/v1/wells")
def create_well(payload: WellPayload):
    existing = [w for w in store.list_wells() if w["code"].lower() == payload.code.strip().lower()]
    if existing:
        raise HTTPException(status_code=400, detail=f"Well code '{payload.code}' already exists.")
    return store.create_well(payload.model_dump())


@app.post("/api/v1/wells/sample")
def create_sample_well():
    sample = build_illustrative_well_payload()
    existing = [w for w in store.list_wells() if w["code"] == sample["code"]]
    if existing:
        return existing[0]
    return store.create_well(sample)


@app.get("/api/v1/wells/{well_id}")
def get_well(well_id: int):
    w = store.get_well(well_id)
    if not w:
        raise HTTPException(status_code=404, detail="Well not found")
    return w


@app.patch("/api/v1/wells/{well_id}")
def patch_well(well_id: int, patch: WellPatchPayload):
    w = store.update_well(well_id, patch.model_dump(exclude_unset=True))
    if not w:
        raise HTTPException(status_code=404, detail="Well not found")
    return w


@app.delete("/api/v1/wells/{well_id}")
def delete_well(well_id: int):
    ok = store.delete_well(well_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Well not found")
    return {"deleted": True, "well_id": well_id}


@app.post("/api/v1/wells/{well_id}/condition")
def get_well_condition(well_id: int, req: Optional[ConditionRequest] = Body(default=None)):
    w = store.get_well(well_id)
    if not w:
        raise HTTPException(status_code=404, detail="Well not found")
    ov = req.model_dump(exclude_unset=True) if req else {}
    cond = evaluate_current_condition(w, ov)
    cond.pop("effective_well", None)
    cond["eligibility"] = screen_all_operations(w, cond)
    return cond


@app.post("/api/v1/wells/{well_id}/simulate")
def simulate_operation(well_id: int, req: OperationSimRequest):
    w = store.get_well(well_id)
    if not w:
        raise HTTPException(status_code=404, detail="Well not found")
    res = simulate_operation_impact(
        w,
        operation_name=req.operation_name,
        parameters=req.parameters,
        oil_price_usd_bbl=req.oil_price_usd_bbl,
        discount_rate_pct=req.discount_rate_pct,
        opex_per_bbl_usd=req.opex_per_bbl_usd,
        horizon_months=req.horizon_months,
        capex_override_usd=req.capex_override_usd,
        ipr_model=req.ipr_model,
    )
    if "current_condition" in res and isinstance(res["current_condition"], dict):
        res["current_condition"].pop("effective_well", None)
    if req.save_simulation and res.get("status") == "ok":
        store.save_simulation(well_id, res["selected_operation"], req.model_dump(), res)
    return res


@app.get("/api/v1/wells/{well_id}/simulations")
def list_well_simulations(well_id: int):
    if not store.get_well(well_id):
        raise HTTPException(status_code=404, detail="Well not found")
    return store.list_simulations(well_id)


@app.post("/api/v1/wells/{well_id}/simulate-failure")
def simulate_well_failure(well_id: int, req: FailureSimRequest):
    w = store.get_well(well_id)
    if not w:
        raise HTTPException(status_code=404, detail="Well not found")
    res = simulate_operation_failure(
        w,
        operation_name=req.operation_name,
        failure_scenario=req.failure_scenario,
        expected_params=req.expected_params,
        failure_params=req.failure_params,
        economics_params=req.economics_params,
        ipr_model=req.ipr_model,
    )
    if req.save_scenario and res.get("status") == "ok":
        saved = store.save_scenario(
            well_id=well_id,
            scenario_name=req.scenario_name or f"{req.operation_name} — {req.failure_scenario}",
            scenario_type="operation_failure",
            selected_operation=req.operation_name,
            original_snapshot={"reservoir": w.get("reservoir"), "pvt": w.get("pvt"), "production": w.get("production"), "completion": w.get("completion"), "lift": w.get("lift")},
            modified_snapshot={"expected_params": req.expected_params, "failure_params": req.failure_params, "failure_scenario": req.failure_scenario},
            result=res,
            assumptions=res.get("assumptions", {}),
            validation_status=res.get("status", "ok"),
        )
        res["saved_scenario"] = saved
    return res


@app.post("/api/v1/wells/{well_id}/simulate-what-if")
def simulate_well_what_if(well_id: int, req: WhatIfSimRequest):
    w = store.get_well(well_id)
    if not w:
        raise HTTPException(status_code=404, detail="Well not found")
    res = simulate_what_if(
        w,
        modified_params=req.modified_params,
        scenario_name=req.scenario_name,
        economics_params=req.economics_params,
        ipr_model=req.ipr_model,
    )
    if req.save_scenario and res.get("status") == "ok":
        saved = store.save_scenario(
            well_id=well_id,
            scenario_name=req.scenario_name,
            scenario_type="what_if",
            selected_operation="What-If Parameter Sensitivity",
            original_snapshot={"reservoir": w.get("reservoir"), "pvt": w.get("pvt"), "production": w.get("production"), "completion": w.get("completion"), "lift": w.get("lift")},
            modified_snapshot=req.modified_params,
            result=res,
            assumptions={"modified_params": req.modified_params, "economics_params": req.economics_params},
            validation_status=res.get("status", "ok"),
        )
        res["saved_scenario"] = saved
    return res


@app.get("/api/v1/wells/{well_id}/scenarios")
def list_well_scenarios(well_id: int, scenario_type: Optional[str] = None):
    if not store.get_well(well_id):
        raise HTTPException(status_code=404, detail="Well not found")
    return store.list_scenarios(well_id, scenario_type=scenario_type)


@app.delete("/api/v1/scenarios/{scenario_id}")
def delete_well_scenario(scenario_id: int):
    ok = store.delete_scenario(scenario_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Scenario not found")
    return {"deleted": True, "scenario_id": scenario_id}
