"""Pydantic models for WELLOPTIMA AI REST API."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ReservoirSpec(BaseModel):
    initial_pressure_psi: Optional[float] = None
    current_pressure_psi: Optional[float] = None
    temperature_f: Optional[float] = None
    permeability_md: Optional[float] = None
    porosity_pct: Optional[float] = None
    net_pay_ft: Optional[float] = None
    drainage_radius_ft: Optional[float] = None
    wellbore_radius_ft: Optional[float] = None
    bubble_point_psi: Optional[float] = None
    tvd_ft: Optional[float] = None
    lithology: Optional[str] = ""  # Sandstone | Carbonate | Limestone | Dolomite | Tight Sand
    mineralogy: Optional[str] = ""
    acid_compatibility: Optional[str] = ""  # Compatible | Incompatible | ""
    min_horizontal_stress_psi: Optional[float] = None
    youngs_modulus_psi: Optional[float] = None
    poissons_ratio: Optional[float] = None


class PvtSpec(BaseModel):
    oil_api: Optional[float] = None
    oil_viscosity_cp: Optional[float] = None
    oil_fvf_rb_stb: Optional[float] = None
    solution_gor_scf_stb: Optional[float] = None
    gas_sg: Optional[float] = None
    gas_viscosity_cp: Optional[float] = None
    water_viscosity_cp: Optional[float] = None
    gas_fvf_rb_scf: Optional[float] = None
    surface_tension_dynes_cm: Optional[float] = None
    water_sg: Optional[float] = 1.03


class ProductionTestSpec(BaseModel):
    oil_rate_stbd: Optional[float] = None
    water_rate_stbd: Optional[float] = None
    gas_rate_scfd: Optional[float] = None
    flowing_bhp_psi: Optional[float] = None
    tubing_head_pressure_psi: Optional[float] = None
    choke_64in: Optional[float] = None
    measured_skin: Optional[float] = None
    plt_water_entry_confirmed: Optional[bool] = None


class CompletionSpec(BaseModel):
    measured_depth_ft: Optional[float] = None
    tvd_ft: Optional[float] = None
    tubing_id_in: Optional[float] = None
    casing_id_in: Optional[float] = None
    roughness_in: Optional[float] = 0.0006
    inclination_deg: Optional[float] = 0.0
    completion_type: Optional[str] = "Cased & Perforated"
    tubing_condition: Optional[str] = "Good"
    zonal_isolation_feasible: Optional[bool] = None


class LiftContextSpec(BaseModel):
    current_method: str = "Natural Flow"
    esp_electrical_available: Optional[bool] = None
    esp_frequency_hz: Optional[float] = 60.0
    esp_stages: Optional[int] = 85
    esp_setting_depth_ft: Optional[float] = None
    esp_pump_curve: Optional[List[Dict[str, float]]] = None
    gl_available_gas_mscfd: Optional[float] = None
    gl_injection_pressure_psi: Optional[float] = None
    gl_injection_depth_ft: Optional[float] = None
    srp_plunger_diameter_in: Optional[float] = None
    srp_stroke_length_in: Optional[float] = None
    srp_spm: Optional[float] = None
    srp_efficiency_pct: Optional[float] = None


class WellPayload(BaseModel):
    code: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=128)
    field_name: str = ""
    location: str = ""
    formation: str = ""
    status: str = "Producing"
    is_illustrative: bool = False
    notes: str = ""
    reservoir: ReservoirSpec = Field(default_factory=ReservoirSpec)
    pvt: PvtSpec = Field(default_factory=PvtSpec)
    production: ProductionTestSpec = Field(default_factory=ProductionTestSpec)
    completion: CompletionSpec = Field(default_factory=CompletionSpec)
    lift: LiftContextSpec = Field(default_factory=LiftContextSpec)
    quality_tags: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


class WellPatchPayload(BaseModel):
    code: Optional[str] = None
    name: Optional[str] = None
    field_name: Optional[str] = None
    location: Optional[str] = None
    formation: Optional[str] = None
    status: Optional[str] = None
    notes: Optional[str] = None
    reservoir: Optional[Dict[str, Any]] = None
    pvt: Optional[Dict[str, Any]] = None
    production: Optional[Dict[str, Any]] = None
    completion: Optional[Dict[str, Any]] = None
    lift: Optional[Dict[str, Any]] = None
    quality_tags: Optional[Dict[str, Any]] = None


class ConditionRequest(BaseModel):
    ipr_model: str = "auto"  # auto | linear | vogel | composite
    tubing_id_in: Optional[float] = None
    tubing_head_pressure_psi: Optional[float] = None
    current_pressure_psi: Optional[float] = None
    skin_override: Optional[float] = None
    oil_viscosity_cp: Optional[float] = None


class OperationSimRequest(BaseModel):
    operation_name: Optional[str] = None
    ipr_model: str = "auto"
    parameters: Dict[str, Any] = Field(default_factory=dict)
    oil_price_usd_bbl: float = 70.0
    discount_rate_pct: float = 10.0
    opex_per_bbl_usd: float = 10.0
    horizon_months: int = 36
    capex_override_usd: Optional[float] = None
    save_simulation: bool = False


class FailureSimRequest(BaseModel):
    operation_name: str
    failure_scenario: str
    scenario_name: Optional[str] = None
    ipr_model: str = "auto"
    expected_params: Dict[str, Any] = Field(default_factory=dict)
    failure_params: Dict[str, Any] = Field(default_factory=dict)
    economics_params: Dict[str, Any] = Field(default_factory=dict)
    save_scenario: bool = False


class WhatIfSimRequest(BaseModel):
    scenario_name: str = "Custom Scenario"
    ipr_model: str = "auto"
    modified_params: Dict[str, Any] = Field(default_factory=dict)
    economics_params: Dict[str, Any] = Field(default_factory=dict)
    save_scenario: bool = False
