"""Independent SQLite storage layer for WELLOPTIMA AI."""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "welloptima.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class WellOptimaStore:
    """Thread-safe lightweight SQLite repository for wells and simulation runs."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path or DEFAULT_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS wells (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    code TEXT NOT NULL UNIQUE,
                    name TEXT NOT NULL,
                    field_name TEXT DEFAULT '',
                    location TEXT DEFAULT '',
                    formation TEXT DEFAULT '',
                    status TEXT DEFAULT 'Producing',
                    is_illustrative INTEGER DEFAULT 0,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS simulations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    well_id INTEGER NOT NULL,
                    operation_name TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (well_id) REFERENCES wells(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS scenarios (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    well_id INTEGER NOT NULL,
                    scenario_name TEXT NOT NULL,
                    scenario_type TEXT NOT NULL,
                    selected_operation TEXT DEFAULT '',
                    original_snapshot_json TEXT NOT NULL,
                    modified_snapshot_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    assumptions_json TEXT NOT NULL,
                    validation_status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (well_id) REFERENCES wells(id) ON DELETE CASCADE
                );
                """
            )

    @staticmethod
    def _row_to_well(row: sqlite3.Row) -> Dict[str, Any]:
        payload = json.loads(row["payload_json"])
        payload["id"] = row["id"]
        payload["code"] = row["code"]
        payload["name"] = row["name"]
        payload["field_name"] = row["field_name"]
        payload["location"] = row["location"]
        payload["formation"] = row["formation"]
        payload["status"] = row["status"]
        payload["is_illustrative"] = bool(row["is_illustrative"])
        payload["created_at"] = row["created_at"]
        payload["updated_at"] = row["updated_at"]
        return payload

    def list_wells(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM wells ORDER BY id ASC").fetchall()
            return [self._row_to_well(r) for r in rows]

    def get_well(self, well_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM wells WHERE id = ?", (well_id,)).fetchone()
            return self._row_to_well(row) if row else None

    def create_well(self, data: Dict[str, Any]) -> Dict[str, Any]:
        now = _utc_now()
        payload = {
            "notes": data.get("notes", ""),
            "reservoir": data.get("reservoir", {}),
            "pvt": data.get("pvt", {}),
            "production": data.get("production", {}),
            "completion": data.get("completion", {}),
            "lift": data.get("lift", {}),
            "quality_tags": data.get("quality_tags", {}),
        }
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO wells (code, name, field_name, location, formation, status, is_illustrative, payload_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data["code"],
                    data["name"],
                    data.get("field_name", ""),
                    data.get("location", ""),
                    data.get("formation", ""),
                    data.get("status", "Producing"),
                    1 if data.get("is_illustrative") else 0,
                    json.dumps(payload),
                    now,
                    now,
                ),
            )
            well_id = cur.lastrowid
        return self.get_well(int(well_id))  # type: ignore

    def update_well(self, well_id: int, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        existing = self.get_well(well_id)
        if not existing:
            return None
        for sec in ("reservoir", "pvt", "production", "completion", "lift", "quality_tags"):
            if patch.get(sec) is not None:
                merged = dict(existing.get(sec) or {})
                merged.update(patch[sec])
                existing[sec] = merged
        for scalar in ("code", "name", "field_name", "location", "formation", "status", "notes"):
            if patch.get(scalar) is not None:
                existing[scalar] = patch[scalar]
        payload = {
            "notes": existing.get("notes", ""),
            "reservoir": existing.get("reservoir", {}),
            "pvt": existing.get("pvt", {}),
            "production": existing.get("production", {}),
            "completion": existing.get("completion", {}),
            "lift": existing.get("lift", {}),
            "quality_tags": existing.get("quality_tags", {}),
        }
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE wells SET code=?, name=?, field_name=?, location=?, formation=?, status=?, payload_json=?, updated_at=?
                WHERE id=?
                """,
                (
                    existing["code"],
                    existing["name"],
                    existing.get("field_name", ""),
                    existing.get("location", ""),
                    existing.get("formation", ""),
                    existing.get("status", "Producing"),
                    json.dumps(payload),
                    now,
                    well_id,
                ),
            )
        return self.get_well(well_id)

    def delete_well(self, well_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM wells WHERE id = ?", (well_id,))
            return cur.rowcount > 0

    def save_simulation(self, well_id: int, operation_name: str, params: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO simulations (well_id, operation_name, params_json, result_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (well_id, operation_name, json.dumps(params), json.dumps(result), now),
            )
            sid = cur.lastrowid
        return {"id": sid, "well_id": well_id, "operation_name": operation_name, "created_at": now}

    def list_simulations(self, well_id: int) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM simulations WHERE well_id = ? ORDER BY id DESC LIMIT 20",
                (well_id,),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "well_id": r["well_id"],
                    "operation_name": r["operation_name"],
                    "params": json.loads(r["params_json"]),
                    "result": json.loads(r["result_json"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def save_scenario(
        self,
        well_id: int,
        scenario_name: str,
        scenario_type: str,
        selected_operation: str,
        original_snapshot: Dict[str, Any],
        modified_snapshot: Dict[str, Any],
        result: Dict[str, Any],
        assumptions: Dict[str, Any],
        validation_status: str,
    ) -> Dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO scenarios (
                    well_id, scenario_name, scenario_type, selected_operation,
                    original_snapshot_json, modified_snapshot_json, result_json,
                    assumptions_json, validation_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    well_id,
                    scenario_name,
                    scenario_type,
                    selected_operation,
                    json.dumps(original_snapshot),
                    json.dumps(modified_snapshot),
                    json.dumps(result),
                    json.dumps(assumptions),
                    validation_status,
                    now,
                ),
            )
            sid = cur.lastrowid
        return {
            "id": sid,
            "well_id": well_id,
            "scenario_name": scenario_name,
            "scenario_type": scenario_type,
            "selected_operation": selected_operation,
            "validation_status": validation_status,
            "created_at": now,
        }

    def list_scenarios(self, well_id: int, scenario_type: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if scenario_type:
                rows = conn.execute(
                    "SELECT * FROM scenarios WHERE well_id = ? AND scenario_type = ? ORDER BY id DESC LIMIT 50",
                    (well_id, scenario_type),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM scenarios WHERE well_id = ? ORDER BY id DESC LIMIT 50",
                    (well_id,),
                ).fetchall()
            return [
                {
                    "id": r["id"],
                    "well_id": r["well_id"],
                    "scenario_name": r["scenario_name"],
                    "scenario_type": r["scenario_type"],
                    "selected_operation": r["selected_operation"],
                    "original_snapshot": json.loads(r["original_snapshot_json"]),
                    "modified_snapshot": json.loads(r["modified_snapshot_json"]),
                    "result": json.loads(r["result_json"]),
                    "assumptions": json.loads(r["assumptions_json"]),
                    "validation_status": r["validation_status"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def delete_scenario(self, scenario_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM scenarios WHERE id = ?", (scenario_id,))
            return cur.rowcount > 0


def build_illustrative_well_payload() -> Dict[str, Any]:
    """Synthetic illustrative sample well clearly tagged as non-real demo data."""
    return {
        "code": "WO-SAMPLE-01",
        "name": "Illustrative Synthetic Well WO-01",
        "field_name": "Synthetic Benchmark Field",
        "location": "Onshore Sector A",
        "formation": "Bioclastic Limestone",
        "status": "Underperforming",
        "is_illustrative": True,
        "notes": "SYNTHETIC ILLUSTRATIVE RECORD ONLY — created automatically when user loads sample data.",
        "reservoir": {
            "initial_pressure_psi": 4100.0,
            "current_pressure_psi": 3150.0,
            "temperature_f": 188.0,
            "permeability_md": 28.0,
            "porosity_pct": 16.5,
            "net_pay_ft": 42.0,
            "drainage_radius_ft": 1000.0,
            "wellbore_radius_ft": 0.354,
            "bubble_point_psi": 1950.0,
            "tvd_ft": 8200.0,
            "lithology": "Carbonate",
            "mineralogy": "Calcite 84%, Dolomite 11%, Quartz 5%",
            "acid_compatibility": "Compatible",
            "min_horizontal_stress_psi": 4650.0,
            "youngs_modulus_psi": 3400000.0,
            "poissons_ratio": 0.25,
        },
        "pvt": {
            "oil_api": 33.5,
            "oil_viscosity_cp": 1.85,
            "oil_fvf_rb_stb": 1.26,
            "solution_gor_scf_stb": 490.0,
            "gas_sg": 0.71,
            "gas_viscosity_cp": 0.017,
            "water_sg": 1.04,
        },
        "production": {
            "oil_rate_stbd": 265.0,
            "water_rate_stbd": 55.0,
            "gas_rate_scfd": 135000.0,
            "flowing_bhp_psi": 2480.0,
            "tubing_head_pressure_psi": 310.0,
            "choke_64in": 26.0,
            "measured_skin": 11.5,
            "plt_water_entry_confirmed": False,
        },
        "completion": {
            "measured_depth_ft": 8350.0,
            "tvd_ft": 8200.0,
            "tubing_id_in": 2.441,
            "casing_id_in": 6.276,
            "roughness_in": 0.0006,
            "inclination_deg": 4.0,
            "completion_type": "Cased & Perforated",
            "tubing_condition": "Good",
            "zonal_isolation_feasible": False,
        },
        "lift": {
            "current_method": "Natural Flow",
            "esp_electrical_available": True,
            "esp_frequency_hz": 60.0,
            "esp_stages": 80,
            "esp_setting_depth_ft": 7600.0,
            "gl_available_gas_mscfd": 650.0,
            "gl_injection_pressure_psi": 1350.0,
            "gl_injection_depth_ft": 6000.0,
            "srp_plunger_diameter_in": 1.75,
            "srp_stroke_length_in": 120.0,
            "srp_spm": 8.5,
            "srp_efficiency_pct": 75.0,
        },
    }
