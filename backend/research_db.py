"""
SQLite Persistence Extensions for GPAR NET-AI Research Platform.
Safely migrates and stores Live Lab 4-way runs, ablation experiments,
Digital Twin forecasts/validations, AI decision logs, and queue telemetry
in the existing SQLite database without modifying legacy tables.
"""

import csv
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

from config import Config


class ResearchDatabase:
    """Extended SQLite storage sharing Config.DB_PATH."""

    def __init__(self, db_path: Path = Config.DB_PATH):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._migrate_schema()

    def _get_conn(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _migrate_schema(self):
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS live_lab_sessions (
                    session_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    topology TEXT NOT NULL,
                    scenario TEXT NOT NULL,
                    intensity TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    total_steps INTEGER NOT NULL,
                    best_algorithm TEXT,
                    rankings_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS ablation_runs (
                    run_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    topology TEXT NOT NULL,
                    scenario TEXT NOT NULL,
                    intensity TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    steps INTEGER NOT NULL,
                    best_configuration TEXT,
                    results_json TEXT NOT NULL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS digital_twin_forecasts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    base_tick INTEGER NOT NULL,
                    target_tick INTEGER NOT NULL,
                    horizon_ticks INTEGER NOT NULL,
                    is_hypothetical INTEGER NOT NULL,
                    mae_pct REAL,
                    rmse_pct REAL,
                    warning_accuracy_pct REAL,
                    payload_json TEXT NOT NULL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS ai_decision_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    tick INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    target TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS queue_telemetry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    tick INTEGER NOT NULL,
                    algorithm TEXT NOT NULL,
                    link_id TEXT NOT NULL,
                    incoming_mbps REAL NOT NULL,
                    outgoing_mbps REAL NOT NULL,
                    queue_occupancy_mbits REAL NOT NULL,
                    dropped_mbps REAL NOT NULL,
                    queueing_delay_ms REAL NOT NULL
                )
            """)
            conn.commit()

    def save_live_lab_run(self, session_id: str, lab_state: Dict[str, Any]):
        metadata = {
            "software_version": "GPAR-NET-AI-2.0",
            "topology": lab_state.get("topology"),
            "scenario": lab_state.get("scenario"),
            "intensity": lab_state.get("intensity"),
            "seed": lab_state.get("seed"),
            "duration_steps": lab_state.get("step"),
            "max_steps": lab_state.get("max_steps"),
            "reference_bottleneck_mbps": lab_state.get("reference_bottleneck_mbps"),
        }
        with self._get_conn() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO live_lab_sessions
                (session_id, timestamp, topology, scenario, intensity, seed, total_steps, best_algorithm, rankings_json, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                session_id,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                lab_state.get("topology", "gpar_demo"),
                lab_state.get("scenario", "bursty"),
                lab_state.get("intensity", "heavy"),
                int(lab_state.get("seed", 42)),
                int(lab_state.get("step", 0)),
                lab_state.get("best_performer"),
                json.dumps(lab_state.get("rankings", [])),
                json.dumps(metadata),
            ))
            # Save GPAR-Gradient decisions
            gpar_panel = lab_state.get("panels", {}).get("gpar_gradient", {})
            for dec in gpar_panel.get("decision_feed", [])[-10:]:
                conn.execute("""
                    INSERT INTO ai_decision_logs (session_id, tick, event_type, target, reason, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    session_id,
                    int(dec.get("tick", lab_state.get("step", 0))),
                    dec.get("event_type", "ROUTE"),
                    str(dec.get("target", "")),
                    str(dec.get("reason", "")),
                    json.dumps(dec),
                ))
            conn.commit()

    def save_ablation_run(self, run_id: str, ablation_result: Dict[str, Any]):
        with self._get_conn() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO ablation_runs
                (run_id, timestamp, topology, scenario, intensity, seed, steps, best_configuration, results_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                run_id,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                ablation_result.get("topology", "gpar_demo"),
                ablation_result.get("scenario", "bursty"),
                ablation_result.get("intensity", "heavy"),
                int(ablation_result.get("seed", 42)),
                int(ablation_result.get("steps", 40)),
                ablation_result.get("best_configuration"),
                json.dumps(ablation_result),
            ))
            conn.commit()

    def save_twin_forecast(self, bundle: Dict[str, Any], validations: Optional[List[Dict[str, Any]]] = None):
        last_val = validations[-1] if validations else {}
        with self._get_conn() as conn:
            conn.execute("""
                INSERT INTO digital_twin_forecasts
                (timestamp, base_tick, target_tick, horizon_ticks, is_hypothetical, mae_pct, rmse_pct, warning_accuracy_pct, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                int(bundle.get("base_tick", 0)),
                int(bundle.get("target_tick", 0)),
                int(bundle.get("horizon_ticks", 1)),
                1 if bundle.get("is_hypothetical") else 0,
                last_val.get("mae_pct"),
                last_val.get("rmse_pct"),
                last_val.get("warning_accuracy_pct"),
                json.dumps({
                    "horizon_ticks": bundle.get("horizon_ticks"),
                    "warning_count": len(bundle.get("warning_cards", [])),
                    "twin_metrics": bundle.get("twin", {}).get("metrics", {}),
                }),
            ))
            conn.commit()

    def get_recent_live_lab_sessions(self, limit: int = 15) -> List[Dict[str, Any]]:
        with self._get_conn() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM live_lab_sessions ORDER BY timestamp DESC LIMIT ?", (limit,)
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["rankings"] = json.loads(d.pop("rankings_json", "[]"))
                d["metadata"] = json.loads(d.pop("metadata_json", "{}"))
                out.append(d)
            return out

    def get_recent_ablation_runs(self, limit: int = 10) -> List[Dict[str, Any]]:
        with self._get_conn() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM ablation_runs ORDER BY timestamp DESC LIMIT ?", (limit,)
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["results"] = json.loads(d.pop("results_json", "{}"))
                out.append(d)
            return out

    def write_dict_rows_csv(self, rows: List[Dict[str, Any]], output_path: Path) -> bool:
        if not rows:
            return False
        keys = list(rows[0].keys())
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        return True
