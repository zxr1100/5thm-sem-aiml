"""
SQLite Database Layer for Simulation Records, Historical Metrics,
Failure Events, and CSV Export.
"""

import sqlite3
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional
from config import Config


class Database:
    """Manages SQLite persistent storage for simulations and metrics."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or Config.DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        """Create tables if they do not exist."""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Sessions table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS simulation_sessions (
                    session_id TEXT PRIMARY KEY,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    topology TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    total_steps INTEGER NOT NULL,
                    avg_latency REAL,
                    p95_latency REAL,
                    packet_loss_pct REAL,
                    throughput_mbps REAL,
                    congestion_pct REAL,
                    jains_fairness REAL
                )
            """)

            # Step Metrics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS step_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    algorithm TEXT NOT NULL,
                    avg_latency_ms REAL,
                    p95_latency_ms REAL,
                    packet_loss_ratio REAL,
                    throughput_mbps REAL,
                    congestion_ratio REAL,
                    jains_fairness REAL,
                    alpha REAL,
                    beta REAL,
                    gamma REAL,
                    delta REAL,
                    loss REAL,
                    FOREIGN KEY(session_id) REFERENCES simulation_sessions(session_id)
                )
            """)

            # Failure Events table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS failure_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    link_id TEXT NOT NULL,
                    recovery_time_steps INTEGER,
                    FOREIGN KEY(session_id) REFERENCES simulation_sessions(session_id)
                )
            """)

            conn.commit()

    def save_session(self, session_data: Dict[str, Any], steps_data: List[Dict[str, Any]]):
        """Save a completed simulation session with all step metrics."""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute("""
                INSERT OR REPLACE INTO simulation_sessions (
                    session_id, topology, algorithm, total_steps,
                    avg_latency, p95_latency, packet_loss_pct,
                    throughput_mbps, congestion_pct, jains_fairness
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                session_data.get("session_id"),
                session_data.get("topology"),
                session_data.get("algorithm"),
                session_data.get("total_steps", 0),
                session_data.get("avg_latency"),
                session_data.get("p95_latency"),
                session_data.get("packet_loss_pct"),
                session_data.get("throughput_mbps"),
                session_data.get("congestion_pct"),
                session_data.get("jains_fairness"),
            ))

            for m in steps_data:
                metrics = m.get("metrics", {})
                weights = m.get("weights", {})
                grad_rec = m.get("gradient_record", {}) or {}

                cursor.execute("""
                    INSERT INTO step_metrics (
                        session_id, step, algorithm, avg_latency_ms, p95_latency_ms,
                        packet_loss_ratio, throughput_mbps, congestion_ratio,
                        jains_fairness, alpha, beta, gamma, delta, loss
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    session_data.get("session_id"),
                    m.get("step"),
                    m.get("algorithm"),
                    metrics.get("avg_latency_ms"),
                    metrics.get("p95_latency_ms"),
                    metrics.get("packet_loss_ratio"),
                    metrics.get("total_throughput_mbps"),
                    metrics.get("congestion_ratio"),
                    metrics.get("jains_fairness"),
                    weights.get("alpha"),
                    weights.get("beta"),
                    weights.get("gamma"),
                    weights.get("delta"),
                    grad_rec.get("loss"),
                ))

            conn.commit()

    def get_recent_sessions(self, limit: int = 15) -> List[Dict[str, Any]]:
        """Retrieve recent simulation runs."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM simulation_sessions
                ORDER BY timestamp DESC
                LIMIT ?
            """, (limit,))
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

    def export_session_to_csv(self, session_id: str, output_path: Path) -> bool:
        """Export session step metrics to CSV file."""
        with self._get_connection() as conn:
            df = pd.read_sql_query(
                "SELECT * FROM step_metrics WHERE session_id = ? ORDER BY step ASC",
                conn,
                params=(session_id,)
            )
            if df.empty:
                return False
            output_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(str(output_path), index=False)
            return True

