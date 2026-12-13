from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from routewise.schemas import TelemetryEvent


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS telemetry_events (
    event_id TEXT PRIMARY KEY,
    timestamp_utc TEXT NOT NULL,
    run_id TEXT,
    request_id TEXT NOT NULL,
    attempt_number INTEGER NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    route_type TEXT NOT NULL,
    route_reason TEXT NOT NULL,
    is_fallback INTEGER NOT NULL,
    stage1_confidence REAL,
    stage2_confidence REAL,
    latency_ms REAL NOT NULL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    tokens_estimated INTEGER NOT NULL,
    status_code INTEGER,
    error_type TEXT NOT NULL,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS benchmark_grades (
    grade_id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    run_id TEXT,
    dataset_name TEXT NOT NULL,
    is_correct INTEGER NOT NULL,
    score REAL,
    grader_type TEXT NOT NULL,
    notes TEXT,
    graded_at_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_telemetry_run_id ON telemetry_events(run_id);
CREATE INDEX IF NOT EXISTS idx_telemetry_request_id ON telemetry_events(request_id);
CREATE INDEX IF NOT EXISTS idx_telemetry_provider ON telemetry_events(provider);
CREATE INDEX IF NOT EXISTS idx_grades_request_id ON benchmark_grades(request_id);
CREATE INDEX IF NOT EXISTS idx_grades_run_id ON benchmark_grades(run_id);
"""


class TelemetryStore:
    """Lightweight SQLite persistence layer for RouteWise telemetry and grades."""

    def __init__(self, db_path: str = "artifacts/routewise.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def log_event(self, event: TelemetryEvent) -> None:
        sql = """
        INSERT INTO telemetry_events (
            event_id, timestamp_utc, run_id, request_id, attempt_number,
            provider, model, route_type, route_reason, is_fallback,
            stage1_confidence, stage2_confidence, latency_ms,
            prompt_tokens, completion_tokens, tokens_estimated,
            status_code, error_type, error_message
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        params = (
            event.event_id,
            event.timestamp_utc,
            event.run_id,
            event.request_id,
            event.attempt_number,
            event.provider.value,
            event.model,
            event.route_type.value,
            event.route_reason,
            int(event.is_fallback),
            event.stage1_confidence,
            event.stage2_confidence,
            event.latency_ms,
            event.prompt_tokens,
            event.completion_tokens,
            int(event.tokens_estimated),
            event.status_code,
            event.error_type.value,
            event.error_message,
        )
        with self._connect() as conn:
            conn.execute(sql, params)

    def log_grade(
        self,
        request_id: str,
        dataset_name: str,
        is_correct: bool,
        grader_type: str = "exact_match",
        score: Optional[float] = None,
        run_id: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> None:
        sql = """
        INSERT INTO benchmark_grades (
            request_id, run_id, dataset_name, is_correct,
            score, grader_type, notes, graded_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """
        params = (
            request_id,
            run_id,
            dataset_name,
            int(is_correct),
            score if score is not None else float(is_correct),
            grader_type,
            notes,
            datetime.now(timezone.utc).isoformat(),
        )
        with self._connect() as conn:
            conn.execute(sql, params)

    def get_run_summary(self, run_id: str) -> List[Dict[str, Any]]:
        """Aggregate count, error count, and average latency per provider for a run."""
        sql = """
        SELECT
            provider,
            model,
            COUNT(*) AS total_calls,
            SUM(CASE WHEN error_type != 'none' THEN 1 ELSE 0 END) AS error_calls,
            ROUND(AVG(latency_ms), 2) AS avg_latency_ms,
            SUM(COALESCE(prompt_tokens, 0)) AS total_prompt_tokens,
            SUM(COALESCE(completion_tokens, 0)) AS total_completion_tokens
        FROM telemetry_events
        WHERE run_id = ?
        GROUP BY provider, model
        ORDER BY provider
        """
        with self._connect() as conn:
            rows = conn.execute(sql, (run_id,)).fetchall()
        return [dict(row) for row in rows]