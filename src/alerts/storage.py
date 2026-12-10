"""SQLite storage layer for anomaly alerts and frame-level telemetry."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


@dataclass
class AlertRecord:
    """Persisted anomaly alert row."""

    id: int
    event_id: str
    camera_id: str
    score: float
    threshold: float
    patch_y: int
    patch_x: int
    patch_h: int
    patch_w: int
    frame_index: int
    created_at_utc: str
    created_ts: float
    ingested_ts: float
    latency_ms: float
    status: str
    metadata: dict[str, Any]


class AlertStore:
    """Thread-safe SQLite store with WAL mode for Baron alerts & score history."""

    def __init__(self, db_path: str | Path = "artifacts/alerts.db", wal_mode: bool = True) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.wal_mode = wal_mode
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            if self.wal_mode:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT UNIQUE NOT NULL,
                    camera_id TEXT NOT NULL,
                    score REAL NOT NULL,
                    threshold REAL NOT NULL,
                    patch_y INTEGER NOT NULL,
                    patch_x INTEGER NOT NULL,
                    patch_h INTEGER NOT NULL,
                    patch_w INTEGER NOT NULL,
                    frame_index INTEGER NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    created_ts REAL NOT NULL,
                    ingested_ts REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS frame_scores (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id TEXT NOT NULL,
                    frame_index INTEGER NOT NULL,
                    raw_score REAL NOT NULL,
                    smoothed_score REAL NOT NULL,
                    is_anomaly INTEGER NOT NULL,
                    recorded_ts REAL NOT NULL
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_cam_ts ON alerts(camera_id, created_ts DESC);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_scores_cam_ts ON frame_scores(camera_id, recorded_ts DESC);"
            )
            conn.commit()

    def insert_alert(
        self,
        event_id: str,
        camera_id: str,
        score: float,
        threshold: float,
        patch_box: tuple[int, int, int, int],
        frame_index: int,
        created_ts: float,
        ingested_ts: float | None = None,
        status: str = "active",
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Insert an alert record idempotently (ignoring duplicate event_id)."""
        ing_ts = float(ingested_ts if ingested_ts is not None else time.time())
        latency_ms = max(0.0, (ing_ts - float(created_ts)) * 1000.0)
        created_utc = datetime.fromtimestamp(created_ts, tz=timezone.utc).isoformat()
        py, px, ph, pw = (int(v) for v in patch_box)
        meta_str = json.dumps(metadata or {})

        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO alerts (
                    event_id, camera_id, score, threshold,
                    patch_y, patch_x, patch_h, patch_w,
                    frame_index, created_at_utc, created_ts,
                    ingested_ts, latency_ms, status, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    event_id,
                    camera_id,
                    float(score),
                    float(threshold),
                    py,
                    px,
                    ph,
                    pw,
                    int(frame_index),
                    created_utc,
                    float(created_ts),
                    ing_ts,
                    latency_ms,
                    status,
                    meta_str,
                ),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    def insert_score(
        self,
        camera_id: str,
        frame_index: int,
        raw_score: float,
        smoothed_score: float,
        is_anomaly: bool,
        recorded_ts: float | None = None,
    ) -> None:
        ts = float(recorded_ts if recorded_ts is not None else time.time())
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO frame_scores (
                    camera_id, frame_index, raw_score, smoothed_score, is_anomaly, recorded_ts
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                (camera_id, int(frame_index), float(raw_score), float(smoothed_score), int(is_anomaly), ts),
            )
            conn.commit()

    def get_recent_alerts(
        self, limit: int = 100, camera_id: str | None = None
    ) -> list[AlertRecord]:
        query = "SELECT * FROM alerts"
        params: list[Any] = []
        if camera_id:
            query += " WHERE camera_id = ?"
            params.append(camera_id)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))

        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            AlertRecord(
                id=int(r["id"]),
                event_id=str(r["event_id"]),
                camera_id=str(r["camera_id"]),
                score=float(r["score"]),
                threshold=float(r["threshold"]),
                patch_y=int(r["patch_y"]),
                patch_x=int(r["patch_x"]),
                patch_h=int(r["patch_h"]),
                patch_w=int(r["patch_w"]),
                frame_index=int(r["frame_index"]),
                created_at_utc=str(r["created_at_utc"]),
                created_ts=float(r["created_ts"]),
                ingested_ts=float(r["ingested_ts"]),
                latency_ms=float(r["latency_ms"]),
                status=str(r["status"]),
                metadata=json.loads(r["metadata_json"] or "{}"),
            )
            for r in rows
        ]

    def get_recent_scores(
        self, limit: int = 300, camera_id: str | None = None
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM frame_scores"
        params: list[Any] = []
        if camera_id:
            query += " WHERE camera_id = ?"
            params.append(camera_id)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))

        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in reversed(rows)]

    def acknowledge_alert(self, alert_id: int) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE alerts SET status = 'acknowledged' WHERE id = ?", (int(alert_id),)
            )
            conn.commit()

    def get_summary_stats(self, camera_id: str | None = None) -> dict[str, Any]:
        where = "WHERE camera_id = ?" if camera_id else ""
        params = [camera_id] if camera_id else []
        with self._lock, self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_alerts,
                    SUM(CASE WHEN status = 'active' THEN 1 ELSE 0 END) AS active_alerts,
                    AVG(latency_ms) AS avg_latency_ms,
                    MAX(score) AS max_score
                FROM alerts {where};
                """,
                params,
            ).fetchone()
            cams = conn.execute("SELECT DISTINCT camera_id FROM alerts ORDER BY camera_id").fetchall()
        return {
            "total_alerts": int(row["total_alerts"] or 0),
            "active_alerts": int(row["active_alerts"] or 0),
            "avg_latency_ms": float(row["avg_latency_ms"] or 0.0),
            "max_score": float(row["max_score"] or 0.0),
            "cameras": [str(c["camera_id"]) for c in cams],
        }
