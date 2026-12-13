# GuardAI EPI — Copyright (C) 2026 Gabriel Telles e colaboradores
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lightweight SQLite persistence for confirmed incidents.

One process, one SQLite file — no ORM needed. A single lock serializes
writes coming from the detector thread and reads coming from the API's
async request handlers running in FastAPI's thread pool.
"""

import sqlite3
import threading
from typing import List, Optional

from . import config

_lock = threading.Lock()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(config.DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _lock, _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS incidents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                camera_name TEXT NOT NULL,
                detection_type TEXT NOT NULL,
                confidence REAL NOT NULL,
                risk_level TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'new',
                snapshot_path TEXT
            )
            """
        )

        # CHANGED (surveillance -> PPE): a weapon incident was fully described
        # by its type and confidence. A PPE incident also needs *which* item
        # was missing, so a nullable column is added in place. Existing rows
        # (detection_type 'weapon_detected') keep working with details NULL,
        # which is why this is an ALTER and not a schema bump.
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(incidents)")}
        if "details" not in columns:
            conn.execute("ALTER TABLE incidents ADD COLUMN details TEXT")


def insert_incident(
    timestamp: str,
    camera_name: str,
    detection_type: str,
    confidence: float,
    risk_level: str,
    status: str = "new",
    snapshot_path: Optional[str] = None,
    details: Optional[str] = None,
) -> int:
    with _lock, _connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO incidents
                (timestamp, camera_name, detection_type, confidence, risk_level, status, snapshot_path, details)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (timestamp, camera_name, detection_type, confidence, risk_level, status, snapshot_path, details),
        )
        return cursor.lastrowid


def get_recent_incidents(limit: int = 50) -> List[dict]:
    with _lock, _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM incidents ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(row) for row in rows]
