# GuardAI EPI — Copyright (C) 2026 Gabriel Telles e colaboradores
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pydantic response models for the GuardAI EPI API.

CHANGED — surveillance -> PPE compliance
    ``StatusResponse`` lost ``weapon_detected`` and ``weapon_confidence``.
    A missing-PPE alert is raised by the *absence* of a detection, and an
    absence carries no confidence score, so the fields that replaced them
    say how many people are out of compliance and which items they lack.
"""

from typing import List, Optional

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    camera_connected: bool
    detector_running: bool


class StatusResponse(BaseModel):
    timestamp: str
    camera_connected: bool
    person_count: int
    ppe_violation: bool
    violation_count: int
    missing_items: List[str] = []
    required_ppe: List[str] = []
    risk_level: str
    alert_message: Optional[str] = None
    fps: float


class Incident(BaseModel):
    id: int
    timestamp: str
    camera_name: str
    detection_type: str
    confidence: float
    risk_level: str
    status: str
    snapshot_path: Optional[str] = None
    # Which required items were missing. Null on rows written by the weapon
    # version, which had nothing equivalent to record.
    details: Optional[str] = None
