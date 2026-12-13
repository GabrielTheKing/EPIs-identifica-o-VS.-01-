# GuardAI EPI — Copyright (C) 2026 Gabriel Telles e colaboradores
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Environment-based configuration for the GuardAI EPI backend.

Values are read once at import time from the process environment / a local
``.env`` file (see ``.env.example`` at the project root). Nothing here talks
to the camera or loads a model — this module only resolves settings.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

load_dotenv(BASE_DIR / ".env")


def _bool(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


def _resolve_path(value: str) -> str:
    """Resolve model/db paths relative to the project root, not the cwd."""
    path = Path(value)
    return str(path if path.is_absolute() else (BASE_DIR / path))


# --- Server ---
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))

# --- Camera ---
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
CAMERA_NAME = os.getenv("CAMERA_NAME", "Câmera Principal")
CAMERA_RECONNECT_SECONDS = float(os.getenv("CAMERA_RECONNECT_SECONDS", "5"))

# --- Models ---
# CHANGED: WEAPON_MODEL (best.pt, single class "gun") was replaced by
# EPI_MODEL. best.pt is no longer loaded by the backend at all.
PERSON_MODEL = _resolve_path(os.getenv("PERSON_MODEL", "yolov8n.pt"))
EPI_MODEL = _resolve_path(os.getenv("EPI_MODEL", "models/epi_v1.pt"))

# --- Detection rules ---
# CHANGED: the weapon rules became PPE rules. PHONE_OVERLAP_THRESHOLD is
# gone with the phone veto; PERSON_OVERLAP_THRESHOLD replaces it and does
# the opposite job — how much of a PPE box must fall inside a person box
# for the item to count as worn by them.
#
# EPI_CONF_THRESHOLD defaults to 0.40 and not to the weapon path's 0.80 on
# purpose. A missing-PPE alert fires on the *absence* of a detection, so
# recall is what matters: measured on datasets/epi/valid, helmet recall is
# 0.178 at 0.80 against 0.760 at 0.40, while precision barely moves
# (0.920 -> 0.860). At 0.80 roughly four of every five alerts would be wrong.
EPI_CONF_THRESHOLD = float(os.getenv("EPI_CONF_THRESHOLD", "0.40"))
EPI_CONFIRM_FRAMES = int(os.getenv("EPI_CONFIRM_FRAMES", "5"))
PERSON_OVERLAP_THRESHOLD = float(os.getenv("PERSON_OVERLAP_THRESHOLD", "0.50"))

# Items required of every person in frame. Each item added here multiplies
# the false-alert rate by its own miss rate, so the default is the single
# class with usable recall — see section 7 of the README before adding more.
REQUIRED_PPE = [
    item.strip()
    for item in os.getenv("REQUIRED_PPE", "Capacete").split(",")
    if item.strip()
]

# Kept from the surveillance version: on a work site these read as crowding
# and time-on-site rather than loitering.
MEDIUM_RISK_DWELL_SECONDS = int(os.getenv("MEDIUM_RISK_DWELL_SECONDS", "600"))
MEDIUM_RISK_PERSON_COUNT = int(os.getenv("MEDIUM_RISK_PERSON_COUNT", "10"))

# --- Performance ---
INFERENCE_WIDTH = int(os.getenv("INFERENCE_WIDTH", "640"))
# CHANGED: WEAPON_INFERENCE_WIDTH (416) became EPI_INFERENCE_WIDTH and went
# up rather than down. The weapon model could be fed a smaller frame because
# a gun occupies a large part of it; PPE items are small — gloves, glasses,
# a helmet seen from behind — and shrinking the frame costs recall, which is
# the metric a missing-PPE rule depends on.
EPI_INFERENCE_WIDTH = int(os.getenv("EPI_INFERENCE_WIDTH", "640"))
STREAM_FPS = float(os.getenv("STREAM_FPS", "12"))
WS_PUSH_INTERVAL = float(os.getenv("WS_PUSH_INTERVAL", "0.5"))

# --- Persistence ---
DB_PATH = _resolve_path(os.getenv("DB_PATH", "guardai.db"))

# --- CORS (only relevant if the dashboard is served from a different origin) ---
EXTRA_CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("EXTRA_CORS_ORIGINS", "").split(",")
    if origin.strip()
]
