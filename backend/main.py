# GuardAI EPI — Copyright (C) 2026 Gabriel Telles e colaboradores
# SPDX-License-Identifier: AGPL-3.0-or-later
"""GuardAI EPI — FastAPI application.

CHANGED (surveillance -> PPE compliance): the routes below are unchanged in
shape, but /api/status and /ws/detections now carry PPE compliance fields
instead of weapon fields — see backend/models.py.

Wires together the detector service (camera + YOLO, running in its own
background thread — see ``detector.py``), the incident database
(``database.py``), and the static dashboard (``frontend/``) behind a single
process/port, so the whole system is started with one command:

    uvicorn backend.main:app --reload
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import config, database
from .detector import DetectorService
from .models import HealthResponse, Incident, StatusResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("guardai.main")

detector = DetectorService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    database.init_db()
    detector.start()
    logger.info("Detector thread started")
    try:
        yield
    finally:
        detector.stop()
        logger.info("Detector thread stopped")


app = FastAPI(title="GuardAI EPI", lifespan=lifespan)

# CORS is only needed if the dashboard is ever served from a different
# origin than the API (e.g. a separate dev server on another port). In the
# default workflow FastAPI serves the dashboard itself (see the static
# mount below), so this is same-origin and CORS doesn't come into play —
# the allow-list below is kept intentionally narrow rather than "*".
_allowed_origins = [
    f"http://127.0.0.1:{config.PORT}",
    f"http://localhost:{config.PORT}",
    *config.EXTRA_CORS_ORIGINS,
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


# ---------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------


@app.get("/api/health", response_model=HealthResponse)
async def get_health() -> HealthResponse:
    return HealthResponse(
        status="online",
        camera_connected=detector.is_camera_connected(),
        detector_running=detector.is_running(),
    )


@app.get("/api/status", response_model=StatusResponse)
async def get_status() -> StatusResponse:
    return StatusResponse(**detector.get_status())


@app.get("/api/incidents", response_model=List[Incident])
async def get_incidents(limit: int = 50) -> List[Incident]:
    limit = max(1, min(limit, 200))
    return [Incident(**row) for row in database.get_recent_incidents(limit=limit)]


@app.get("/api/camera/stream")
async def camera_stream() -> StreamingResponse:
    return StreamingResponse(
        detector.mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/ws/detections")
async def ws_detections(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            await websocket.send_json(detector.get_status())
            await asyncio.sleep(config.WS_PUSH_INTERVAL)
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception:
        logger.exception("WebSocket connection error")


# ---------------------------------------------------------------------
# Dashboard (static frontend)
# ---------------------------------------------------------------------


@app.get("/")
async def dashboard_index() -> FileResponse:
    return FileResponse(config.FRONTEND_DIR / "dashboard.html")


app.mount("/static", StaticFiles(directory=str(config.FRONTEND_DIR)), name="static")
