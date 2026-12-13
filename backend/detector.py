# GuardAI EPI — Copyright (C) 2026 Gabriel Telles e colaboradores
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Camera capture + YOLO detection service.

CHANGED — surveillance -> PPE compliance
    This service used to look for weapons: it loaded ``best.pt`` alongside
    the COCO model, tracked people *and* cellphones, vetoed any "gun" box
    that coincided with a phone, and raised a critical alert when a weapon
    survived N consecutive frames.

    It now looks for missing PPE instead. The camera handling, the threading
    model, the reconnect behaviour and the MJPEG plumbing below are untouched;
    everything from ``_process_frame`` down was rewritten:

    - ``best.pt`` is not loaded any more. ``models/epi_v1.pt`` is.
    - The person model tracks people only; the cellphone class is gone with
      the veto it existed for.
    - Overlap between two boxes now *confirms* (this helmet is on that
      worker) instead of *vetoing* (that gun is really a phone).
    - Confirmation is per tracked person, not per frame, because the
      violation belongs to a worker and not to the scene.
    - The alert fires on the *absence* of a detection, so a model miss
      produces a false alarm instead of silence. That inversion is why the
      confidence threshold is loose — see ``config.EPI_CONF_THRESHOLD``.

Unchanged design points:

- Runs in its own background thread so it never blocks the FastAPI event
  loop or a request handler.
- Opens the camera and loads both YOLO models exactly once, no matter how
  many browser tabs/clients connect.
- Exposes the latest annotated JPEG frame and detection state through a
  small thread-safe interface (a single lock guards both).
- Never raises out of the loop if the camera is missing/unplugged — it
  reports ``camera_connected: False`` and keeps retrying instead of
  crashing the process.
"""

import asyncio
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional, Tuple

import cv2
import numpy as np

from . import config, database
from .tracker import (
    CLASS_PERSON,
    PersonTimeTracker,
    PpeConfirmationTracker,
    associate_ppe,
    compute_risk_level,
)

logger = logging.getLogger("guardai.detector")

BoundingBox = Tuple[int, int, int, int]
PpeBox = Tuple[BoundingBox, str, float]
# (box, person_id, dwell seconds, items missing, violation confirmed)
PersonRow = Tuple[BoundingBox, Optional[int], int, List[str], bool]

GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
RED = (0, 0, 255)
PPE_BLUE = (255, 180, 0)
WHITE = (255, 255, 255)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resize_for_inference(frame: np.ndarray, target_width: int) -> np.ndarray:
    height, width = frame.shape[:2]
    if width <= target_width:
        return frame
    scale = target_width / width
    return cv2.resize(frame, (target_width, int(height * scale)))


def _offline_placeholder_jpeg(text: str) -> bytes:
    """A small black frame with a status message, used by the MJPEG stream
    while no real camera frame is available yet (camera missing/starting)."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.putText(
        frame, text, (24, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (90, 90, 90), 2
    )
    ok, buffer = cv2.imencode(".jpg", frame)
    return buffer.tobytes() if ok else b""


@dataclass
class DetectionState:
    """CHANGED: ``weapon_detected``/``weapon_confidence`` were dropped.

    A PPE alert has no confidence of its own — it is raised by the absence
    of a detection, and an absence has no score. What the dashboard needs
    instead is how many people are out of compliance and which items they
    are missing, so those are the fields that replaced them.
    """

    timestamp: str = field(default_factory=_now_iso)
    camera_connected: bool = False
    person_count: int = 0
    ppe_violation: bool = False
    violation_count: int = 0
    missing_items: List[str] = field(default_factory=list)
    required_ppe: List[str] = field(default_factory=lambda: list(config.REQUIRED_PPE))
    risk_level: str = "low"
    alert_message: Optional[str] = None
    fps: float = 0.0

    def as_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "camera_connected": self.camera_connected,
            "person_count": self.person_count,
            "ppe_violation": self.ppe_violation,
            "violation_count": self.violation_count,
            "missing_items": self.missing_items,
            "required_ppe": self.required_ppe,
            "risk_level": self.risk_level,
            "alert_message": self.alert_message,
            "fps": self.fps,
        }


class DetectorService:
    """One instance, shared by the whole FastAPI app.

    The camera is opened once; every HTTP/WebSocket client reads the same
    in-memory latest frame/state instead of triggering its own capture or
    inference.
    """

    def __init__(self) -> None:
        self._person_model = None
        self._epi_model = None
        self._capture: Optional[cv2.VideoCapture] = None

        self._lock = threading.Lock()
        self._state = DetectionState()
        self._frame_jpeg: Optional[bytes] = None
        self._offline_frame = _offline_placeholder_jpeg("CAMERA OFFLINE")
        self._starting_frame = _offline_placeholder_jpeg("STARTING DETECTOR...")

        self._person_time_tracker = PersonTimeTracker()
        self._ppe_confirm = PpeConfirmationTracker(config.EPI_CONFIRM_FRAMES)
        # CHANGED: the weapon path kept one "was it confirmed last frame?"
        # flag for the whole scene. Violations are per person now, so the
        # set of already-logged ids takes its place — otherwise one worker
        # standing still would write a new incident row every frame.
        self._logged_person_ids: set = set()

        self._last_reconnect_attempt = 0.0
        self._frame_times: deque = deque(maxlen=30)

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="detector-loop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        self._release_camera()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def is_camera_connected(self) -> bool:
        with self._lock:
            return self._state.camera_connected

    # ------------------------------------------------------------------
    # Read access for the API layer (thread-safe)
    # ------------------------------------------------------------------

    def get_status(self) -> dict:
        with self._lock:
            return self._state.as_dict()

    def get_frame_jpeg(self) -> bytes:
        with self._lock:
            if self._frame_jpeg is not None:
                return self._frame_jpeg
            connected = self._state.camera_connected
        return self._offline_frame if not connected else self._starting_frame

    async def mjpeg_generator(self):
        """Async generator for the MJPEG multipart stream.

        Reads whatever frame is currently in memory — the background
        thread produces it, this generator just serves it to as many
        browser clients as connect, at a capped, client-facing rate.
        """
        interval = 1.0 / max(config.STREAM_FPS, 1.0)
        try:
            while True:
                frame = self.get_frame_jpeg()
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                )
                await asyncio.sleep(interval)
        except asyncio.CancelledError:
            pass

    # ------------------------------------------------------------------
    # Background thread
    # ------------------------------------------------------------------

    def _run(self) -> None:
        try:
            logger.info("Loading YOLO models...")
            from ultralytics import YOLO

            self._person_model = YOLO(config.PERSON_MODEL)
            self._epi_model = YOLO(config.EPI_MODEL)
            logger.info("Models loaded. PPE classes: %s", self._epi_model.names)

            # A required item that the model cannot name would be missing on
            # every person, forever — a permanent critical alert. Fail loudly
            # at load time instead.
            known = set(self._epi_model.names.values())
            unknown = [item for item in config.REQUIRED_PPE if item not in known]
            if unknown:
                logger.error(
                    "REQUIRED_PPE has classes the model does not know: %s. Available: %s",
                    ", ".join(unknown),
                    ", ".join(sorted(known)),
                )
                return
            if not config.REQUIRED_PPE:
                logger.error("REQUIRED_PPE is empty — nothing to enforce")
                return
        except Exception:
            logger.exception("Failed to load YOLO models — detector loop will not start")
            return

        self._open_camera()

        while not self._stop_event.is_set():
            if self._capture is None or not self._capture.isOpened():
                self._mark_camera_disconnected()
                if time.time() - self._last_reconnect_attempt >= config.CAMERA_RECONNECT_SECONDS:
                    self._open_camera()
                time.sleep(0.5)
                continue

            ok, frame = self._capture.read()
            if not ok or frame is None:
                logger.warning("Camera read failed — releasing and will retry")
                self._release_camera()
                self._mark_camera_disconnected()
                time.sleep(0.5)
                continue

            try:
                self._process_frame(frame)
            except Exception:
                logger.exception("Error while processing a frame")
                time.sleep(0.1)

        self._release_camera()

    def _open_camera(self) -> None:
        self._last_reconnect_attempt = time.time()
        try:
            # No OS-specific backend flag (e.g. CAP_DSHOW is Windows-only) —
            # letting OpenCV pick the platform backend works on macOS
            # (AVFoundation), Linux (V4L2) and Windows alike.
            capture = cv2.VideoCapture(config.CAMERA_INDEX)
            if capture.isOpened():
                self._capture = capture
                logger.info("Camera %s opened", config.CAMERA_INDEX)
            else:
                capture.release()
                self._capture = None
                logger.warning("Camera %s could not be opened", config.CAMERA_INDEX)
        except Exception:
            logger.exception("Unexpected error opening camera %s", config.CAMERA_INDEX)
            self._capture = None

    def _release_camera(self) -> None:
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:
                logger.exception("Error releasing camera")
        self._capture = None

    def _mark_camera_disconnected(self) -> None:
        with self._lock:
            self._state = DetectionState(
                timestamp=_now_iso(),
                camera_connected=False,
                risk_level=self._state.risk_level,
            )
            self._frame_jpeg = None

    # ------------------------------------------------------------------
    # Per-frame pipeline (mirrors tools/epi_compliance.py)
    # ------------------------------------------------------------------

    def _process_frame(self, frame: np.ndarray) -> None:
        frame_start = time.time()
        working = _resize_for_inference(frame, config.INFERENCE_WIDTH)
        annotated = working.copy()

        people = self._detect_people(working)
        ppe = self._detect_ppe(working)
        present = associate_ppe(
            [box for box, _pid, _dwell in people],
            ppe,
            config.PERSON_OVERLAP_THRESHOLD,
        )

        rows, missing_items, seen_ids = self._confirm_violations(people, present)
        violation_count = sum(1 for row in rows if row[4])
        max_dwell = max((dwell for _box, _pid, dwell in people), default=0)

        self._ppe_confirm.prune(seen_ids)
        # Someone who left the scene should be logged again if they come back.
        self._logged_person_ids &= seen_ids

        risk_level = compute_risk_level(
            len(people),
            max_dwell,
            violation_count > 0,
            config.MEDIUM_RISK_DWELL_SECONDS,
            config.MEDIUM_RISK_PERSON_COUNT,
        )

        # O painel vai PRIMEIRO, e não por último como na versão de arma.
        # Ele tem fundo preto sólido: desenhado depois, apagava o rótulo
        # "SEM CAPACETE" de qualquer pessoa que estivesse no canto superior
        # esquerdo — justamente a informação que o alerta existe para dar.
        self._draw_panel(annotated, len(people), violation_count, risk_level)
        self._draw_ppe(annotated, ppe)
        for box, person_id, dwell, missing, confirmed in rows:
            self._draw_person(annotated, box, person_id, dwell, missing, confirmed)

        ok, buffer = cv2.imencode(".jpg", annotated)

        self._frame_times.append(frame_start)
        fps = self._compute_fps()

        alert_message = None
        if violation_count:
            alert_message = f"EPI obrigatório ausente — {', '.join(missing_items)}"
        elif risk_level == "medium":
            alert_message = "Risco médio — aglomeração ou permanência prolongada"

        new_state = DetectionState(
            timestamp=_now_iso(),
            camera_connected=True,
            person_count=len(people),
            ppe_violation=violation_count > 0,
            violation_count=violation_count,
            missing_items=missing_items,
            required_ppe=list(config.REQUIRED_PPE),
            risk_level=risk_level,
            alert_message=alert_message,
            fps=round(fps, 1),
        )

        with self._lock:
            if ok:
                self._frame_jpeg = buffer.tobytes()
            self._state = new_state

        self._log_new_violations(rows, new_state.timestamp)

    def _detect_people(self, frame: np.ndarray):
        """Track people only.

        CHANGED: this used to request ``classes=[CLASS_PERSON, CLASS_CELLPHONE]``
        and return the phone boxes so weapons overlapping them could be
        vetoed. There is no weapon model left to veto, so the phone class is
        gone and the drawing moved to ``_draw_person``, which needs to know
        the compliance state before it can pick a colour.

        Returns a list of (box, person_id, dwell seconds). ``person_id`` is
        None while the tracker has not assigned one yet.
        """
        people = []
        now = time.time()

        results = self._person_model.track(
            frame,
            persist=True,
            classes=[CLASS_PERSON],
            verbose=False,
        )

        boxes = results[0].boxes
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                person_id = int(box.id[0]) if box.id is not None else None
                dwell = (
                    self._person_time_tracker.update(person_id, now)
                    if person_id is not None
                    else 0
                )
                people.append(((x1, y1, x2, y2), person_id, dwell))

        self._person_time_tracker.prune(now)
        return people

    def _detect_ppe(self, frame: np.ndarray) -> List[PpeBox]:
        """Run the PPE model and keep boxes above the confidence threshold.

        CHANGED: replaces ``_detect_weapons``. The phone veto is gone, and
        the threshold is applied by ``predict(conf=...)`` so the model skips
        the low-scoring boxes itself instead of us filtering afterwards.
        """
        small = _resize_for_inference(frame, config.EPI_INFERENCE_WIDTH)
        scale_x = frame.shape[1] / small.shape[1]
        scale_y = frame.shape[0] / small.shape[0]

        results = self._epi_model.predict(
            small, conf=config.EPI_CONF_THRESHOLD, verbose=False
        )
        boxes = results[0].boxes
        if boxes is None:
            return []

        detections: List[PpeBox] = []
        for box in boxes:
            sx1, sy1, sx2, sy2 = map(float, box.xyxy[0])
            detections.append(
                (
                    (
                        int(sx1 * scale_x),
                        int(sy1 * scale_y),
                        int(sx2 * scale_x),
                        int(sy2 * scale_y),
                    ),
                    self._epi_model.names[int(box.cls[0])],
                    float(box.conf[0]),
                )
            )

        return detections

    def _confirm_violations(self, people, present) -> Tuple[List[PersonRow], List[str], set]:
        """Apply per-person temporal confirmation.

        Returns the per-person rows, the sorted set of item names missing
        from anyone right now, and the ids seen this frame (for pruning).
        """
        rows: List[PersonRow] = []
        missing_items: set = set()
        seen_ids: set = set()

        for index, (box, person_id, dwell) in enumerate(people):
            missing = [item for item in config.REQUIRED_PPE if item not in present[index]]

            if person_id is None:
                # No track id yet: show the person, but do not start a
                # confirmation series that cannot be continued next frame.
                confirmed = False
            else:
                seen_ids.add(person_id)
                confirmed = self._ppe_confirm.update(person_id, bool(missing))

            if confirmed:
                missing_items.update(missing)

            rows.append((box, person_id, dwell, missing, confirmed))

        return rows, sorted(missing_items), seen_ids

    @staticmethod
    def _draw_ppe(annotated: np.ndarray, ppe: List[PpeBox]) -> None:
        for (x1, y1, x2, y2), name, conf in ppe:
            cv2.rectangle(annotated, (x1, y1), (x2, y2), PPE_BLUE, 2)
            cv2.putText(
                annotated,
                f"{name} {conf:.2f}",
                (x1, y2 + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                PPE_BLUE,
                1,
            )

    @staticmethod
    def _draw_person(
        annotated: np.ndarray,
        box: BoundingBox,
        person_id: Optional[int],
        dwell: int,
        missing: List[str],
        confirmed: bool,
    ) -> None:
        """Green compliant, yellow verifying, red confirmed violation.

        CHANGED: replaces ``_draw_weapons``. The three colours are the same
        three the weapon path used, but they now describe a person's
        compliance state rather than a weapon box, so the person rectangle
        carries the colour and there is no separate object to outline.
        """
        if not missing:
            color, label = GREEN, "EPI OK"
        elif confirmed:
            color, label = RED, "SEM " + ", ".join(i.upper() for i in missing)
        else:
            color = YELLOW
            label = "SEM " + ", ".join(i.upper() for i in missing) + " (verificando)"

        x1, y1, x2, y2 = box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3 if confirmed else 2)

        minutes, seconds = divmod(dwell, 60)
        ident = f"ID {person_id} {minutes:02}:{seconds:02}" if person_id is not None else "ID -"

        # Person against the top edge: draw the labels inside the box,
        # otherwise they fall outside the frame and disappear.
        base = y1 - 8 if y1 >= 36 else y1 + 40
        cv2.putText(annotated, ident, (x1, base - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        cv2.putText(annotated, label, (x1, base),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    @staticmethod
    def _draw_panel(annotated: np.ndarray, person_count: int, violations: int, risk_level: str) -> None:
        """CHANGED: the "Weapons" counter became "No PPE", and the alert band
        is drawn *before* the panel instead of over it. The old order hid the
        people/weapon numbers behind the red band in exactly the frame the
        alert fired, which is the frame where those numbers matter."""
        risk_colors = {"low": GREEN, "medium": YELLOW, "critical": RED}
        color = risk_colors.get(risk_level, GREEN)
        critical = risk_level == "critical"

        if critical:
            cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 70), RED, -1)
            cv2.putText(annotated, "ALERTA - EPI OBRIGATORIO AUSENTE", (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 3)

        top = 80 if critical else 10
        cv2.rectangle(annotated, (10, top), (360, top + 140), (0, 0, 0), -1)

        cv2.putText(annotated, f"Pessoas: {person_count}", (20, top + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
        cv2.putText(annotated, f"Sem EPI: {violations}", (20, top + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
        cv2.putText(annotated, f"Risco: {risk_level.upper()}", (20, top + 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(annotated, "Exige: " + ", ".join(config.REQUIRED_PPE), (20, top + 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    def _compute_fps(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        span = self._frame_times[-1] - self._frame_times[0]
        if span <= 0:
            return 0.0
        return (len(self._frame_times) - 1) / span

    def _log_new_violations(self, rows: List[PersonRow], timestamp: str) -> None:
        """One incident row per worker, on the frame their violation confirms.

        CHANGED: the weapon path logged one row per scene-level alert. Here
        two people missing different items are two separate incidents, and
        the person id is what stops a standing worker from writing a row on
        every frame.
        """
        for _box, person_id, _dwell, missing, confirmed in rows:
            if not confirmed or person_id is None or person_id in self._logged_person_ids:
                continue
            self._logged_person_ids.add(person_id)
            try:
                database.insert_incident(
                    timestamp=timestamp,
                    camera_name=config.CAMERA_NAME,
                    detection_type="ppe_violation",
                    # No confidence: the alert is raised by an absence, and
                    # an absence has no score. The column stays for the rows
                    # the weapon version already wrote.
                    confidence=0.0,
                    risk_level="critical",
                    status="new",
                    details=", ".join(missing),
                )
            except Exception:
                logger.exception("Failed to persist incident")
