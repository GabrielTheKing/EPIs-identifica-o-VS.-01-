# GuardAI EPI — Copyright (C) 2026 Gabriel Telles e colaboradores
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Detection-rule utilities shared by the backend and the command-line tools.

This module has no dependency on OpenCV, YOLO, or FastAPI — it is pure,
framework-agnostic logic so the PPE rules (person/PPE association, per-person
temporal confirmation, dwell-time / crowd risk) can be reused and tested
without a camera or a running web server.

CHANGED — surveillance -> PPE compliance
    The original version of this file served the weapon detector: it exported
    ``CLASS_CELLPHONE`` and ``WeaponConfirmationTracker`` so a "gun" box that
    coincided with a phone could be vetoed, and so a weapon had to survive N
    consecutive frames before alerting. Neither exists any more.

    ``box_overlap_ratio`` survives unchanged, but its role is inverted: it
    used to *veto* a detection (this gun is really a phone), and now it
    *confirms* one (this helmet belongs to that person).

    Confirmation moved from one global counter to one counter per tracked
    person, because a PPE violation belongs to a worker and not to the scene.
"""

import time
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

# COCO class id used by the person model (yolov8n.pt). CLASS_CELLPHONE is
# gone with the weapon path — the phone was only ever there to veto a gun.
CLASS_PERSON = 0

BoundingBox = Tuple[int, int, int, int]


def box_overlap_ratio(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """How much of the *smaller* box sits inside the intersection (0..1).

    Preserved from the original ``sobreposicao()``: better than plain IoU
    here because a small PPE box fully inside a large person box still
    yields a high value, which is exactly the signal we want.
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / min(area_a, area_b)


class PersonTimeTracker:
    """Tracks how long each tracked person ID has been continuously present."""

    def __init__(self, forget_after_seconds: float = 5.0):
        self.forget_after_seconds = forget_after_seconds
        self._first_seen: Dict[int, float] = {}
        self._last_seen: Dict[int, float] = {}

    def update(self, person_id: int, now: Optional[float] = None) -> int:
        """Record a sighting and return elapsed seconds for that person."""
        now = now if now is not None else time.time()
        if person_id not in self._first_seen:
            self._first_seen[person_id] = now
        self._last_seen[person_id] = now
        return int(now - self._first_seen[person_id])

    def prune(self, now: Optional[float] = None) -> None:
        """Drop IDs not seen recently, otherwise the dicts grow forever."""
        now = now if now is not None else time.time()
        stale = [
            pid
            for pid, last in self._last_seen.items()
            if now - last > self.forget_after_seconds
        ]
        for pid in stale:
            self._first_seen.pop(pid, None)
            self._last_seen.pop(pid, None)


class PpeConfirmationTracker:
    """Requires N consecutive frames *missing* a required item before alerting.

    Replaces ``WeaponConfirmationTracker``. The difference is not cosmetic:
    the weapon counter was global to the frame, while this one is keyed by
    tracked person id, because the violation belongs to one worker. Someone
    without a helmet for N frames alerts even if another person just walked
    into shot.

    Note the inversion at the heart of the rule: a weapon alert fires on the
    *presence* of a detection, a PPE alert on its *absence*. A miss by the
    model therefore creates a false alarm instead of suppressing one, which
    is why the confidence threshold here has to be loose rather than strict.
    """

    def __init__(self, frames_required: int, forget_after_frames: int = 30):
        self.frames_required = frames_required
        self.forget_after_frames = forget_after_frames
        self._consecutive: Dict[int, int] = {}
        self._idle: Dict[int, int] = {}

    def update(self, person_id: int, missing: bool) -> bool:
        self._consecutive[person_id] = (
            self._consecutive.get(person_id, 0) + 1 if missing else 0
        )
        self._idle[person_id] = 0
        return self._consecutive[person_id] >= self.frames_required

    def prune(self, seen: Iterable[int]) -> None:
        """Forget IDs that left the scene, otherwise the dicts grow forever."""
        seen = set(seen)
        for person_id in list(self._idle):
            if person_id in seen:
                continue
            self._idle[person_id] += 1
            if self._idle[person_id] > self.forget_after_frames:
                self._idle.pop(person_id, None)
                self._consecutive.pop(person_id, None)


def associate_ppe(
    person_boxes: Sequence[BoundingBox],
    ppe_boxes: Sequence[Tuple[BoundingBox, str, float]],
    overlap_threshold: float,
) -> List[Set[str]]:
    """Assign each PPE box to the one person it best fits.

    Returns, per person (same order as ``person_boxes``), the set of PPE
    class names found on them.

    A given item goes to a single person — the one with the highest overlap —
    so two workers standing shoulder to shoulder cannot share one helmet.
    """
    present: List[Set[str]] = [set() for _ in person_boxes]

    for ppe_box, name, _conf in ppe_boxes:
        best_index = None
        best_ratio = overlap_threshold

        for index, person_box in enumerate(person_boxes):
            ratio = box_overlap_ratio(ppe_box, person_box)
            if ratio >= best_ratio:
                best_index = index
                best_ratio = ratio

        if best_index is not None:
            present[best_index].add(name)

    return present


def compute_risk_level(
    person_count: int,
    max_dwell_seconds: int,
    violation_confirmed: bool,
    dwell_threshold: int,
    person_threshold: int,
) -> str:
    """Same 3-tier shape as the original ``calcular_risco()``.

    CHANGED: the critical tier is triggered by a confirmed missing-PPE
    violation instead of a confirmed weapon. The medium tier is the one rule
    kept from the surveillance version — it counts people and how long they
    stay, which on a work site reads as crowding rather than loitering.
    """
    if violation_confirmed:
        return "critical"
    if max_dwell_seconds >= dwell_threshold or person_count >= person_threshold:
        return "medium"
    return "low"
