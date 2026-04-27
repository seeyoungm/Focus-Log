from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


LEFT_EYE_INDICES = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_INDICES = (362, 385, 387, 263, 373, 380)


@dataclass(slots=True)
class DrowsinessMetrics:
    state: str
    ear: float | None
    face_detected: bool
    eyes_closed_duration: float


class DrowsinessDetector:
    """Tracks prolonged eye closure to flag likely drowsiness."""

    def __init__(self, ear_threshold: float = 0.21, alert_duration: float = 1.2) -> None:
        self.ear_threshold = ear_threshold
        self.alert_duration = alert_duration
        self._closed_started_at: float | None = None

    def update(self, ear: float | None, now: float) -> DrowsinessMetrics:
        if ear is None:
            self._closed_started_at = None
            return DrowsinessMetrics(
                state="NO_FACE",
                ear=None,
                face_detected=False,
                eyes_closed_duration=0.0,
            )

        if ear < self.ear_threshold:
            if self._closed_started_at is None:
                self._closed_started_at = now
            eyes_closed_duration = now - self._closed_started_at
        else:
            self._closed_started_at = None
            eyes_closed_duration = 0.0

        state = "DROWSY" if eyes_closed_duration >= self.alert_duration else "AWAKE"
        return DrowsinessMetrics(
            state=state,
            ear=ear,
            face_detected=True,
            eyes_closed_duration=eyes_closed_duration,
        )


def compute_average_ear(face_landmarks, frame_width: int, frame_height: int) -> tuple[float, dict[str, np.ndarray]]:
    left_eye = _extract_eye_points(face_landmarks.landmark, LEFT_EYE_INDICES, frame_width, frame_height)
    right_eye = _extract_eye_points(face_landmarks.landmark, RIGHT_EYE_INDICES, frame_width, frame_height)
    average_ear = (_eye_aspect_ratio(left_eye) + _eye_aspect_ratio(right_eye)) / 2.0
    return average_ear, {"left_eye": left_eye, "right_eye": right_eye}


def _extract_eye_points(landmarks, indices: Iterable[int], frame_width: int, frame_height: int) -> np.ndarray:
    points = []
    for index in indices:
        landmark = landmarks[index]
        points.append(
            (
                int(landmark.x * frame_width),
                int(landmark.y * frame_height),
            )
        )
    return np.array(points, dtype=np.int32)


def _eye_aspect_ratio(eye_points: np.ndarray) -> float:
    vertical_1 = np.linalg.norm(eye_points[1] - eye_points[5])
    vertical_2 = np.linalg.norm(eye_points[2] - eye_points[4])
    horizontal = np.linalg.norm(eye_points[0] - eye_points[3])
    if horizontal == 0:
        return 0.0
    return float((vertical_1 + vertical_2) / (2.0 * horizontal))
