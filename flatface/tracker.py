"""MediaPipe face landmarks plus jitter smoothing."""
from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

from .geometry import ASSETS, N_FACE


class OneEuro:
    """Smooths slow jitter heavily while letting fast motion through."""

    def __init__(self, min_cutoff: float, beta: float):
        self.min_cutoff, self.beta = min_cutoff, beta
        self.reset()

    def reset(self) -> None:
        self.x = self.dx = self.t = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        if self.x is None or t - self.t > 0.5:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        alpha = lambda fc: 1 / (1 + 1 / (2 * np.pi * fc * dt))
        self.dx = self.dx + alpha(1.0) * ((x - self.x) / dt - self.dx)
        self.x = self.x + alpha(self.min_cutoff + self.beta * np.abs(self.dx)) * (x - self.x)
        self.t = t
        return self.x


class Tracker:
    def __init__(self):
        self._lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(ASSETS / "face_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO,
            output_facial_transformation_matrixes=True,
            min_face_presence_confidence=0.4, min_tracking_confidence=0.4))
        self._last_ms = -1

    def __call__(self, bgr: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray] | None:
        """(468x3 landmarks in pixels, 4x4 head matrix), or None without a face."""
        ms = max(int(t * 1000), self._last_ms + 1)  # must strictly increase
        self._last_ms = ms
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self._lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms)
        if not res.face_landmarks or not res.facial_transformation_matrixes:
            return None
        h, w = bgr.shape[:2]
        lm = np.array([(p.x, p.y, p.z) for p in res.face_landmarks[0][:N_FACE]]) * (w, h, w)
        return lm, np.array(res.facial_transformation_matrixes[0])

    def close(self) -> None:
        self._lm.close()
