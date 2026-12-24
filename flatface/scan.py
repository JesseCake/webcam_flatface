"""Guided head scan: builds an ear-to-ear texture in the neutral layout."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from .geometry import HeadModel
from .renderer import match_gain

SCAN_PATH = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "flatface/scan.npz"
FRONT_FRAMES = 20
MIN_TURN = 35.0  # degrees that count as a real turn


class Scanner:
    """FRONT -> one side -> other side -> done.  Either side may come first."""

    def __init__(self, model: HeadModel, size: int):
        self.model, self.size = model, size
        self.stage = "front"
        self.shapes: list[np.ndarray] = []
        self.peak = {-1: 0.0, 1: 0.0}
        self.finished = {-1: False, 1: False}
        self.rgb = np.zeros((size, size, 3), np.float32)
        self.best = np.zeros((size, size), np.float32)
        self.weight = np.zeros((size, size), np.float32)
        self.last_yaw: float | None = None
        x = np.abs(np.linspace(-1, 1, size, dtype=np.float32))
        self.centre = np.clip((0.55 - x) / 0.15, 0, 1)[None, :]

    @property
    def done(self) -> bool:
        return self.stage == "done"

    @property
    def message(self) -> str:
        if self.stage == "front":
            return f"Look straight ahead, face relaxed  {len(self.shapes)}/{FRONT_FRAMES}"
        if self.stage == "turn":
            side = next((s for s in (-1, 1) if self.peak[s] >= MIN_TURN and not self.finished[s]), None)
            if side:
                return f"{self.peak[side]:.0f} deg captured - further if you can, then back to centre"
            if any(self.finished.values()):
                return "Now slowly turn to the OTHER side, eyes on where you're facing"
            return "Slowly turn your head to one side until your ear shows"
        return "Scan complete"

    def observe(self, yaw: float, head_lm: np.ndarray) -> bool:
        """Advance the state machine; True when this frame should be merged."""
        speed = 0.0 if self.last_yaw is None else abs(yaw - self.last_yaw)
        self.last_yaw = yaw
        if self.stage == "front":
            if abs(yaw) < 12 and speed < 2:
                self.shapes.append(head_lm)
            if len(self.shapes) >= FRONT_FRAMES:
                self.model.set_neutral(np.median(self.shapes, axis=0))
                self.stage = "turn"
            return False
        if self.stage == "done":
            return False
        side = 1 if yaw > 0 else -1
        if not self.finished[side]:
            self.peak[side] = max(self.peak[side], abs(yaw))
        for s in (-1, 1):
            if self.peak[s] >= MIN_TURN and (abs(yaw) < 15 or side != s):
                self.finished[s] = True
        if all(self.finished.values()):
            self.stage = "done"
        return speed < 6  # skip motion-blurred frames

    def merge(self, rgba: np.ndarray, yaw: float = 0.0) -> None:
        """Average the views, weighted steeply towards those that saw a texel squarely."""
        new = rgba[..., :3].astype(np.float32)
        q = rgba[..., 3].astype(np.float32) / 255
        # Eyes and mouth shift while turning, so take the middle from frontal views.
        turned = np.clip((abs(yaw) - 10) / 20, 0, 1)
        q *= 1 - 0.6 * turned * self.centre
        if self.best.any():
            n = 45
            sm = lambda x: cv2.resize(x, (n, n), interpolation=cv2.INTER_AREA)
            g = match_gain(sm(self.rgb), sm(self.best), sm(new), sm(q))
            new = np.clip(new * cv2.resize(g, (self.size, self.size)), 0, 255)
        w = q**8
        self.weight += w
        self.rgb += (w / np.maximum(self.weight, 1e-20))[..., None] * (new - self.rgb)
        self.best = np.maximum(self.best, q)

    def result(self) -> np.ndarray:
        """RGBA texture with texels no view ever saw filled from their surroundings."""
        seen = np.clip((self.best - 0.1) / 0.12, 0, 1)[..., None]
        fill, weight = np.zeros_like(self.rgb), np.zeros_like(seen)
        for sigma in (4, 12, 36, 108):  # nearest scale that has data dominates
            k = 50.0 ** -np.log(sigma / 4)
            fill += k * cv2.GaussianBlur(self.rgb * seen, (0, 0), sigma)
            weight += k * cv2.GaussianBlur(seen, (0, 0), sigma)[..., None]
        rgb = self.rgb * seen + (1 - seen) * fill / np.maximum(weight, 1e-9)
        alpha = np.full(self.best.shape, 255.0 if seen.any() else 0.0)
        return np.dstack([np.clip(rgb, 0, 255), alpha]).astype(np.uint8)


def save_scan(atlas: np.ndarray, model: HeadModel, path: Path = SCAN_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, atlas=atlas, neutral=model.neutral,
                        vertex_layout=model.neutral_layout)
    tmp.chmod(0o600)
    tmp.replace(path)


def load_scan(path: Path = SCAN_PATH):
    """(atlas, neutral shape, atlas position of every mesh vertex) or None."""
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as z:
        if "vertex_layout" not in z:
            return None
        return z["atlas"], z["neutral"], z["vertex_layout"]
