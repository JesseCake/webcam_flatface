"""Camera frame in, square flattened face out."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import HeadModel, solve_pose
from .renderer import Renderer
from .scan import SCAN_PATH, Scanner, load_scan, save_scan
from .tracker import OneEuro, Tracker


@dataclass
class Settings:
    expression: float = 1.0  # 0 = features pinned like a real UV map, 2 = cartoonish
    square: float = 0.5  # how far the face outline is pushed into the corners
    coverage: float = 110.0  # degrees from the nose to the left/right edge
    mirror: bool = False


class Pipeline:
    def __init__(self, size: int = 720, settings: Settings | None = None, scan_path=SCAN_PATH):
        self.size, self.scan_path = size, scan_path
        self.settings = settings or Settings()
        self.tracker = Tracker()
        self.model = HeadModel(self.settings.coverage, self.settings.square)
        self.renderer = Renderer(size)
        self.renderer.set_mesh(self.model.tris, len(self.model.verts))
        self.scanner: Scanner | None = None
        self.atlas = None  # scan in the layout it was captured with
        self.atlas_layout = None
        self._px, self._head = OneEuro(4.0, 0.05), OneEuro(2.0, 1.0)
        self._warmup: list[np.ndarray] = []
        self.last = np.zeros((size, size, 3), np.uint8)
        self.landmarks = None
        self.yaw = 0.0
        if (saved := load_scan(scan_path)) is not None:
            atlas, neutral, layout = saved
            if atlas.shape[0] != size:
                atlas = cv2.resize(atlas, (size, size), interpolation=cv2.INTER_AREA)
            self.model.set_neutral(neutral)
            self._use_atlas(atlas, layout)

    @property
    def has_scan(self) -> bool:
        return self.atlas is not None

    def _use_atlas(self, atlas, vertex_layout) -> None:
        # The atlas keeps the vertex positions it was captured with, so moving
        # the sliders never needs a re-scan.
        self.atlas, self.atlas_layout = atlas, vertex_layout
        self.renderer.set_atlas(atlas)

    def start_scan(self) -> None:
        self.scanner = Scanner(self.model, self.size)
        self._head.reset()

    def cancel_scan(self) -> None:
        self.scanner = None

    def clear_scan(self) -> None:
        self.scan_path.unlink(missing_ok=True)
        self.atlas = self.atlas_layout = None
        self.renderer.set_atlas(None)

    def process(self, frame: np.ndarray, t: float) -> np.ndarray:
        """BGR in, BGR square out.  Without a face the last output is held."""
        m, s = self.model, self.settings
        if (m.coverage, m.square) != (s.coverage, s.square):
            m.configure(s.coverage, s.square)
        found = self.tracker(frame, t)
        if found is None:
            self.landmarks = None
            self._px.reset(), self._head.reset()
            return self._finish(self.last)
        lm, matrix = found
        size = (frame.shape[1], frame.shape[0])
        lm = self._px(lm, t)
        pose, head = solve_pose(lm, matrix, m.neutral, size)
        self.landmarks, self.yaw = lm, pose.yaw

        # Until a scan exists, learn the resting shape from the first frontal frames.
        if not self.has_scan and self.scanner is None and len(self._warmup) < 30 and abs(pose.yaw) < 15:
            self._warmup.append(head)
            if len(self._warmup) == 30:
                m.set_neutral(np.median(self._warmup, axis=0))
                pose, head = solve_pose(lm, matrix, m.neutral, size)

        self.renderer.upload_frame(frame)
        if self.scanner is not None:
            pose, head = self._scan_step(lm, matrix, pose, head, size)

        # Landmarks on the far side of a turned head are guesses: calm them down.
        facing = m.facing(pose)
        trust = np.clip((facing[:468] + 0.1) / 0.4, 0, 1)[:, None]
        head = self._head(m.neutral + trust * (head - m.neutral), t)
        neutral_uv = self.atlas_layout if self.has_scan else m.neutral_layout
        self.last = self.renderer.render(m.live_layout(head, s.expression), neutral_uv,
                                         m.image_points(pose, lm[:, :2]), m.depth, facing, pose.yaw)
        return self._finish(self.last)

    def _scan_step(self, lm, matrix, pose, head, size):
        m, sc = self.model, self.scanner
        stage = sc.stage
        merge = sc.observe(pose.yaw, head)
        if stage == "front" and sc.stage == "turn":  # personal shape just replaced
            pose, head = solve_pose(lm, matrix, m.neutral, size)
            merge = True
        if merge:
            sc.merge(self.renderer.unwrap(m.neutral_layout, m.image_points(pose, lm[:, :2]),
                                          m.depth, m.facing(pose)), pose.yaw)
        if sc.done:
            atlas = sc.result()
            self._use_atlas(atlas, m.neutral_layout)
            save_scan(atlas, m, self.scan_path)
            self.scanner = None
        return pose, head

    def _finish(self, img: np.ndarray) -> np.ndarray:
        return cv2.flip(img, 1) if self.settings.mirror else img

    def close(self) -> None:
        self.tracker.close()
        self.renderer.close()
