"""Runs capture -> pipeline -> virtual camera on one thread (OpenGL needs that)."""
from __future__ import annotations

import queue
import threading
import time
import traceback

import cv2
import numpy as np

from .cameras import Capture, Output
from .pipeline import Pipeline, Settings


class Worker(threading.Thread):
    def __init__(self, camera: str, output: str | None, size: int, settings: Settings):
        super().__init__(daemon=True)
        self.camera, self.output, self.size, self.settings = camera, output, size, settings
        self._stop_event = threading.Event()
        self._commands: queue.SimpleQueue[str] = queue.SimpleQueue()
        self.view: tuple[np.ndarray, np.ndarray] | None = None  # (camera, result), both BGR
        self.status, self.error = "Starting...", None
        self.scanning = self.has_scan = False
        self.fps = 0.0

    def command(self, name: str) -> None:
        """'scan', 'cancel' or 'clear'."""
        self._commands.put(name)

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        cap = out = pipe = None
        try:
            cap = Capture(self.camera)
            pipe = Pipeline(self.size, self.settings)
            if self.output:
                out = Output(self.output, self.size)
            self._loop(cap, pipe, out)
        except Exception as e:
            traceback.print_exc()
            self.error = str(e) or type(e).__name__
        finally:
            for x in (cap, out, pipe):
                if x is not None:
                    x.close()

    def _loop(self, cap, pipe, out) -> None:
        last = time.monotonic()
        while not self._stop_event.is_set():
            while not self._commands.empty():
                {"scan": pipe.start_scan, "cancel": pipe.cancel_scan,
                 "clear": pipe.clear_scan}[self._commands.get()]()
            frame = cap.read()
            if frame is None:
                self.status = "No picture from the camera"
                if out:
                    out.send(pipe.last)
                continue
            result = pipe.process(frame, time.monotonic())
            if out:
                out.send(result)
            now = time.monotonic()
            self.fps += 0.1 * (1 / max(now - last, 1e-3) - self.fps)
            last = now
            self.scanning, self.has_scan = pipe.scanner is not None, pipe.has_scan
            if pipe.landmarks is None:
                self.status = "No face found - holding the last picture"
            elif pipe.scanner:
                self.status = pipe.scanner.message
            else:
                self.status = "Live" if pipe.has_scan else "Live - run a scan to fill in your ears and sides"
            self.view = (self._annotate(frame, pipe), result)

    @staticmethod
    def _annotate(frame, pipe) -> np.ndarray:
        k = 360 / frame.shape[0]
        img = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        if pipe.landmarks is not None:
            for x, y in (pipe.landmarks[::3, :2] * k).astype(int):
                cv2.circle(img, (int(x), int(y)), 1, (120, 255, 120), -1)
        return cv2.flip(img, 1)  # people expect to see themselves mirrored
