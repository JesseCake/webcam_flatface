"""Camera discovery, threaded capture, and the virtual-camera output (Linux/V4L2)."""
from __future__ import annotations

import fcntl
import os
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyvirtualcam

OUTPUT_LABEL = "Flatface"
_QUERYCAP = 0x80685600
_ENUM_FMT = 0xC0405602
_CAPTURE, _OUTPUT = 0x1, 0x2


@dataclass(frozen=True)
class Camera:
    path: str
    name: str

    def __str__(self) -> str:
        return f"{self.name} ({self.path})"


def _label(node: str) -> str:
    return (Path("/sys/class/video4linux") / node / "name").read_text().strip()


def _nodes() -> list[str]:
    return sorted((p.name for p in Path("/sys/class/video4linux").glob("video*")),
                  key=lambda n: int(n[5:]))


def _query(path: str) -> tuple[int, bool]:
    """(device capability bits, has at least one single-planar capture format)."""
    fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
    try:
        buf = bytearray(104)
        fcntl.ioctl(fd, _QUERYCAP, buf)
        caps = struct.unpack_from("I", buf, 88)[0]
        fmt = bytearray(64)
        struct.pack_into("II", fmt, 0, 0, 1)
        try:
            fcntl.ioctl(fd, _ENUM_FMT, fmt)
            return caps, True
        except OSError:
            return caps, False
    finally:
        os.close(fd)


def list_cameras() -> list[Camera]:
    """Cameras that can deliver a picture: skips metadata nodes, raw sensor
    nodes, idle loopback devices, and our own output."""
    found = []
    for node in _nodes():
        path, name = f"/dev/{node}", _label(node)
        if name == OUTPUT_LABEL:
            continue
        try:
            caps, has_format = _query(path)
        except OSError:
            continue
        if caps & _CAPTURE and has_format:
            found.append(Camera(path, name))
    return found


def find_output() -> str | None:
    return next((f"/dev/{n}" for n in _nodes() if _label(n) == OUTPUT_LABEL), None)


class Capture:
    """Reads in the background and keeps only the newest frame, so lag never builds up."""

    def __init__(self, path: str, width: int = 1920, height: int = 1080):
        self.cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open {path}. Is another program using it?")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self._cond = threading.Condition()
        self._frame, self._seq, self._read = None, 0, 0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            with self._cond:
                self._frame, self._seq = frame, self._seq + 1
                self._cond.notify()
        self.cap.release()

    def read(self, timeout: float = 0.5) -> np.ndarray | None:
        """Next unseen frame, or None if the camera has gone quiet."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq != self._read, timeout):
                return None
            self._read = self._seq
            return self._frame

    def close(self) -> None:
        self._running = False
        self._thread.join(2)


class Output:
    def __init__(self, path: str, size: int, fps: int = 30):
        self.cam = pyvirtualcam.Camera(size, size, fps, device=path, print_fps=False,
                                       fmt=pyvirtualcam.PixelFormat.BGR)

    def send(self, bgr: np.ndarray) -> None:
        self.cam.send(np.ascontiguousarray(bgr))

    def close(self) -> None:
        self.cam.close()
