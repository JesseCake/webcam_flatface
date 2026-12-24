"""Head model, cylindrical unwrap, and pose maths (no I/O, no GPU).

Head space is MediaPipe's canonical space: centimetres, +x = image right for a
camera-facing subject, +y up, +z out of the face.  Layout space is the output
square, [-1, 1]^2 with +y up.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).parent / "assets"
N_FACE = 468
RINGS = 8
AXIS_Z = -4.0  # vertical axis of the unwrap cylinder, roughly between the ears
VFOV = np.radians(63.0)  # virtual camera used by MediaPipe's face geometry

# Points that barely move with expression: forehead, nose bridge, temples, eye corners.
RIGID = np.array([10, 338, 109, 151, 9, 8, 168, 6, 197, 195, 5, 4, 33, 133, 362, 263,
                  127, 356, 234, 454, 21, 251, 54, 284, 103, 332, 67, 297, 93, 323])


def load_canonical() -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    for line in (ASSETS / "canonical_face_model.obj").read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            verts.append([float(x) for x in p[1:4]])
        elif p[0] == "f":
            faces.append([int(x.split("/")[0]) - 1 for x in p[1:4]])
    return np.array(verts), np.array(faces, dtype=np.int32)


OVAL_THETA = 78.0  # where the tracked face ends, just in front of the ears


def boundary_loop(faces: np.ndarray) -> np.ndarray:
    """Ordered face-oval vertex indices (edges that belong to one triangle)."""
    edges = {(int(a), int(b)) for f in faces for a, b in zip(f, np.roll(f, -1))}
    nxt = {a: b for a, b in edges if (b, a) not in edges}
    start = cur = next(iter(nxt))
    loop = [start]
    while (cur := nxt[cur]) != start:
        loop.append(cur)
    return np.array(loop)


def similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Umeyama: s, R, t with dst ~= s * R @ src + t."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, d, vt = np.linalg.svd(b.T @ a)
    sign = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
    r = (u * sign) @ vt
    s = float((d * sign).sum() / (a**2).sum())
    return s, r, md - s * r @ ms


def square_radius(d: np.ndarray) -> np.ndarray:
    """Distance from centre to the edge of the unit square along unit vectors d."""
    return 1.0 / np.maximum(np.abs(d).max(-1), 1e-9)


@dataclass
class Pose:
    s: float
    r: np.ndarray
    t: np.ndarray
    f: float
    size: tuple[int, int]  # w, h

    def project(self, p: np.ndarray) -> np.ndarray:
        c = self.s * p @ self.r.T + self.t
        z = np.minimum(c[:, 2], -1.0)
        return np.c_[self.size[0] / 2 - self.f * c[:, 0] / z,
                     self.size[1] / 2 + self.f * c[:, 1] / z]

    @property
    def yaw(self) -> float:
        return float(np.degrees(np.arctan2(self.r[0, 2], self.r[2, 2])))

    @property
    def pitch(self) -> float:
        return float(np.degrees(np.arcsin(np.clip(-self.r[1, 2], -1, 1))))


def solve_pose(lm: np.ndarray, matrix: np.ndarray, neutral: np.ndarray,
               size: tuple[int, int]) -> tuple[Pose, np.ndarray]:
    """Return the head pose and the landmarks expressed in head space.

    lm is (468, 3): x, y in pixels and MediaPipe's relative z scaled by width.
    """
    w, h = size
    f = h / 2 / np.tan(VFOV / 2)
    mean_z = float((neutral @ matrix[2, :3]).mean() + matrix[2, 3])
    zc = np.minimum(mean_z - (lm[:, 2] - lm[:, 2].mean()) * -mean_z / f, -1.0)
    cam = np.c_[(lm[:, 0] - w / 2) * -zc / f, (h / 2 - lm[:, 1]) * -zc / f, zc]
    s, r, t = similarity(neutral[RIGID], cam[RIGID])
    return Pose(s, r, t, f, size), (cam - t) @ r / s


class HeadModel:
    """Face mesh plus rings that carry it past the ears to the square's edge."""

    def __init__(self, coverage: float = 110.0, square: float = 0.5):
        self.canonical, self.face_tris = load_canonical()
        self.oval = boundary_loop(self.face_tris)
        self.coverage, self.square = coverage, square
        self.set_neutral(self.canonical)

    def configure(self, coverage: float, square: float) -> None:
        self.coverage, self.square = coverage, square
        self.set_neutral(self.neutral)

    # ---- layout -------------------------------------------------------
    def _raw_layout(self, p: np.ndarray) -> np.ndarray:
        theta = np.degrees(np.arctan2(p[:, 0], p[:, 2] - AXIS_Z))
        return np.c_[self._across(theta, p[:, 0]), (p[:, 1] - self.y_mid) / self.y_half]

    def _across(self, theta: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Horizontal position: a plain front view in the middle, so the face keeps
        its real proportions, easing into an unwrap from the cheekbones back."""
        a = np.abs(theta)
        edge = self.half_width / self.y_half
        side = np.where(a < OVAL_THETA, edge - (OVAL_THETA - a) * 0.0068,
                        edge + (a - OVAL_THETA) * (1 - edge) / (self.coverage - OVAL_THETA))
        w = np.clip((a - 25) / 40, 0, 1)
        w = w * w * (3 - 2 * w)
        return (1 - w) * x / self.y_half + w * np.sign(theta) * side

    def _angle(self, u: np.ndarray) -> np.ndarray:
        """Angle (radians) round the modelled skull for a horizontal position."""
        t = np.linspace(-self.coverage, self.coverage, 721)
        table = self._across(t, self.half_width * np.sin(np.radians(t)))
        return np.radians(np.interp(u, np.maximum.accumulate(table), t))

    def _square_up(self, q: np.ndarray) -> np.ndarray:
        """Push the face oval out towards the square, leaving the centre alone."""
        rad = np.linalg.norm(q, axis=1)
        d = q / np.maximum(rad, 1e-9)[:, None]
        ang = np.arctan2(d[:, 1], d[:, 0])
        edge = square_radius(d)
        oval = np.minimum(np.interp(ang, self._oval_ang, self._oval_rad, period=2 * np.pi),
                          0.97 * edge)
        target = oval + self.square * np.maximum(0.93 * edge - oval, 0)
        inner = rad + (target - oval) * (rad / oval) ** 5
        outer = target + (rad - oval) * (edge - target) / (edge - oval)
        return d * np.where(rad <= oval, inner, outer)[:, None]

    def layout(self, p: np.ndarray) -> np.ndarray:
        return self._square_up(self._raw_layout(p))

    # ---- 3D -----------------------------------------------------------
    def _skull(self, theta: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Smooth stand-in for the head outside the landmark mesh."""
        up = np.sqrt(np.clip(1 - (np.maximum(y - 2, 0) / 11.5) ** 2, 0.05, 1))
        k = np.clip((-1 - y) / 10, 0, 1)
        shrink = up * (1 - 0.3 * k * k * (3 - 2 * k))
        return np.c_[self.half_width * shrink * np.sin(theta), y,
                     AXIS_Z + 9.5 * shrink * np.cos(theta)]

    def set_neutral(self, neutral: np.ndarray) -> None:
        self.neutral = np.asarray(neutral, dtype=float)
        ov = self.neutral[self.oval]
        self.half_width = np.abs(ov[:, 0]).max()
        lo, hi = ov[:, 1].min() - 1.0, ov[:, 1].max() + 1.8
        self.y_mid, self.y_half = (lo + hi) / 2, (hi - lo) / 2

        raw = self._raw_layout(ov)
        ang = np.arctan2(raw[:, 1], raw[:, 0])
        order = np.argsort(ang)
        self._oval_ang = ang[order]
        self._oval_rad = np.linalg.norm(raw, axis=1)[order]

        # Ring vertices run along rays from each oval vertex to the border.  The
        # nearest ray is snapped to each corner so the mesh covers the square.
        d = raw / np.linalg.norm(raw, axis=1)[:, None]
        edge = d * square_radius(d)[:, None]
        for c in np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], float):
            edge[np.argmin(((edge - c) ** 2).sum(1))] = c
        ts = np.arange(1, RINGS + 1) / RINGS
        rings, layouts = [], []
        ov_off = ov - self._skull(self._angle(raw[:, 0]), ov[:, 1])
        for t in ts:
            q = raw + (edge - raw) * t
            p = self._skull(self._angle(q[:, 0]), q[:, 1] * self.y_half + self.y_mid)
            rings.append(p + ov_off * (1 - t) ** 2)
            layouts.append(self._square_up(q))
        self.ring_fade = np.repeat(1 - ts, len(self.oval))[:, None]
        self.verts = np.vstack([self.neutral, *rings])
        self.neutral_layout = np.vstack([self.layout(self.neutral), *layouts])

        n = len(self.oval)
        tris = [self.face_tris]
        prev = self.oval
        for k in range(RINGS):
            cur = N_FACE + k * n + np.arange(n)
            a, b, c, e = prev, np.roll(prev, -1), cur, np.roll(cur, -1)
            tris += [np.c_[a, c, b], np.c_[b, c, e]]
            prev = cur
        self.tris = np.vstack(tris).astype(np.int32)

        v = self.verts
        fn = np.cross(v[self.tris[:, 1]] - v[self.tris[:, 0]], v[self.tris[:, 2]] - v[self.tris[:, 0]])
        nrm = np.zeros_like(v)
        for i in range(3):
            np.add.at(nrm, self.tris[:, i], fn)
        self.normals = nrm / np.maximum(np.linalg.norm(nrm, axis=1), 1e-9)[:, None]
        # Nearer the viewer in the unwrap = further from the axis.
        r = np.hypot(v[:, 0], v[:, 2] - AXIS_Z)
        self.depth = np.clip(r / 20.0, 0, 1)

    # ---- per frame ----------------------------------------------------
    def _with_rings(self, face: np.ndarray, base: np.ndarray, delta: np.ndarray) -> np.ndarray:
        par = np.tile(delta[self.oval], (RINGS, 1))
        return np.vstack([face, base[N_FACE:] + par * self.ring_fade])

    def image_points(self, pose: Pose, lm_px: np.ndarray) -> np.ndarray:
        """Where each mesh vertex sits in the camera image."""
        proj = pose.project(self.verts)
        return self._with_rings(lm_px, proj, lm_px - proj[:N_FACE])

    def live_layout(self, head_lm: np.ndarray, expression: float) -> np.ndarray:
        """Unwrapped positions with head pose removed but expression kept."""
        base = self.neutral_layout
        delta = expression * (self.layout(head_lm) - base[:N_FACE])
        return self._with_rings(base[:N_FACE] + delta, base, delta)

    def facing(self, pose: Pose) -> np.ndarray:
        """Cosine between each vertex normal and the direction to the camera."""
        c = pose.s * self.verts @ pose.r.T + pose.t
        view = -c / np.linalg.norm(c, axis=1)[:, None]
        return ((self.normals @ pose.r.T) * view).sum(1)
