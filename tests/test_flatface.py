import cv2
import numpy as np
import pytest

from flatface.geometry import VFOV, HeadModel, Pose, similarity, solve_pose
from flatface.pipeline import Pipeline, Settings
from flatface.scan import Scanner

CAM = 720
F = CAM / 2 / np.tan(VFOV / 2)


def rot(yaw, pitch=0.0):
    y, p = np.radians([yaw, pitch])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return rx @ ry


def make_pose(yaw, pitch=0.0):
    return Pose(1.0, rot(yaw, pitch), np.array([1.0, 0.5, -45.0]), F, (CAM, CAM))


def observe(face, pose):
    """What MediaPipe would report for this face: pixel landmarks + matrix."""
    px = pose.project(face)
    z = (face @ pose.r.T)[:, 2]
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = pose.r, pose.t
    return np.c_[px, -z * F / 45.0], m


def test_similarity_recovers_transform():
    src = np.random.default_rng(0).normal(size=(30, 3))
    s, r, t = similarity(src, 1.7 * src @ rot(40, 10).T + [1, 2, 3])
    assert s == pytest.approx(1.7) and np.allclose(r, rot(40, 10)) and np.allclose(t, [1, 2, 3])


@pytest.mark.parametrize("square", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("coverage", [95, 110, 130])
def test_layout_fills_square_without_folds(square, coverage):
    m = HeadModel(coverage, square)
    q = m.neutral_layout
    assert np.abs(q).max() <= 1 + 1e-9
    for c in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
        assert np.linalg.norm(q - c, axis=1).min() < 1e-6
    a, b, c = (q[m.tris[:, i]] for i in range(3))
    area = np.cross(np.c_[b - a, np.zeros(len(a))], np.c_[c - a, np.zeros(len(a))])[:, 2] / 2
    assert area.sum() == pytest.approx(4, rel=1e-3)  # covers it exactly once
    assert -area[area < 0].sum() < 0.01


@pytest.mark.parametrize("yaw", [-50, 0, 35])
def test_head_pose_is_removed(yaw):
    m = HeadModel()
    lm, mat = observe(m.neutral, make_pose(yaw, 8))
    pose, head = solve_pose(lm, mat, m.neutral, (CAM, CAM))
    assert abs(pose.yaw - yaw) < 3
    assert np.abs(m.live_layout(head, 1.0) - m.neutral_layout).max() < 0.06


def test_middle_of_face_keeps_its_proportions():
    m = HeadModel()
    pts = [33, 133, 362, 263, 1, 4, 98, 327, 61, 291, 0, 17, 105, 334]  # eyes, nose, mouth, brows
    a, b = m.neutral[pts, :2], m.neutral_layout[pts] * m.y_half
    a, b = a - a.mean(0), b - b.mean(0)
    assert np.linalg.norm(a - b, axis=1).max() < 0.35  # cm, on a ~18 cm face


def test_expression_moves_mouth_and_can_be_pinned():
    m = HeadModel()
    face = m.neutral.copy()
    face[14, 1] -= 2  # lower lip drops 2 cm
    lm, mat = observe(face, make_pose(10))
    _, head = solve_pose(lm, mat, m.neutral, (CAM, CAM))
    drop = lambda e: (m.neutral_layout - m.live_layout(head, e))[14, 1]
    assert drop(1.0) > 0.1 and drop(2.0) == pytest.approx(2 * drop(1.0))
    assert drop(0.0) == 0


def test_scan_needs_both_sides():
    m = HeadModel()
    sc = Scanner(m, 32)
    for y in [0] * 20 + list(range(0, 60, 3)) + list(range(60, -1, -3)):
        sc.observe(y, m.canonical)
    assert sc.stage == "turn" and "OTHER" in sc.message
    for y in list(range(0, -60, -3)) + list(range(-60, 1, 3)):
        sc.observe(y, m.canonical)
    assert sc.done


class FakeTracker:
    def __call__(self, frame, t):
        return self.result

    def close(self):
        pass


@pytest.fixture
def rig(tmp_path):
    """A textured synthetic head in front of a virtual camera."""
    p = Pipeline(720, Settings(), scan_path=tmp_path / "scan.npz")
    p.tracker.close()
    p.tracker = FakeTracker()
    m = HeadModel()
    yy, xx = np.mgrid[0:720, 0:720]
    tex = np.dstack([60 + xx * 0.2, 60 + yy * 0.2, 130 + 60 * (((xx // 60) + (yy // 60)) % 2),
                     np.full_like(xx, 255)]).astype(np.uint8)
    uv = np.c_[m.neutral_layout[:, 0] + 1, 1 - m.neutral_layout[:, 1]] / 2

    def shoot(yaw, light=1.0):
        pose = make_pose(yaw)
        px = pose.project(m.verts)
        z = (m.verts @ pose.r.T + pose.t)[:, 2]
        r = p.renderer
        src = r.ctx.texture((720, 720), 4, tex.tobytes())
        ndc = np.c_[px[:, 0] / 360 - 1, 1 - px[:, 1] / 360]
        r._draw(r.live_fbo, src, ndc, uv, np.clip((z + 80) / 70, 0, 1), np.ones(len(z)), True)
        img = np.frombuffer(r.live.read(), np.uint8).reshape(720, 720, 4)[..., :3]
        src.release()
        p.tracker.result = observe(m.neutral, pose)
        return np.clip(img * light, 0, 255).astype(np.uint8)

    yield p, shoot, tex[..., :3]
    p.close()


def error(a, b, cols):
    return np.abs(a[60:660, cols].astype(float) - b[60:660, cols]).mean()


def test_scan_recovers_sides_and_relights(rig):
    p, shoot, truth = rig
    sides = np.r_[20:150, 570:700]
    t = 0.0

    def run(yaw, light=1.0):
        nonlocal t
        t += 1 / 30
        return p.process(shoot(yaw, light), t)

    before = error(run(0), truth, sides)
    p.start_scan()
    for y in [0] * 22 + list(range(0, 62, 3)) + list(range(60, -61, -3)) + list(range(-60, 1, 3)):
        run(y)
    assert p.scanner is None and p.has_scan and p.scan_path.exists()
    for _ in range(20):
        out = run(0)
    assert error(out, truth, sides) < min(12, before)
    assert error(out, truth, np.r_[200:520]) < 12
    for _ in range(30):  # room gets darker: scanned sides must follow
        out = run(0, 0.6)
    assert error(out, truth * 0.6, sides) < 12
    # Head turned away: output still shows a whole, centred face.
    for _ in range(20):
        out = run(40)
    assert error(out, truth, np.r_[20:700]) < 16

    again = Pipeline(720, Settings(), scan_path=p.scan_path)
    assert again.has_scan
    again.close()
    p.clear_scan()
    assert not p.has_scan and not p.scan_path.exists()


def test_losing_the_face_holds_last_picture(rig):
    p, shoot, _ = rig
    out = p.process(shoot(0), 0.1)
    p.tracker.result = None
    assert np.array_equal(p.process(np.zeros((CAM, CAM, 3), np.uint8), 0.2), out)
