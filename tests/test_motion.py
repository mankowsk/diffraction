"""Trails / VectorArrow logic (no browser: a fake SWIFT env records added shapes)."""

import numpy as np
import pytest

sg = pytest.importorskip("spatialgeometry")

from diffraction.visualization.motion import HIDDEN_Z, Trails, VectorArrow, _rotation_z_to


class FakeEnv:
    def __init__(self):
        self.shapes = []

    def add_shape(self, shape, callback=None, name=None):
        self.shapes.append(shape)
        return len(self.shapes) - 1


def test_rotation_z_to():
    for d in ([1, 0, 0], [0, -1, 0], [0, 0, -1], [0.3, -0.2, 0.9]):
        d = np.array(d, float) / np.linalg.norm(d)
        R = _rotation_z_to(d)
        assert np.allclose(R @ [0, 0, 1], d)
        assert np.allclose(R.T @ R, np.eye(3))


def test_trails_history_and_segments():
    env = FakeEnv()
    tr = Trails([(1, 0, 0)] * 2, length=9, segments=3, fade=0.2)
    tr.attach(env, np.zeros((2, 3)))
    assert len(env.shapes) == 6
    assert env.shapes[0].color[3] == pytest.approx(1.0)      # newest bin opaque
    assert env.shapes[2].color[3] == pytest.approx(0.2)      # oldest bin faded
    for k in range(1, 10):
        tr.update(np.array([[k, 0, 0], [0, k, 0]], float))
    newest = np.asarray(tr.lines[0][0].points)                # 3 x N
    assert newest.shape[0] == 3
    assert newest[0, 0] == 9                                   # most recent point first
    # consecutive bins share their boundary point (no gaps)
    assert np.allclose(np.asarray(tr.lines[0][0].points)[:, -1], np.asarray(tr.lines[0][1].points)[:, 0])


def test_vector_arrow_pose_and_length():
    env = FakeEnv()
    arr = VectorArrow(tolerance=0.05)
    arr.attach(env)
    arr.update(np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.5, 0.0]))
    T = np.asarray(arr.shape.T)
    assert arr.shape.length == pytest.approx(0.5)
    assert np.allclose(T[:3, :3] @ [0, 0, 1], [0, 1, 0])
    assert np.allclose(T[:3, 3], [1.0, 2.0, 3.0])             # SWIFT draws the arrow from its base
    arr.update(np.zeros(3), np.array([0.0, 0.51, 0.0]))       # < 5 %: length kept
    assert arr.shape.length == pytest.approx(0.5)
    arr.update(np.zeros(3), np.array([0.0, 0.0, 1e-6]))       # tiny: hidden below the floor
    assert np.asarray(arr.shape.T)[2, 3] < HIDDEN_Z / 2


def test_trails_subset_of_sites():
    env = FakeEnv()
    tr = Trails([(1, 0, 0), (0, 1, 0), (0, 0, 1)], length=4, segments=1, sites=[2])
    tr.attach(env, np.zeros((3, 3)))
    assert len(env.shapes) == 1 and env.shapes[0].color[2] == pytest.approx(1.0)
    tr.update(np.array([[1, 0, 0], [2, 0, 0], [3, 0, 0]], float))
    assert np.asarray(tr.lines[0][0].points)[0, 0] == 3
