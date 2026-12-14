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


def test_make_trails_shorthands(sample_crystal):
    from diffraction.visualization.crystal_visualization import CrystalVisualization

    vis = CrystalVisualization(sample_crystal)
    n = len(list(sample_crystal.xucalc.lattice.base()))
    assert len(vis.site_colors()) == n
    assert vis._make_trails(None) is None and vis._make_trails(False) is None
    tr = vis._make_trails(True)
    assert isinstance(tr, Trails) and tr.length == 40 and tr.colors == vis.site_colors()
    assert vis._make_trails(25).length == 25
    custom = Trails([(1, 0, 0)] * n, length=7)
    assert vis._make_trails(custom) is custom


def test_animate_delegates_with_trails(sample_crystal, monkeypatch):
    from diffraction.visualization.crystal_visualization import CrystalVisualization

    vis = CrystalVisualization(sample_crystal)
    vis.env = object()
    vis.site_index = {"A_0": 0, "B_0": 1, "B_1": 1}
    calls = {}
    monkeypatch.setattr(vis, "animate_displacements", lambda U, **kw: calls.update(U=U, **kw))
    v1, v2 = np.array([[1, 0, 0], [0, 1, 0]], float), np.array([[0, 0, 1], [1, 1, 0]], float)
    amps = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, -1.0]])
    vis.animate([v1, v2], amps, dt=0.01, scale=3, trails=True)
    expected = np.array([a * v1 + b * v2 for a, b in amps.T])
    assert np.allclose(calls["U"], expected)
    assert calls["trails"] is True and calls["exaggeration"] == 3 and calls["label"] is False
    vis.animate(v1, amps[0])                                   # single mode, 1-D amplitudes
    assert calls["U"].shape == (3, 2, 3) and calls["trails"] is None
