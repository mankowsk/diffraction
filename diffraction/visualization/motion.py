"""Time-dependent scene elements for SWIFT animations: trails, vector arrows, side panel.

SWIFT re-renders a shape when its geometry changes (``shape_update``); pose changes are cheap.

* :class:`Trails`: fading path lines behind moving points (one ``sg.Polyline`` per age bin
  and point; the points of each line are updated every frame).
* :class:`VectorArrow`: an arrow from a fixed or moving origin whose direction *and length*
  follow a vector time series (pose update every frame, geometry update only when the
  length changes by more than a tolerance).
* :class:`NotebookPanel`: the SWIFT viewer as an ``ipywidgets`` element next to other
  widgets (e.g. a plotly ``FigureWidget``), so plots can be updated in the same loop.

All positions are in SWIFT scene coordinates (Å * ``vis.scale`` + ``vis.offset`` for a
:class:`~diffraction.visualization.crystal_visualization.CrystalVisualization`).
"""

from __future__ import annotations

import numpy as np

#: Points of hidden shapes (below SWIFT's floor at z = 0)
HIDDEN_Z = -10.0


def _require_sg():
    try:
        import spatialgeometry as sg
    except ImportError as e:  # pragma: no cover
        from diffraction.visualization.scene import VisualizationError

        raise VisualizationError("spatialgeometry not installed (pip install -e '.[visualization]')") from e
    return sg


def _rgba(color, alpha=None) -> list[float]:
    c = [float(x) for x in color]
    if len(c) == 3:
        c.append(1.0)
    if alpha is not None:
        c[3] = float(alpha)
    return c


def _rotation_z_to(direction: np.ndarray) -> np.ndarray:
    """Rotation matrix taking the local +z axis onto ``direction`` (unit vector)."""
    z = np.array([0.0, 0.0, 1.0])
    d = direction / np.linalg.norm(direction)
    v = np.cross(z, d)
    c = float(z @ d)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


class Trails:
    """Fading trails behind a set of moving points.

    Each point keeps its last ``length`` positions.  The history is split into
    ``segments`` age bins; every bin is one polyline whose opacity decreases with age.

    Args:
        colors: One RGB(A) color per point (list of tuples) or a single color for all
        length: Number of frames kept in the trail
        segments: Number of age bins (more bins = smoother fading, more updates per frame)
        linewidth: Line width in pixels (``radius=0`` polyline)
        fade: Opacity of the oldest bin (the newest bin is opaque)
        update_every: Re-send the geometry only every n-th frame (cheaper, coarser trails)
        sites: Indices of the points that get a trail (default: all).  Every trail line is
            re-created in the browser each frame (~1 ms), so fewer sites = higher frame rate.

    Use :meth:`attach` once (after the scene is launched) and :meth:`update` every frame;
    both take the positions of *all* points.
    """

    def __init__(self, colors, length: int = 40, segments: int = 3, linewidth: float = 2.0,
                 fade: float = 0.15, update_every: int = 1, sites=None) -> None:
        self.colors = colors
        self.sites = None if sites is None else np.asarray(sites, dtype=int)
        self.length = int(length)
        self.segments = max(1, int(segments))
        self.linewidth = float(linewidth)
        self.fade = float(fade)
        self.update_every = max(1, int(update_every))
        self.lines: list[list[object]] = []
        self._history: np.ndarray | None = None
        self._frame = 0

    def attach(self, env, start: np.ndarray) -> None:
        """Create the polylines in ``env``; ``start`` = (n_points, 3) initial positions."""
        sg = _require_sg()
        start = np.atleast_2d(np.asarray(start, dtype=float))
        colors = self.colors if np.ndim(self.colors) == 2 else [self.colors] * len(start)
        if self.sites is not None:
            start = start[self.sites]
            colors = [colors[i] for i in self.sites]
        n = len(start)
        self._history = np.repeat(start[None], self.length, axis=0)
        alphas = np.linspace(1.0, self.fade, self.segments)
        self.lines = []
        for i in range(n):
            row = []
            for k in range(self.segments):
                line = sg.Polyline(np.repeat(start[i][None], 2, axis=0).T, radius=0.0,
                                   linewidth=self.linewidth, color=_rgba(colors[i], alphas[k]))
                env.add_shape(line)
                row.append(line)
            self.lines.append(row)

    def update(self, positions: np.ndarray) -> None:
        """Append the current positions (n_points, 3) and update the lines."""
        if self._history is None:
            raise RuntimeError("Trails.attach() must be called first")
        positions = np.atleast_2d(np.asarray(positions, dtype=float))
        if self.sites is not None:
            positions = positions[self.sites]
        self._history = np.roll(self._history, 1, axis=0)
        self._history[0] = positions
        self._frame += 1
        if self._frame % self.update_every:
            return
        bounds = np.linspace(0, self.length - 1, self.segments + 1).round().astype(int)
        for i, row in enumerate(self.lines):
            for k, line in enumerate(row):
                pts = self._history[bounds[k]:bounds[k + 1] + 1, i]
                line.points = (pts if len(pts) > 1 else np.repeat(pts, 2, axis=0)).T  # 3 x N

    def reset(self, positions: np.ndarray) -> None:
        """Collapse all trails onto ``positions`` (e.g. when restarting an animation)."""
        pos = np.atleast_2d(np.asarray(positions, dtype=float))
        self._history = np.repeat((pos if self.sites is None else pos[self.sites])[None], self.length, axis=0)
        self.update(positions)


class VectorArrow:
    """Arrow whose origin, direction and length follow a vector time series.

    Args:
        color: RGB(A) color
        radius: Shaft radius in scene units (0 = line arrow)
        head_length: Cone length as a fraction of the arrow length (0-1)
        head_radius: Cone radius as a fraction of the head length
        min_length: Below this length the arrow is hidden
        tolerance: Relative length change that triggers a geometry update (lengths are
            quantised to limit re-rendering; the direction is always exact)
        fixed_head: If True, the head length is kept constant in scene units
            (``head_length`` * the first non-zero length), so short arrows keep a visible head
    """

    def __init__(self, color=(1.0, 0.8, 0.0, 1.0), radius: float = 0.01, head_length: float = 0.25,
                 head_radius: float = 0.6, min_length: float = 1e-3, tolerance: float = 0.02) -> None:
        self.color = _rgba(color)
        self.radius = float(radius)
        self.head_length = float(head_length)
        self.head_radius = float(head_radius)
        self.min_length = float(min_length)
        self.tolerance = float(tolerance)
        self.shape = None
        self._length = None

    def attach(self, env) -> None:
        sg = _require_sg()
        self.shape = sg.Arrow(1.0, radius=self.radius, head_length=self.head_length,
                              head_radius=self.head_radius, color=self.color)
        self._length = 1.0
        self.shape.T = self._pose(np.array([0.0, 0.0, HIDDEN_Z]), np.array([0.0, 0.0, 1.0]), 1.0)
        env.add_shape(self.shape)

    @staticmethod
    def _pose(origin: np.ndarray, direction: np.ndarray, length: float) -> np.ndarray:
        """Pose of the arrow: SWIFT draws ``sg.Arrow`` from its local origin along +z."""
        T = np.eye(4)
        T[:3, :3] = _rotation_z_to(direction)
        T[:3, 3] = origin
        return T

    def update(self, origin: np.ndarray, vector: np.ndarray) -> None:
        """Place the arrow at ``origin`` pointing along ``vector`` (scene units, length = |vector|)."""
        if self.shape is None:
            raise RuntimeError("VectorArrow.attach() must be called first")
        vector = np.asarray(vector, dtype=float)
        length = float(np.linalg.norm(vector))
        if length < self.min_length:
            self.shape.T = self._pose(np.array([0.0, 0.0, HIDDEN_Z]), np.array([0.0, 0.0, 1.0]),
                                      self._length)
            return
        if abs(length - self._length) > self.tolerance * max(self._length, self.min_length):
            self.shape.length = length
            self._length = length
        self.shape.T = self._pose(np.asarray(origin, dtype=float), vector, self._length)


class NotebookPanel:
    """SWIFT viewer embedded as an ipywidgets element next to other widgets.

    SWIFT opens its viewer through Python's ``webbrowser`` module; this class registers a
    controller that, instead of opening a browser tab, puts an ``<iframe>`` with the viewer
    into an ``ipywidgets.HBox`` together with ``widgets`` (e.g. a plotly ``FigureWidget``).
    Display :attr:`box` *before* launching SWIFT (the viewer must connect during launch).

    Example:
        >>> import plotly.graph_objects as go
        >>> fig = go.FigureWidget(...)
        >>> panel = NotebookPanel([fig], width=600, height=450)
        >>> display(panel.box)
        >>> vis.show(browser=panel.browser)   # not notebook=True: the panel shows the viewer
    """

    _counter = 0

    def __init__(self, widgets=(), width: int = 600, height: int = 450, vertical: bool = False) -> None:
        import webbrowser

        import ipywidgets as ipw

        self.width, self.height = int(width), int(height)
        self.viewer = ipw.HTML(value=f"<div style='width:{self.width}px;height:{self.height}px'>"
                                     "starting SWIFT ...</div>")
        Box = ipw.VBox if vertical else ipw.HBox
        self.box = Box([self.viewer, *widgets])
        NotebookPanel._counter += 1
        self.browser = f"diffraction-panel-{NotebookPanel._counter}"
        webbrowser.register(self.browser, None, self)
        self.url = None

    # webbrowser controller interface
    def open(self, url, new=0, autoraise=True):
        self.url = url
        self.viewer.value = (f"<iframe src='{url}' width='{self.width}' height='{self.height}' "
                             "style='border:none'></iframe>")
        return True

    def open_new(self, url):
        return self.open(url)

    def open_new_tab(self, url):
        return self.open(url)
