"""Shared SWIFT session handling: launching (incl. headless), snapshots and closing."""

from pathlib import Path

import numpy as np


def lighting_preset(name: str) -> list | None:
    """Light rig for ``swift.Swift.launch(lights=...)``.

    ``"classic"``: the soft, evenly lit look of the old SWIFT fork (white hemisphere light plus two
    weak directional lights; intensities scaled by pi for current three.js light units).
    ``"bright"``: similar with a key and a fill light for more shading.
    ``"swift"``: SWIFT's own default rig (None; strong key light, dark back sides).
    """
    if name == "swift":
        return None
    from math import pi

    from swift import AmbientLight, DirectionalLight, HemisphereLight

    if name == "classic":
        return [
            HemisphereLight(sky_color=(1.0, 1.0, 1.0), ground_color=(0x11 / 255, 0x11 / 255, 0x22 / 255), intensity=pi),
            DirectionalLight(intensity=0.2 * pi, position=(10, 10, 10), cast_shadow=False),
            DirectionalLight(intensity=0.2 * pi, position=(-10, -10, 10), cast_shadow=False),
        ]
    if name == "bright":
        return [
            HemisphereLight(sky_color=(1.0, 1.0, 1.0), ground_color=(0.35, 0.35, 0.4), intensity=2.0),
            AmbientLight(intensity=0.6),
            DirectionalLight(intensity=1.2, position=(1, -1, 1), cast_shadow=False),
            DirectionalLight(intensity=0.6, position=(-1, 1, 0.5), cast_shadow=False),
        ]
    raise ValueError("lighting must be 'classic', 'bright' or 'swift'")


class VisualizationError(Exception):
    """Base exception for visualization-related errors."""

    pass


class SwiftScene:
    """Base class for visualizations rendered in a SWIFT environment.

    Attributes:
        env: SWIFT environment instance (None until launched)
    """

    #: Point the camera looks at in :meth:`snapshot` if ``look_at`` is not given
    default_look_at = np.zeros(3)

    def __init__(self) -> None:
        self.env = None
        self._headless = None

    def _launch(self, notebook: bool = False, browser: str | None = None, ground: str = "dark",
                lighting: str = "bright", **launch_kwargs) -> None:
        """Start a SWIFT environment.

        Args:
            notebook: Show the viewer in the notebook cell output (SWIFT ``launch(notebook=True)``)
            browser: Browser name for SWIFT's ``webbrowser`` (default: system browser);
                ``"headless"`` renders in a headless Chrome without a window (requires
                Playwright; use :meth:`snapshot`), ``NotebookPanel(...).browser`` embeds the
                viewer next to other widgets.  Not combined with ``notebook=True``.
            ground: ``"dark"`` (SWIFT default), ``"light"`` (white ground texture) or ``"none"``
                (no ground plane; the background stays SWIFT's fixed grey)
            lighting: ``"bright"`` (default), ``"classic"`` (evenly lit like the old SWIFT fork) or
                ``"swift"`` (SWIFT's default rig); see :func:`lighting_preset`.  A ``lights=[...]``
                keyword (list of ``swift`` light objects) overrides it.
            **launch_kwargs: Further arguments for ``swift.Swift.launch`` (e.g. ``lights``,
                ``ground_opacity``, ``width``/``height`` for the notebook frame)
        """
        try:
            import swift
        except ImportError:
            raise VisualizationError(
                "SWIFT not installed. Install with:\n"
                "  pip install 'swift-sim[nb]>=2.2' 'roboticstoolbox-python>=1.5'"
            )

        if browser == "headless":
            import webbrowser
            from diffraction.visualization.headless import HeadlessBrowser

            self._headless = HeadlessBrowser()
            webbrowser.register("diffraction-headless", None, self._headless)
            browser = "diffraction-headless"
        if ground == "light":
            launch_kwargs.setdefault("ground_pattern", str(Path(__file__).parent / "models" / "white.png"))
        elif ground == "none":
            launch_kwargs.setdefault("ground_opacity", 0.0)
        elif ground != "dark":
            raise ValueError("ground must be 'dark', 'light' or 'none'")
        if "lights" not in launch_kwargs:
            lights = lighting_preset(lighting)
            if lights is not None:
                launch_kwargs["lights"] = lights
        self.env = swift.Swift()
        if notebook:
            self.env.launch(realtime=True, notebook=True, **launch_kwargs)
        else:
            self.env.launch(realtime=True, browser=browser, **launch_kwargs)

    def snapshot(
        self,
        path: str,
        position: np.ndarray | list[float] | None = None,
        look_at: np.ndarray | list[float] | None = None,
        wait: float = 0.5,
    ) -> str:
        """Save a PNG of the scene rendered in headless mode (``show(browser="headless")``).

        Args:
            path: Output file path
            position: Camera position [x, y, z] in scene coordinates (optional)
            look_at: Point [x, y, z] the camera looks at (optional, used with ``position``)
            wait: Time in seconds to let the scene render before capturing (default 0.5)

        Returns:
            str: The output file path

        Raises:
            RuntimeError: If the visualization was not started in headless mode. In a
                browser session use ``env.screenshot()`` (saved to the Downloads folder).
        """
        if self._headless is None:
            raise RuntimeError(
                "snapshot() requires headless mode: call show(browser='headless'). "
                "In a browser session use vis.env.screenshot() instead."
            )
        if position is not None:
            self.env.set_camera_pose(position, look_at if look_at is not None else self.default_look_at)
        self.env.step(0)
        return str(self._headless.screenshot(path, wait=wait))

    def close(self) -> None:
        """Close the SWIFT session and, in headless mode, the headless browser."""
        if self.env is not None:
            self.env.close()
            self.env = None
        if self._headless is not None:
            self._headless.close()
            self._headless = None
