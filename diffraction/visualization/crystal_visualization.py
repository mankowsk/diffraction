"""Interactive 3D visualization for crystal structures and phonon modes.

This module provides tools for visualizing crystal unit cells, atomic positions,
and phonon mode animations using SWIFT and the Robotics Toolbox.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence

import numpy as np

from diffraction.visualization.scene import SwiftScene, VisualizationError

if TYPE_CHECKING:
    from diffraction.core.crystal import Crystal
    from diffraction.visualization.motion import Trails, VectorArrow


class CrystalVisualization(SwiftScene):
    """Interactive 3D visualization of crystal structures.

    This class provides tools for visualizing unit cells, atomic positions,
    and animating phonon modes using SWIFT (Swift Interactive Framework for
    Visualization and Tools) and the Robotics Toolbox Python.

    Attributes:
        crystal: The Crystal object to visualize
        multiplicity: List of atom multiplicities per unique site
        site_index: Maps each atom identifier to the index of its lattice site; periodic
            images of a site on the cell boundary share the same index
        atoms: Dictionary mapping atom identifiers to Robot objects
        handles: SWIFT ``AssemblyHandle`` of each atom (owns its live joint state ``q``)
        planes: Dictionary mapping plane indices to Robot objects
        scale: Scaling factor for visualization (default 0.1)
        env: SWIFT environment instance

    Example:
        >>> from diffraction import Crystal
        >>> from diffraction.visualization import CrystalVisualization
        >>> crystal = Crystal.from_cif("SrTiO3", "data/SrTiO3.cif")
        >>> vis = CrystalVisualization(crystal)
        >>> vis.create_atoms()
        >>> vis.show()
    """

    # Color mapping for common elements (RGBA format)
    COLORS: dict[str, tuple[float, float, float, float]] = {
        "O": (1.0, 0.0, 0.0, 1.0),
        "Sr": (1.0, 0.64, 0.0, 1.0),
        "Ti": (0.2, 0.2, 1.0, 1.0),
        "Li": (0.55, 0.85, 0.35, 1.0),
        "Nb": (0.30, 0.55, 0.85, 1.0),
    }

    def __init__(self, crystal: "Crystal", scale: float = 0.1, offset: np.ndarray | None = None) -> None:
        """Initialize the CrystalVisualization with a Crystal object.

        Args:
            crystal: The Crystal instance to visualize. Must have xucalc set.
            scale: Scaling factor for atomic radii and positions (default 0.1).
            offset: Offset vector [x, y, z] applied to all atom positions (default [0, 0, 0.1]).

        Raises:
            VisualizationError: If the crystal's xucalc attribute is None.
        """
        super().__init__()
        self.crystal = crystal
        self.multiplicity: list[int] = []
        self.atoms: dict[str, object] = {}
        self.handles: dict[str, object] = {}
        self.site_index: dict[str, int] = {}
        self.planes: dict[int, object] = {}
        self._plane_handles: dict[int, object] = {}
        self.scale = scale
        self.offset = offset if offset is not None else np.array([0.0, 0.0, 0.1])
        self.default_look_at = self.offset

        if self.crystal.xucalc is None:
            raise VisualizationError(
                "CrystalVisualization requires a Crystal with xucalc set. "
                "Load the crystal from a CIF file using Crystal.from_cif()."
            )

    def create_atoms(self) -> None:
        """Create sphere representations for all atoms in the unit cell.

        This method iterates through the lattice sites of the crystal,
        creates sphere representations for each atom at their periodic
        positions within and around the unit cell, and stores them in
        the ``atoms`` dictionary.

        The method handles multiplicity by creating copies of atoms that
        appear multiple times due to symmetry operations. Each atom is
        assigned a unique identifier based on its element type and index.

        Raises:
            VisualizationError: If SWIFT or Robotics Toolbox cannot be imported.
            RuntimeError: If the crystal structure has no lattice sites.
        """
        try:
            import swift
            import roboticstoolbox as rtb
        except ImportError as e:
            raise VisualizationError(
                "Visualization dependencies not found. Install with:\n"
                "  pip install 'swift-sim[nb]>=2.2' 'roboticstoolbox-python>=1.5'"
            ) from e

        multiplicity = []
        element_count: dict[str, int] = {}

        lattice_sites = list(self.crystal.xucalc.lattice.base())

        if not lattice_sites:
            raise RuntimeError(
                f"No lattice sites found in crystal '{self.crystal.name}'. "
                "Ensure the CIF file contains valid atomic positions."
            )

        for site, (a, pos, occ, _) in enumerate(lattice_sites):
            # Number the sites per element, e.g. O1, O2, ...
            element_count[a.name] = element_count.get(a.name, 0) + 1
            num = element_count[a.name]

            mult = 0
            for i in range(-1, 2):
                for j in range(-1, 2):
                    for k in range(-1, 2):
                        atpos = np.array(pos) + np.array([i, j, k])
                        if all(0 <= val <= 1 for val in np.round(atpos, 2)):
                            vecpos = (
                                atpos[0] * self.crystal.xucalc.a1
                                + atpos[1] * self.crystal.xucalc.a2
                                + atpos[2] * self.crystal.xucalc.a3
                            )

                            atom_id = f"{a.name}{num}_{mult}"
                            #print(f"{atom_id} {np.round(np.array(vecpos), 2)}")
                            mult +=1
                            atom_color = self._atom_color(a)

                            # Apply scaling and offset to position
                            pos_scaled = np.array(vecpos) * self.scale + self.offset

                            sphere = self._create_atom(
                                name=atom_id,
                                position=pos_scaled,
                                color=atom_color,
                                radius=a.radius * self.scale / 3 if hasattr(a, "radius") else None,
                            )
                            self.atoms[atom_id] = sphere
                            self.site_index[atom_id] = site

                            multiplicity.append(mult)

        self.multiplicity = multiplicity

    def _create_atom(
        self,
        name: str = "atom",
        position: np.ndarray | list[float] = [0.0, 0.0, 0.0],
        color: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0),
        radius: float | None = None,
    ) -> object:
        """Create a Robot object representing an atom using visual_primitives.sphere().

        Args:
            name: Identifier for the atom
            position: Initial (equilibrium) position as [x, y, z] coordinates
            color: RGBA color tuple (values 0-1)
            radius: Radius of the atomic sphere

        Returns:
            Robot object configured with the specified properties.
            The equilibrium position is stored in atom.q0 for animation purposes.
        """
        # Import visual primitives for sphere creation
        from diffraction.visualization.visual_primitives import sphere as create_sphere

        # Determine atom radius - use default if not provided
        atom_radius = 0.15 if radius is None else radius

        # Create sphere using visual_primitives.sphere()
        atom = create_sphere(name=name, radius=atom_radius, color=color)

        # Set position (q for Sphere is [x, y, z])
        pos_array = np.array(position)
        atom.q = pos_array.copy()
        atom.q0 = pos_array.copy()  # Store equilibrium position for animation

        return atom

    def add_atoms(self) -> None:
        """Add all atoms to the SWIFT environment.

        This method adds all previously created atom objects from ``self.atoms``
        into the visualization scene.

        Raises:
            VisualizationError: If SWIFT cannot be imported or initialized.
            RuntimeError: If show() has not been called to initialize the environment.
        """
        if self.env is None:
            raise RuntimeError(
                "SWIFT environment not initialized. Call show() before add_atoms()."
            )

        for atom_id, atom in self.atoms.items():
            self.handles[atom_id] = self.env.add_robot(atom)

    def _set_q(self, atom_id: str, q: np.ndarray) -> None:
        """Set the joint state of an atom through its SWIFT handle."""
        self.handles[atom_id].q = q

    def _atom_color(self, atom) -> tuple[float, float, float, float]:
        """RGBA color of an xrayutilities atom (``COLORS`` by element, else ``atom.color``, else white)."""
        if atom.name in self.COLORS:
            return self.COLORS[atom.name]
        return getattr(atom, "color", (1.0, 1.0, 1.0, 1.0))

    def site_colors(self) -> list[tuple[float, float, float, float]]:
        """One RGBA color per lattice site (order of ``crystal.xucalc.lattice.base()``)."""
        return [self._atom_color(site[0]) for site in self.crystal.xucalc.lattice.base()]

    def _make_trails(self, trails: "Trails | bool | int | None") -> "Trails | None":
        """``None``/``False``: no trails; ``Trails``: as is; ``True``: default trails with the
        atom colors (last 40 frames); ``int``: same, keeping the last ``trails`` frames."""
        if trails is None or trails is False:
            return None
        if isinstance(trails, (bool, int, np.integer)):
            from diffraction.visualization.motion import Trails

            length = 40 if trails is True else int(trails)
            return Trails(self.site_colors(), length=length, segments=1, linewidth=3)
        return trails

    @property
    def n_sites(self) -> int:
        """Number of lattice sites (periodic images share a site)."""
        return len(set(self.site_index.values()))

    def site_positions(self, displacement: np.ndarray | None = None, exaggeration: float = 1.0) -> np.ndarray:
        """Scene positions (n_sites, 3) of one representative sphere per lattice site.

        Args:
            displacement: Optional Cartesian displacements in Å (n_sites, 3)
            exaggeration: Extra factor applied to the displacements
        """
        pos = np.zeros((self.n_sites, 3))
        for atom_id, atom in self.atoms.items():
            site = self.site_index[atom_id]
            if atom_id.endswith("_0"):
                pos[site] = atom.q0
        if displacement is not None:
            pos = pos + np.asarray(displacement) * self.scale * exaggeration
        return pos

    def reduced_to_cartesian(self, u_reduced: np.ndarray) -> np.ndarray:
        """Convert displacements in reduced coordinates (..., 3) to the Cartesian frame of the
        scene (xrayutilities ``a1, a2, a3``, Å)."""
        A = np.array([self.crystal.xucalc.a1, self.crystal.xucalc.a2, self.crystal.xucalc.a3], dtype=float)
        return np.asarray(u_reduced) @ A

    def show(self, notebook: bool = False, browser: str | None = None, **launch_kwargs) -> None:
        """Display the crystal structure in a SWIFT visualization window.

        This method initializes the SWIFT environment (if not already created),
        adds all atom objects to the scene, and launches the interactive viewer.

        The visualization window allows rotation, zooming, and panning of the
        3D crystal structure.

        Args:
            notebook, browser, **launch_kwargs: As in :meth:`SwiftScene._launch`
                (``notebook=True``: viewer in the cell output; ``browser="headless"`` for
                snapshots; ``ground="light"`` for a light ground plane)

        Raises:
            VisualizationError: If SWIFT cannot be imported or initialized.
        """
        if self.env is not None:
            self.env.reset()
        else:
            self._launch(notebook=notebook, browser=browser, **launch_kwargs)

        self.add_atoms()

    def animate(
        self,
        vectors: list[np.ndarray],
        amplitudes: list[np.ndarray],
        dt: float = 0.05,
        scale: float = 1.0,
        trails: "Trails | bool | int | None" = None,
    ) -> None:
        """Animate atomic displacements along specified vectors.

        This method creates an animation of the crystal structure by applying
        time-varying displacements to each atom based on the provided vectors
        and amplitude profiles.

        Displacements are given per lattice site and applied to all periodic
        images of that site. They are scaled like the atomic positions
        (``self.scale``), so the animated geometry is true to scale.

        Args:
            vectors: List of Cartesian displacement vectors in Angstrom, one array per
                mode (shape: n_sites x 3)
            amplitudes: List of amplitude arrays over time (n_modes x n_timepoints)
            dt: Time step in seconds for the animation (default 0.05)
            scale: Additional exaggeration factor for the displacements (default 1.0)
            trails: Fading lines along the last positions of every atom: ``True`` (last 40
                frames), an int (number of frames) or a
                :class:`~diffraction.visualization.motion.Trails` for full control
                (``segments``, ``fade``, ``sites``, ...)

        Raises:
            VisualizationError: If SWIFT environment is not initialized.
            ValueError: If vectors and amplitudes have incompatible shapes.

        Example:
            >>> # Animate along two phonon modes with sinusoidal amplitudes
            >>> n = np.linspace(0, 20*np.pi, 500)
            >>> amplitudes = 0.5 * np.array([np.sin(n), np.cos(n)])
            >>> vis.animate(vectors=[vector_x, vector_y], amplitudes=amplitudes, dt=0.01)
        """

        # Make sure that the input has the correct dimension
        if len(np.shape(amplitudes)) == 1:
            amplitudes = [amplitudes]
        if len(np.shape(vectors)) == 2:
            vectors = [vectors]

        if self.env is None:
            raise VisualizationError(
                "SWIFT environment not initialized. Call show() before animate()."
            )

        n_sites = len(set(self.site_index.values()))
        if np.shape(vectors)[1] != n_sites:
            raise ValueError(
                f"Displacement vectors have {np.shape(vectors)[1]} atoms, "
                f"but the visualization has {n_sites} lattice sites."
            )

        # Total displacement per frame: weighted sum of all mode vectors (n_frames, n_sites, 3)
        U = np.einsum("mt,msc->tsc", np.asarray(amplitudes, dtype=float), np.asarray(vectors, dtype=float))
        self.animate_displacements(U, dt=dt, exaggeration=scale, trails=trails, label=False)

    def animate_displacements(
        self,
        displacements: np.ndarray,
        t: np.ndarray | None = None,
        frame: str = "cartesian",
        dt: float = 0.04,
        exaggeration: float = 1.0,
        trails: "Trails | bool | int | None" = None,
        arrows: Sequence[tuple["VectorArrow", Callable[[int], tuple[np.ndarray, np.ndarray]]]] = (),
        label: bool | str = True,
        callback: Callable[[int], None] | None = None,
        repeat: int = 1,
    ) -> None:
        """Animate arbitrary per-site displacements u_n(t), e.g. measured trajectories.

        Args:
            displacements: Array (n_frames, n_sites, 3) in Å, site order of
                ``crystal.xucalc.lattice.base()`` (same as the phonon vectors)
            t: Time axis (n_frames,) shown in the label (e.g. ps); default: frame index
            frame: ``"cartesian"`` (scene/xrayutilities Cartesian frame) or ``"reduced"``
                (fractions of a1, a2, a3; converted with :meth:`reduced_to_cartesian`)
            dt: Real time per frame in seconds (SWIFT runs in real time)
            exaggeration: Extra factor for the displacements (positions stay true to scale)
            trails: Optional :class:`~diffraction.visualization.motion.Trails` (one per site;
                attached here if not attached yet); ``True`` / int = default trails with the
                atom colors over the last 40 / n frames
            arrows: Sequence of ``(VectorArrow, f)`` with ``f(i) -> (origin, vector)`` in scene
                coordinates for frame i (attached here if needed)
            label: Show the time in a SWIFT side-panel label (str: format, e.g. ``"t = {:.3f} ps"``)
            callback: Called as ``callback(i)`` after each frame (e.g. to move a plot cursor)
            repeat: Number of loops through the frames

        """
        if self.env is None:
            raise VisualizationError("SWIFT environment not initialized. Call show() first.")
        U = np.asarray(displacements, dtype=float)
        if frame == "reduced":
            U = self.reduced_to_cartesian(U)
        elif frame != "cartesian":
            raise ValueError("frame must be 'cartesian' or 'reduced'")
        if U.ndim != 3 or U.shape[1:] != (self.n_sites, 3):
            raise ValueError(f"displacements must have shape (n_frames, {self.n_sites}, 3), got {U.shape}")
        if t is None:
            t = np.arange(len(U))

        trails = self._make_trails(trails)
        if trails is not None and trails._history is None:
            trails.attach(self.env, self.site_positions(U[0], exaggeration))
        for arrow, _ in arrows:
            if arrow.shape is None:
                arrow.attach(self.env)
        lab = None
        if label:
            import swift

            fmt = label if isinstance(label, str) else "t = {:.3f}"
            lab = getattr(self, "_time_label", None)
            if lab is None:  # one label per scene, reused by later animations
                lab = swift.Label(fmt.format(t[0]))
                self.env.add_ui(lab)
                self._time_label = lab

        for _ in range(int(repeat)):
            if trails is not None:
                trails.reset(self.site_positions(U[0], exaggeration))
            for i, u in enumerate(U):
                for atom_id, atom in self.atoms.items():
                    self._set_q(atom_id, atom.q0 + u[self.site_index[atom_id]] * self.scale * exaggeration)
                if trails is not None:
                    trails.update(self.site_positions(u, exaggeration))
                for arrow, f in arrows:
                    arrow.update(*f(i))
                if lab is not None:
                    lab.label = fmt.format(t[i])
                self.env.step(dt=dt)
                if callback is not None:
                    callback(i)

    def add_white_planes(self, distance: float = 0.0) -> None:
        """Add white reference planes to the visualization scene.

        This method adds three orthogonal planes (xy, xz, yz) positioned at
        specified distances from the origin for spatial reference.

        Args:
            distance: Distance of planes from origin in Angstroms (default 0.0).
                     Planes are placed at z=distance for xy-plane and y=distance
                     for xz-plane. The yz-plane remains at x=0.

        Raises:
            VisualizationError: If SWIFT environment or Robotics Toolbox not available.
            RuntimeError: If show() has not been called to initialize the environment.
        """
        if self.env is None:
            raise RuntimeError(
                "SWIFT environment not initialized. Call show() before add_white_planes()."
            )

        try:
            import roboticstoolbox as rtb
        except ImportError:
            raise VisualizationError(
                "Robotics Toolbox not installed."
            )

        plane_configs = [
            ("x", 0),  # yz-plane at x=distance
            ("y", 1),  # xz-plane at y=distance
            ("z", 2),  # xy-plane at z=distance
        ]

        for idx, (plane_name, axis) in enumerate(plane_configs):
            from roboticstoolbox.models.URDF.URDFRobot import URDF_file

            try:
                links, name, _ = URDF_file(Path(__file__).parent / "models" / f"plane_{plane_name}.urdf")
                plane = rtb.Robot(links, name=name)
            except Exception as e:
                raise VisualizationError(f"Failed to load plane_{plane_name}.urdf: {e}") from e

            self.planes[idx] = plane
            self._plane_handles[idx] = self.env.add_robot(plane)

        self.set_plane_distance(distance)

    def set_plane_distance(self, distance: float) -> None:
        """Set the position of reference planes.

        Args:
            distance: Distance from origin for x and y planes (z plane remains at 0).

        Raises:
            VisualizationError: If SWIFT environment is not initialized.
        """
        if self.env is None:
            raise VisualizationError(
                "SWIFT environment not initialized."
            )

        # Set positions for xy-plane (index 2) and xz-plane (index 1)
        for idx, plane in self.planes.items():
            if idx < 2:
                handle = self._plane_handles[idx]
                q = np.array(handle.q, dtype=float)
                q[idx] = distance
                handle.q = q

        self.env.step(0.05)

    def add_lattice_vectors(
        self,
        colors: dict[str, tuple[float, float, float, float]] | None = None,
        thickness: float = 0.012,
    ) -> None:
        """Add lattice vectors to the visualization scene.

        This method adds three arrow objects representing the unit cell lattice vectors
        a1, a2, and a3 originating from (0, 0, 0) and ending at their respective vector positions.

        Args:
            colors: Optional dict mapping 'a1', 'a2', 'a3' to RGBA color tuples.
                    Defaults to red for a1, green for a2, blue for a3.
            thickness: Shaft radius as a fraction of the shortest lattice vector
                    (default 0.012; the cone is 5x wider)

        Raises:
            VisualizationError: If SWIFT environment is not initialized.
            RuntimeError: If show() has not been called to initialize the environment.
        """
        if self.env is None:
            raise RuntimeError(
                "SWIFT environment not initialized. Call show() before add_lattice_vectors()."
            )

        try:
            import roboticstoolbox as rtb
        except ImportError as e:
            raise VisualizationError(
                "Visualization dependencies not found."
            ) from e

        # Import visual primitives for arrow creation
        from diffraction.visualization.visual_primitives import arrow as create_arrow

        # Default colors: red for a1, green for a2, blue for a3
        if colors is None:
            colors = {
                "a1": (1.0, 0.0, 0.0, 1.0),   # Red
                "a2": (0.0, 1.0, 0.0, 1.0),   # Green
                "a3": (0.0, 0.0, 1.0, 1.0),   # Blue
            }

        # Define lattice vectors with origin at (0, 0, 0) and end at a1, a2, a3
        lattice_vectors = [
            ("a1", self.crystal.xucalc.a1),
            ("a2", self.crystal.xucalc.a2),
            ("a3", self.crystal.xucalc.a3),
        ]

        # Same thickness for all arrows, set by the shortest lattice vector, so that
        # anisotropic cells (e.g. c >> a) don't get a disproportionately thick arrow
        min_length = min(np.linalg.norm(vec) for _, vec in lattice_vectors) * self.scale
        shaft_radius = max(0.0005, min_length * thickness)
        cone_scale = shaft_radius * 5.0  # Maintain ~5:1 ratio

        for vec_name, vec in lattice_vectors:
            # Scale the vector and apply offset to start position
            vec_scaled = np.array(vec) * self.scale
            start_pos = self.offset.copy()
            end_pos = self.offset + vec_scaled

            # Calculate length and direction angles (spherical coordinates)
            length = np.linalg.norm(vec_scaled)

            if length < 1e-10:
                continue  # Skip zero-length vectors

            # phi = azimuth angle about z-axis (from x-axis in xy-plane)
            phi = np.arctan2(vec_scaled[1], vec_scaled[0])

            # theta = polar angle from +z axis
            theta = np.arccos(np.clip(vec_scaled[2] / length, -1.0, 1.0))

            vec_arrow = create_arrow(
                name=f"lattice_{vec_name}",
                length=length,
                shaft_radius=shaft_radius,
                cone_scale=cone_scale,
                color=colors[vec_name],
            )

            # Set q to position arrow at start_pos with correct orientation:
            # [x, y, z, phi, theta] = [start_x, start_y, start_z, azimuth, polar_angle]
            vec_arrow.q = np.array([start_pos[0], start_pos[1], start_pos[2], phi, theta])

            self.env.add_robot(vec_arrow)
