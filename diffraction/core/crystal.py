"""Crystal class for X-ray diffraction calculations."""

from typing import Any

import numpy as np
import pandas as pd
from diffcalc.hkl.calc import HklCalculation
from diffcalc.hkl.constraints import Constraints
from diffcalc.hkl.geometry import Position
from diffcalc.ub import calc as dccalc
import warnings

import xrayutilities as xu

from diffraction.core.frames import convert

#: |F(hkl)| / |F(000)| below which a reflection counts as systematically absent
ABSENCE_THRESHOLD = 1e-8


class SystematicAbsenceWarning(UserWarning):
    """Angles were requested for a reflection with vanishing structure factor."""


class Crystal:
    """Crystal class for X-ray diffraction calculations.

    This is the main API for working with crystal structures, UB matrix
    calculations, diffractometer angles, and phonon modes.

    Attributes:
        name: Name of the crystal material
        unit_cell: Dictionary containing lattice parameters (a, b, c, alpha, beta, gamma)
        ubcalc: diffcalc HklCalculation object for UB matrix computations
        orientations: List of added crystal orientations
        reflections: List of added reflection measurements
        u_matrix: Computed U matrix (3x3 numpy array)
        ub_matrix: Computed UB matrix (3x3 numpy array)
        xucalc: xrayutilities Crystal object
        xu_lattice: xrayutilities SGLattice object
        xu_cif_path: Path to the source CIF file
        phonons: PhononsManager instance for managing phonon modes
        constraints: Diffractometer angle constraints

    Example:
        >>> from diffraction import Crystal
        >>> crystal = Crystal.from_cif("SrTiO3", "data/SrTiO3.cif")
        >>> angles = crystal.calc_angles(0, 0, 1, 8048.0)
    """

    def __init__(self, name: str, a=1, b=1, c=1, alpha=90, beta=90, gamma=90):
        """Initialize a Crystal object with unit cell parameters.

        Args:
            name: Name of the crystal material
            a: Lattice parameter a (Angstroms)
            b: Lattice parameter b (Angstroms)
            c: Lattice parameter c (Angstroms)
            alpha: Lattice angle alpha (degrees)
            beta: Lattice angle beta (degrees)
            gamma: Lattice angle gamma (degrees)
        """
        self.name = name
        self.unit_cell = {
            "name": name, "a": a, "b": b, "c": c,
            "alpha": alpha, "beta": beta, "gamma": gamma
        }
        self.ubcalc = dccalc.UBCalculation("you")
        self.ubcalc.set_lattice(**self.unit_cell)
        self.orientations: list[dict] = []
        self.surface_normal: dict | None = None
        self.space_group: str | None = None  # set by from_dft(cell="conventional")
        self.reflections: list[dict] = []
        self.u_matrix: np.ndarray | None = None
        self.ub_matrix: np.ndarray | None = None
        self.xucalc: xu.materials.Crystal | None = None
        self.xu_lattice: xu.materials.SGLattice | None = None
        self.xu_cif_path: str | None = None
        from diffraction.phonons import PhononsManager
        self.phonons = PhononsManager(self)
        self.constraints: dict[str, float | None] = {
            "mu": None, "eta": None, "chi": None, "phi": None,
            "delta": None, "gamma": None, "a_eq_b": None,
            "bin_eq_bout": None, "betain": None, "betaout": None,
            "qaz": None, "naz": None, "alpha": None, "beta": None,
            "bisect": None, "psi": None, "omega": None,
        }

    @classmethod
    def from_cif(cls, name: str, path_to_cif: str) -> "Crystal":
        """Create a Crystal from a CIF file.

        Args:
            name: Name identifier for the crystal
            path_to_cif: Path to the CIF file

        Returns:
            Crystal instance with unit cell parameters set from CIF data
        """
        xu_cif = xu.materials.cif.CIFFile(path_to_cif)
        xu_lattice = xu_cif.SGLattice()
        xucalc = xu.materials.Crystal(name, xu_lattice)
        unit_cell = {
            "name": name,
            "a": xucalc.a,
            "b": xucalc.b,
            "c": xucalc.c,
            "alpha": xucalc.alpha,
            "beta": xucalc.beta,
            "gamma": xucalc.gamma,
        }
        crystal = cls(**unit_cell)
        crystal.xucalc = xucalc
        crystal.xu_lattice = xu_lattice
        crystal.xu_cif_path = path_to_cif
        return crystal

    @classmethod
    def from_dft(
        cls,
        name: str,
        path: str,
        q_index: int | None = 0,
        bands: list[int] | None = None,
        cell: str = "dft",
        symprec: float = 1e-3,
        **import_kwargs: Any,
    ) -> "Crystal":
        """Create a Crystal (unit cell and phonon modes) from a DFT phonon file.

        Supported: phonopy ``band.yaml`` / ``qpoints.yaml`` / ``mesh.yaml`` written with
        eigenvectors. The structure becomes a P1 crystal with all atoms listed explicitly
        (B = 0, occupancy 1); ``save()`` writes it as CIF next to the JSON.

        Args:
            name: Name of the crystal
            path: Path to the DFT file
            q_index: q-point whose modes are imported (``None``: structure only)
            bands: Band indices to import (default: all)
            cell: ``"dft"`` (unit cell and atom order exactly as in the file) or
                ``"conventional"`` (standardized conventional cell via spglib, e.g. hexagonal
                for a rhombohedral primitive cell; Gamma-point modes are mapped onto it)
            symprec: Symmetry tolerance (Angstrom) for ``cell="conventional"``
            **import_kwargs: Passed to ``crystal.phonons.add_from_dft`` (``name_prefix``,
                ``position_tol``, ``transformation``, ``irreps``: phonopy irreps.yaml with the
                mode symmetry labels, by default ``irreps.yaml`` next to ``path`` if present)

        Returns:
            Crystal: Summary of the imported modes in ``crystal.phonons.last_import``;
            for ``cell="conventional"`` the space group is in ``crystal.space_group``
        """
        from diffraction.phonons.dft_importers import conventional_cell, p1_lattice, parse_phonopy_yaml

        if not str(path).lower().endswith((".yaml", ".yml")):
            raise NotImplementedError(f"Unsupported DFT file '{path}'; only phonopy YAML files are supported.")
        if cell not in ("dft", "conventional"):
            raise ValueError(f"cell must be 'dft' or 'conventional', got '{cell}'")

        data = parse_phonopy_yaml(path)
        lattice, species, positions = data["lattice"], data["species"], data["positions"]
        space_group = None
        if cell == "conventional":
            lattice, species, positions, space_group = conventional_cell(lattice, species, positions, symprec)

        xu_lattice = p1_lattice(lattice, species, positions)
        xucalc = xu.materials.Crystal(name, xu_lattice)
        crystal = cls(name, xucalc.a, xucalc.b, xucalc.c, xucalc.alpha, xucalc.beta, xucalc.gamma)
        crystal.xucalc = xucalc
        crystal.xu_lattice = xu_lattice
        crystal.space_group = space_group
        if q_index is not None:
            crystal.phonons.add_from_dft(path, q_index=q_index, bands=bands, **import_kwargs)
        return crystal

    def add_orientation(self, hkl: tuple[int, int, int], xyz: tuple[float, float, float], tag: str | None = None, frame: str = "swissfel") -> None:
        """Add a crystal orientation for UB matrix calculation.

        Args:
            hkl: Miller indices (h, k, l) of the reflection
            xyz: Lab direction of ``hkl`` with all diffractometer angles at zero
            tag: Optional identifier for the orientation
            frame: Lab frame of ``xyz`` (see :mod:`diffraction.core.frames`): ``"swissfel"``
                (default; x left looking downstream, y up, z along the beam), ``"diffcalc"``
                (x up, y along the beam, z left) or ``"swift"``
        """
        self.orientations.append({"hkl": hkl, "xyz": xyz, "tag": tag, "frame": frame})
        xyz_diffcalc = convert(xyz, frame, "diffcalc")
        self.ubcalc.add_orientation(hkl, tuple(float(v) for v in xyz_diffcalc), tag=tag)

    def set_surface_normal(self, vector: tuple[float, float, float], kind: str = "hkl", frame: str = "swissfel") -> None:
        """Set the sample surface normal used by diffcalc and the lab view.

        diffcalc uses it for the reference constraints ``alpha``/``beta``/``betain``/
        ``betaout``/``naz`` and :meth:`show_lab` draws the sample slab perpendicular to it.
        Without this call, diffcalc's default applies: the lab direction (0, 0, 1) of the
        diffcalc frame at zero angles (horizontal, pointing left looking downstream).

        Args:
            vector: Reciprocal-lattice vector (``kind="hkl"``, e.g. ``(0, 0, 1)`` for a
                c-cut sample) or lab direction at zero diffractometer angles (``kind="lab"``)
            kind: ``"hkl"`` (default) or ``"lab"``
            frame: Lab frame of ``vector`` for ``kind="lab"`` (default ``"swissfel"``)
        """
        if kind not in ("hkl", "lab"):
            raise ValueError(f"kind must be 'hkl' or 'lab', got '{kind}'")
        if kind == "hkl":
            n_ref = tuple(float(v) for v in vector)
        else:
            n_ref = tuple(float(v) for v in convert(vector, frame, "diffcalc"))
        self.ubcalc.surface = dccalc.ReferenceVector(n_ref, kind == "hkl")
        self.surface_normal = {"vector": [float(v) for v in vector], "kind": kind, "frame": frame}

    def add_reflection(self, hkl: tuple[int, int, int], position: Position, energy: float, tag: str | None = None) -> None:
        """Add a reflection measurement for UB matrix calculation.

        Args:
            hkl: Miller indices (h, k, l) of the reflection
            position: Position object containing diffractometer angles
            energy: X-ray energy in eV
            tag: Optional identifier for the reflection
        """
        self.reflections.append({"hkl": hkl, "position": position, "energy": energy, "tag": tag})
        self.ubcalc.add_reflection(hkl, position, energy, tag=tag)

    def set_constraints(self, **kwargs: float | None) -> None:
        """Set diffractometer angle constraints for calculations.

        Args:
            **kwargs: Constraint key-value pairs. Valid keys include:
                mu, eta, chi, phi, delta, gamma, a_eq_b, bin_eq_bout,
                betain, betaout, qaz, naz, alpha, beta, bisect, psi, omega
        """
        for k, v in kwargs.items():
            if k in self.constraints:
                self.constraints[k] = v

    def calc_ub(self, idx1: int = 0, idx2: int = 1) -> None:
        """Calculate UB matrix from two orientations or reflections.

        Args:
            idx1: Index of first orientation/reflection (default 0)
            idx2: Index of second orientation/reflection (default 1)
        """
        self.ubcalc.calc_ub(idx1 + 1, idx2 + 1)
        self.u_matrix = self.ubcalc.U
        self.ub_matrix = self.ubcalc.UB

    def fit_ub(self, indices: list[int] | None = None, refine_lattice: bool = False, refine_umatrix: bool = True) -> tuple[np.ndarray, dict]:
        """Refine UB matrix using reference reflections via least-squares fitting.

        Args:
            indices: List of reflection indices to use for refinement (default None)
            refine_lattice: Whether to refine lattice parameters (default False)
            refine_umatrix: Whether to refine U matrix (default True)

        Returns:
            tuple: (refined UB matrix, refined lattice parameters)
        """
        ub, lat = self.ubcalc.fit_ub(
            indices, refine_lattice=refine_lattice, refine_umatrix=refine_umatrix
        )
        self.u_matrix = self.ubcalc.U
        self.ub_matrix = self.ubcalc.UB
        return ub, lat

    def calc_angles(self, hkl: tuple[int, int, int], energy: float, pandas: bool = True) -> pd.DataFrame | list:
        """Calculate diffractometer angles for a given reflection.

        Warns with :class:`SystematicAbsenceWarning` if the reflection has a vanishing
        structure factor (e.g. forbidden by lattice centring), since angles are returned
        for any hkl.

        Args:
            hkl: Miller indices (h, k, l) of the reflection
            energy: X-ray energy in eV
            pandas: If True, return results as pandas DataFrame (default True)

        Returns:
            DataFrame (one row per solution: angles, virtual angles and ``F2`` = |F|^2,
            None without atomic positions) or the list of (Position, virtual angles)
            tuples from diffcalc with ``F2`` added to the virtual-angle dicts. ``F2`` is
            real so rows stay real; the complex F is ``calc_structure_factor(hkl, energy)``
        """
        constraints = Constraints({"nu" if k == "gamma" else k: v for k, v in self.constraints.items()})
        hklcalc = HklCalculation(self.ubcalc, constraints)
        lam = 12398.419843320025 / energy

        F = self.structure_factor_or_none(hkl, energy)
        F2 = None if F is None else float(abs(F) ** 2)
        if F is not None and self.is_systematically_absent(hkl, energy):
            warnings.warn(
                f"Reflection {tuple(hkl)} is systematically absent (|F| = 0, e.g. forbidden by "
                "lattice centring); it will not be observed.",
                SystematicAbsenceWarning,
                stacklevel=2,
            )
        result = hklcalc.get_position(*hkl, lam)
        if pandas:
            result = pd.concat(
                [
                    pd.DataFrame.from_dict(
                        {
                            **{
                                "gamma" if k == "nu" else k: v
                                for k, v in tres[0].asdict.items()
                            },
                            **tres[1],
                        },
                        orient="index",
                        columns=[f"sol. {n}"],
                    )
                    for n, tres in enumerate(result)
                ],
                axis=1,
            ).T
            result["F2"] = F2
        else:
            for _, virtual in result:
                virtual["F2"] = F2
        return result

    def structure_factor_or_none(self, hkl: tuple[int, int, int], energy: float) -> complex | None:
        """Structure factor F(hkl), or None if no atomic positions (CIF) are available."""
        if self.xucalc is None or self.xu_lattice is None:
            return None
        return complex(self.calc_structure_factor(tuple(hkl), energy))

    def is_systematically_absent(self, hkl: tuple[int, int, int], energy: float) -> bool | None:
        """True if |F(hkl)| vanishes (relative to |F(000)|); None without atomic positions."""
        F = self.structure_factor_or_none(hkl, energy)
        if F is None:
            return None
        F000 = abs(self.calc_structure_factor((0, 0, 0), energy))
        return abs(F) <= ABSENCE_THRESHOLD * F000

    def calc_lab_geometry(self, angles: Any, energy: float) -> Any:
        """Scattering geometry in the lab frame for a set of diffractometer angles.

        Args:
            angles: diffcalc ``Position``, dict of angles in degrees (``gamma`` or ``nu``),
                or one row of ``calc_angles(...)``, e.g. ``df.iloc[0]``
            energy: X-ray energy in eV

        Returns:
            LabGeometry: k_i, k_f, Q, rotated lattice, surface normal, ... in the diffcalc
            frame; use ``.in_frame("swissfel")`` for SwissFEL coordinates
        """
        from diffraction.core.lab_geometry import calc_lab_geometry

        return calc_lab_geometry(self, angles, energy)

    def calc_hkl(self, mu: float, delta: float, gamma: float, eta: float, chi: float, phi: float, energy: float, **kwargs: Any) -> tuple[int, int, int] | None:
        """Calculate Miller indices from measured diffractometer angles.

        Extra keyword arguments are ignored, so a solution of :meth:`calc_angles` can be
        passed directly: ``crystal.calc_hkl(**df.iloc[0].to_dict(), energy=energy)``.

        Args:
            mu: Mu angle in degrees
            delta: Delta angle in degrees
            gamma: Gamma (nu) angle in degrees
            eta: Eta angle in degrees
            chi: Chi angle in degrees
            phi: Phi angle in degrees
            energy: X-ray energy in eV
            **kwargs: Ignored (e.g. virtual angles and ``F2`` of a ``calc_angles`` row)

        Returns:
            tuple or None: Miller indices (h, k, l) or None if calculation fails
        """
        angs = [mu, delta, gamma, eta, chi, phi]
        pos = Position(*angs)
        lam = self.en2lam(energy)
        constraints = Constraints({"nu" if k == "gamma" else k: v for k, v in self.constraints.items()})
        hklcalc = HklCalculation(self.ubcalc, constraints)
        try:
            hkl = hklcalc.get_hkl(pos=pos, wavelength=lam)
        except Exception as e:
            print(str(e))
            return None
        return hkl

    def add_phonon(self, name: str, vectors: np.ndarray | list[list[float]], **kwargs: Any) -> None:
        """Add a phonon mode for structure factor calculations.

        Convenience wrapper around :meth:`PhononsManager.add_mode`.

        Args:
            name: Identifier for the phonon mode
            vectors: Array of vectors (shape: n_atoms x 3)
            **kwargs: Passed to ``PhononsManager.add_mode`` (``coords``, ``kind``,
                ``frame_lattice``, ``masses``, ``atom_names``, ``frequency``, ``q``, ``check``)

        Raises:
            ValueError: If vectors shape doesn't match number of atoms in crystal
        """
        self.phonons.add_mode(name, vectors, **kwargs)

    def delete_phonon(self, name: str) -> None:
        """Remove a phonon mode from the crystal.

        Args:
            name: Identifier of the phonon mode to remove
        """
        self.phonons.delete_mode(name)

    def _scattering_factors(self, qnorm: float | np.ndarray, energy: float, occupancy: bool, debye_waller: bool) -> list[tuple[complex | np.ndarray, np.ndarray]]:
        """Effective scattering factor and reduced position of every atom in the cell.

        The effective factor is f(|Q|, E), optionally multiplied by the site occupancy
        and the Debye-Waller factor exp(-B |Q|^2 / (4 pi)^2) (same convention as
        xrayutilities, B in Angstrom^2). ``qnorm`` may be an array (one factor per |Q|).
        """
        factors = []
        for atom, u, occ, b in self.xucalc.lattice.base():
            f = atom.f(qnorm, energy)
            if occupancy:
                f = f * occ
            if debye_waller:
                f = f * np.exp(-b * qnorm**2 / (4 * np.pi) ** 2)
            factors.append((f, np.asarray(u, dtype=float)))
        return factors

    def calc_structure_factor(self, hkl: tuple[int, int, int], energy: float, occupancy: bool = True, debye_waller: bool = True) -> complex:
        """Calculate the static structure factor F(h,k,l) at a given energy.

        Args:
            hkl: Miller indices (h, k, l)
            energy: X-ray energy in eV for form factor calculation
            occupancy: Weight each atom by its site occupancy from the CIF
            debye_waller: Include the Debye-Waller factor exp(-B |Q|^2 / (4 pi)^2)
                using the isotropic B of each site from the CIF

        Returns:
            complex: Structure factor amplitude

        Raises:
            ValueError: If xrayutilities Crystal or SGLattice is not initialized
        """
        if self.xucalc is None or self.xu_lattice is None:
            raise ValueError("xrayutilities Crystal and SGLattice must be set for structure factor calculation.")
        qnorm = np.linalg.norm(self.xucalc.Q(hkl))
        F = [f * np.exp(-2 * np.pi * 1j * np.dot(hkl, u)) for f, u in self._scattering_factors(qnorm, energy, occupancy, debye_waller)]
        return np.sum(np.array(F))

    def calc_structure_factors(self, hkls: np.ndarray | list, energy: float, occupancy: bool = True, debye_waller: bool = True) -> np.ndarray:
        """Static structure factors for many reflections at once (vectorized).

        Args:
            hkls: Miller indices, shape (N, 3)
            energy: X-ray energy in eV
            occupancy: Weight each atom by its site occupancy from the CIF
            debye_waller: Include the Debye-Waller factor (see :meth:`calc_structure_factor`)

        Returns:
            ndarray: Complex structure factors, shape (N,)
        """
        if self.xucalc is None or self.xu_lattice is None:
            raise ValueError("xrayutilities Crystal and SGLattice must be set for structure factor calculation.")
        hkls = np.atleast_2d(np.asarray(hkls, dtype=float))
        qnorm = np.array([np.linalg.norm(self.xucalc.Q(h)) for h in hkls])
        F = np.zeros(len(hkls), dtype=complex)
        for f, u in self._scattering_factors(qnorm, energy, occupancy, debye_waller):
            F += f * np.exp(-2 * np.pi * 1j * (hkls @ u))
        return F

    def calc_structure_factor_displaced(self, hkl: tuple[int, int, int], energy: float, phonon_name: str, amplitude: np.ndarray | list[float] | float, occupancy: bool = True, debye_waller: bool = True) -> complex | np.ndarray:
        """Calculate structure factor with atomic displacements from a phonon mode.

        Args:
            hkl: Miller indices (h, k, l)
            energy: X-ray energy in eV for form factor calculation
            phonon_name: Name of the phonon displacement mode (Gamma-point modes only)
            amplitude: Normal coordinate Q in Angstrom * sqrt(amu), scalar or array of
                values. Use ``mode.amplitude_for_max_displacement(d)`` to convert from a
                maximum atomic displacement d in Angstrom.
            occupancy: Weight each atom by its site occupancy from the CIF
            debye_waller: Include the Debye-Waller factor exp(-B |Q|^2 / (4 pi)^2)
                using the isotropic B of each site from the CIF

        Returns:
            complex or ndarray: Structure factor amplitude (scalar amplitude) or one
            amplitude per entry of ``amplitude``

        Raises:
            KeyError: If the phonon mode is not found
            ValueError: If the mode is not at Gamma or xrayutilities objects are not initialized
        """
        mode = self.phonons.get_mode(phonon_name)
        if self.xucalc is None or self.xu_lattice is None:
            raise ValueError("xrayutilities Crystal and SGLattice must be set for structure factor calculation.")

        displacement = mode.real_displacement_reduced()
        scalar = np.ndim(amplitude) == 0
        amplitude = np.atleast_1d(np.asarray(amplitude, dtype=float))

        F = []
        qnorm = np.linalg.norm(self.xucalc.Q(hkl))
        for i, (f, u) in enumerate(self._scattering_factors(qnorm, energy, occupancy, debye_waller)):
            displaced_u = u + amplitude[:, np.newaxis] * displacement[i]
            F.append(f * np.exp(-2 * np.pi * 1j * np.dot(hkl, displaced_u.T)).T)

        F_total = np.sum(np.array(F), axis=0)
        return complex(F_total[0]) if scalar else F_total

    def en2lam(self, en: float) -> float:
        """Convert X-ray energy to wavelength.

        Args:
            en: Energy in eV

        Returns:
            float: Wavelength in Angstroms
        """
        return 12398.419843320025 / en

    def lam2en(self, lam: float) -> float:
        """Convert wavelength to X-ray energy.

        Args:
            lam: Wavelength in Angstroms

        Returns:
            float: Energy in eV
        """
        return 12398.419843320025 / lam

    def show_unit_cell(self, distance: float = 0.0, notebook: bool = False, browser: str | None = None,
                       **launch_kwargs: Any) -> object:
        """Display the crystal unit cell with reference planes.

        This method creates a visualization of the crystal structure without
        any phonon displacements, showing only the equilibrium atomic positions.

        Args:
            distance: Distance for reference planes from origin (default 0.0)
            notebook: Show the viewer in the notebook cell output (SWIFT ``launch(notebook=True)``)
            browser: Browser for SWIFT (default: system browser); ``"headless"`` for snapshots
            **launch_kwargs: Passed to the launch (e.g. ``ground="light"``, ``lights``)

        Raises:
            ValueError: If xucalc is not initialized (load from CIF first)
            ImportError: If visualization dependencies are not installed

        Returns:
            CrystalVisualization instance

        Example:
            >>> crystal = Crystal.from_cif("SrTiO3", "data/SrTiO3.cif")
            >>> vis = crystal.show_unit_cell()
        """
        if self.xucalc is None:
            raise ValueError(
                "Crystal must be loaded from CIF file to visualize. "
                "Use Crystal.from_cif('name', 'path/to/file.cif')."
            )

        from diffraction.visualization import CrystalVisualization

        vis = CrystalVisualization(self, scale=0.1)
        vis.create_atoms()
        vis.show(notebook=notebook, browser=browser, **launch_kwargs)
        vis.add_lattice_vectors()
        return vis

    def show_lab(self, angles: Any = None, energy: float = 9000.0, notebook: bool = False, browser: str | None = None,
                 ground: str = "dark", lighting: str = "bright", **kwargs: Any) -> object:
        """Show the diffraction geometry in the lab with a schematic 4S+2D diffractometer.

        Args:
            angles: Diffractometer angles: dict (degrees, ``gamma`` or ``nu``), one row of
                ``calc_angles(...)`` or a diffcalc ``Position``; default all zero
            energy: X-ray energy in eV
            notebook: Show the viewer in the notebook cell output
            browser: Browser for SWIFT; ``"headless"`` for snapshots (``vis.snapshot``)
            ground, lighting: Scene style, see ``SwiftScene._launch`` (e.g. ``ground="light"``)
            **kwargs: Passed to ``LabVisualization`` (drawing sizes, diffractometer dimensions)

        Returns:
            LabVisualization: Use ``vis.set_angles(...)`` to move the diffractometer
        """
        from diffraction.visualization.lab_view import LabVisualization

        return LabVisualization(self, energy, **kwargs).show(angles, notebook=notebook, browser=browser, ground=ground, lighting=lighting)

    def show_reciprocal(self, angles: Any = None, energy: float = 9000.0, notebook: bool = False,
                        browser: str | None = None, ground: str = "dark", lighting: str = "bright",
                        **kwargs: Any) -> object:
        """Show the Ewald sphere and the reciprocal lattice in the lab for a set of angles.

        Args:
            angles: Diffractometer angles: dict (degrees, ``gamma`` or ``nu``), one row of
                ``calc_angles(...)`` or a diffcalc ``Position``; default all zero
            energy: X-ray energy in eV
            notebook: Show the viewer in the notebook cell output
            browser: Browser for SWIFT; ``"headless"`` for snapshots (``vis.snapshot``)
            ground, lighting: Scene style, see ``SwiftScene._launch`` (e.g. ``ground="light"``)
            **kwargs: Passed to ``ReciprocalVisualization`` (``q_max``, ``tolerance``, ...)

        Returns:
            ReciprocalVisualization: ``vis.set_angles(...)``, ``vis.in_condition()``
        """
        from diffraction.visualization.reciprocal_view import ReciprocalVisualization

        return ReciprocalVisualization(self, energy, **kwargs).show(angles, notebook=notebook, browser=browser, ground=ground, lighting=lighting)

    def show_phonon(
        self,
        mode_name: str | None = None,
        scale: float = 1.0,
        dt: float = 0.05,
        amplitudes: np.ndarray | None = None,
        notebook: bool = False,
        browser: str | None = None,
        vis: object | None = None,
        trails: object | None = None,
    ) -> object:
        """Display and optionally animate a phonon mode.

        This method creates a visualization of the crystal with atomic
        displacements from the specified phonon mode. If amplitudes are
        provided, it will animate the mode over time.

        Args:
            mode_name: Name of the phonon mode to visualize (default None uses first mode)
            scale: Global scaling factor for visualization and displacements
            dt: Time step in seconds for animation (default 0.05)
            amplitudes: Normal coordinate Q (Angstrom * sqrt(amu)) over time.
                       If None, a default sine animation is shown.
            notebook: Show the viewer in the notebook cell output
            browser: Browser for SWIFT (default: system browser); ``"headless"`` for snapshots
            vis: Existing ``CrystalVisualization`` to animate in (default: a new one)
            trails: Fading lines along the last positions of every atom: ``True`` (last 40
                       frames), an int (number of frames) or a
                       :class:`~diffraction.visualization.motion.Trails`

        Returns:
            CrystalVisualization instance

        Raises:
            ValueError: If xucalc is not initialized or no phonon modes registered
            KeyError: If the specified mode doesn't exist
            ImportError: If visualization dependencies are not installed

        Example:
            >>> # Show a single mode statically
            >>> crystal.show_phonon("soft_mode")
            >>>
            >>> # Animate with sinusoidal amplitudes
            >>> import numpy as np
            >>> n = np.linspace(0, 20*np.pi, 500)
            >>> amplitudes = 0.5 * np.array([np.sin(n), np.cos(n)])
            >>> crystal.show_phonon("soft_mode", amplitudes=amplitudes, trails=True)
        """
        if self.xucalc is None:
            raise ValueError(
                "Crystal must be loaded from CIF file to visualize phonons. "
                "Use Crystal.from_cif('name', 'path/to/file.cif')."
            )

        return self.phonons.show(mode_name=mode_name, scale=scale, dt=dt, amplitudes=amplitudes,
                                 notebook=notebook, browser=browser, vis=vis, trails=trails)

    def save(self, basepath: str = "diffraction/data/") -> None:
        """Save crystal configuration to the specified directory.

        Args:
            basepath: Base directory path for saving files (default "diffraction/data/")
        """
        from diffraction.io.json_io import save_crystal
        save_crystal(self, basepath)

    @classmethod
    def load(cls, name: str | None = None, basepath: str = "diffraction/data/") -> "Crystal":
        """Load a Crystal instance from saved JSON file.

        Args:
            name: Name of the crystal to load (default None lists available crystals)
            basepath: Base directory path for loading files (default "diffraction/data/")

        Returns:
            Crystal: Loaded crystal instance

        Raises:
            FileNotFoundError: If no name provided and no JSON files found in basepath
        """
        from diffraction.io.json_io import load_crystal
        return load_crystal(name, basepath)

    def __repr__(self) -> str:
        """Return a string representation of the crystal."""
        s = f"### LATTICE ###\n"
        for k, v in self.unit_cell.items():
            s += f"{k:6}: {v}\n"

        if self.xucalc is not None:
            s += f"\n### UNIT CELL ###\n"
            for i, (atom, pos, occ, b) in enumerate(self.xucalc.lattice.base()):
                s += f"{i:<3} {atom.name:4} {np.array2string(np.asarray(pos), precision=4)}  occ={occ}  b={b:.3f}\n"

        s += f"\n### ORIENTATIONS ###\n"
        s += f"{'hkl':15}{'xyz':15}{'frame':10}{'tag'}\n"
        for orientation in self.orientations:
            s += f"{str(orientation['hkl']):15}{str(orientation['xyz']):15}{orientation['frame']:10}{orientation['tag']}\n"

        if self.surface_normal is not None:
            sn = self.surface_normal
            where = "hkl" if sn["kind"] == "hkl" else f"lab, {sn['frame']}"
            s += f"\n### SURFACE NORMAL ###\n{tuple(sn['vector'])} ({where})\n"

        s += f"\n### CONSTRAINTS ###\n"
        for k, v in self.constraints.items():
            if not v is None:
                s += f"{k:6}: {v}\n"

        # Add phonon modes section
        if self.phonons.list_modes():
            s += f"\n### PHONONS ###\n"
            for mode_name in self.phonons.list_modes():
                mode = self.phonons.get_mode(mode_name)
                freq_str = f", freq={mode.frequency}" if mode.frequency is not None else ""
                s += f"{mode_name}{freq_str}\n"

        return s
