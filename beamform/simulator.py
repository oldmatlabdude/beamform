"""High-level BeamformSimulator — the main user-facing class."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from .array import UniformLinearArray
from .signals import Target, SignalGenerator
from .csdm import estimate_csdm
from . import beamformers as bf


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class SpectrumResult:
    """Output of a spectrum-based beamformer."""
    method: str
    scan_angles: np.ndarray      # (N_scan,) degrees
    power: np.ndarray            # (N_scan,) linear
    power_db: np.ndarray         # (N_scan,) dB, normalised to peak


@dataclass
class ESPRITResult:
    """Output of ESPRIT (DOA estimates only, no spectrum)."""
    method: str = "ESPRIT"
    bearings_deg: np.ndarray = field(default_factory=lambda: np.array([]))


@dataclass
class SimulationResult:
    """Bundle of all outputs from a single simulator run."""
    targets: list[Target]
    n_elements: int
    n_snapshots: int
    diagonal_loading: float
    spectra: list[SpectrumResult]
    esprit: Optional[ESPRITResult]
    R: np.ndarray                # estimated CSDM


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

SPECTRUM_METHODS = {"cbf", "mvdr", "music", "minimum_norm"}
ALL_METHODS = SPECTRUM_METHODS | {"esprit"}


class BeamformSimulator:
    """Narrowband beamforming / direction-finding simulator.

    Quick start
    -----------
    >>> sim = BeamformSimulator(n_elements=16, n_snapshots=200)
    >>> sim.add_target(bearing_deg=30, snr_db=10)
    >>> sim.add_target(bearing_deg=-15, snr_db=5)
    >>> result = sim.run()
    >>> sim.plot(result)

    Parameters
    ----------
    n_elements : int
        Number of array elements.
    n_snapshots : int
        Number of independent frequency-domain snapshots used to estimate the CSDM.
        More snapshots → better-conditioned CSDM → sharper MVDR/MUSIC nulls.
    element_spacing : float
        Inter-element spacing in wavelengths (default 0.5).
    scan_angles : array-like, optional
        Scan grid in degrees.  Defaults to -90 … +90 in 0.5° steps.
    diagonal_loading : float
        Diagonal loading fraction applied to the CSDM before MVDR inversion.
        Set to 0 to disable.  A value of ~0.01–0.1 × mean(diag(R)) is typical.
    n_signals : int, optional
        Number of signal sources assumed by subspace methods (MUSIC, MinNorm,
        ESPRIT).  If None, defaults to the number of added targets.
    seed : int, optional
        Random seed for reproducibility.
    """

    def __init__(
        self,
        n_elements: int = 16,
        n_snapshots: int = 100,
        element_spacing: float = 0.5,
        scan_angles: Optional[np.ndarray] = None,
        diagonal_loading: float = 0.0,
        n_signals: Optional[int] = None,
        seed: Optional[int] = None,
    ):
        self.array = UniformLinearArray(n_elements, spacing=element_spacing)
        self.n_snapshots = n_snapshots
        self.diagonal_loading = diagonal_loading
        self.n_signals = n_signals
        self._rng = np.random.default_rng(seed)
        self._targets: list[Target] = []

        if scan_angles is None:
            self.scan_angles = np.arange(-90.0, 90.5, 0.5)
        else:
            self.scan_angles = np.asarray(scan_angles, dtype=float)

        self._gen = SignalGenerator(self.array)

    # ------------------------------------------------------------------
    # Target management
    # ------------------------------------------------------------------

    def add_target(
        self,
        bearing_deg: float,
        snr_db: float,
        label: Optional[str] = None,
    ) -> "BeamformSimulator":
        """Add a synthetic target. Returns self for chaining."""
        self._targets.append(Target(bearing_deg=bearing_deg, snr_db=snr_db, label=label))
        return self

    def clear_targets(self) -> "BeamformSimulator":
        """Remove all targets. Returns self for chaining."""
        self._targets.clear()
        return self

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(
        self,
        methods: Optional[Sequence[str]] = None,
    ) -> SimulationResult:
        """Generate data, estimate CSDM, and run selected algorithms.

        Parameters
        ----------
        methods : sequence of str, optional
            Subset of {'cbf', 'mvdr', 'music', 'minimum_norm', 'esprit'}.
            Defaults to all five.

        Returns
        -------
        SimulationResult
        """
        if not self._targets:
            raise ValueError("Add at least one target with add_target() before running.")

        if methods is None:
            methods = list(ALL_METHODS)
        methods = [m.lower() for m in methods]
        unknown = set(methods) - ALL_METHODS
        if unknown:
            raise ValueError(f"Unknown methods: {unknown}. Choose from {ALL_METHODS}.")

        n_signals = self.n_signals if self.n_signals is not None else len(self._targets)

        # --- data generation & CSDM ---
        X = self._gen.generate(self._targets, self.n_snapshots, rng=self._rng)
        R = estimate_csdm(X, diagonal_loading=self.diagonal_loading)

        # --- steering matrix for scan grid ---
        A = self.array.steering_matrix(self.scan_angles)  # (M, N_scan)

        # --- spectrum methods ---
        spectra: list[SpectrumResult] = []
        for method in methods:
            if method not in SPECTRUM_METHODS:
                continue
            if method == "cbf":
                power = bf.cbf(R, A)
            elif method == "mvdr":
                power = bf.mvdr(R, A)
            elif method == "music":
                power = bf.music(R, A, n_signals)
            elif method == "minimum_norm":
                power = bf.minimum_norm(R, A, n_signals)

            power_db = 10 * np.log10(power / power.max() + 1e-30)
            spectra.append(SpectrumResult(
                method=method.upper().replace("_", " "),
                scan_angles=self.scan_angles,
                power=power,
                power_db=power_db,
            ))

        # --- ESPRIT ---
        esprit_result: Optional[ESPRITResult] = None
        if "esprit" in methods:
            bearings = bf.esprit(R, n_signals, spacing=self.array.spacing)
            esprit_result = ESPRITResult(bearings_deg=bearings)

        return SimulationResult(
            targets=list(self._targets),
            n_elements=self.array.n_elements,
            n_snapshots=self.n_snapshots,
            diagonal_loading=self.diagonal_loading,
            spectra=spectra,
            esprit=esprit_result,
            R=R,
        )

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot(
        self,
        result: SimulationResult,
        db_range: float = 40.0,
        figsize: Optional[tuple] = None,
    ) -> plt.Figure:
        """Plot all beamformer outputs from a SimulationResult.

        Parameters
        ----------
        result : SimulationResult
        db_range : float
            Dynamic range of the dB axes (default 40 dB).
        figsize : tuple, optional
            Figure size override.

        Returns
        -------
        matplotlib.figure.Figure
        """
        n_spectra = len(result.spectra)
        has_esprit = result.esprit is not None
        n_rows = n_spectra + (1 if has_esprit else 0)

        if n_rows == 0:
            raise ValueError("No results to plot.")

        if figsize is None:
            figsize = (12, 3 * n_rows)

        fig, axes = plt.subplots(n_rows, 1, figsize=figsize, squeeze=False)
        axes = axes[:, 0]

        target_angles = [t.bearing_deg for t in result.targets]
        target_labels = [t.label for t in result.targets]
        target_snrs = [t.snr_db for t in result.targets]

        # --- spectrum panels ---
        for ax, spec in zip(axes[:n_spectra], result.spectra):
            ax.plot(spec.scan_angles, spec.power_db, lw=1.5, color="steelblue")
            ax.set_xlim(-90, 90)
            ax.set_ylim(-db_range, 3)
            ax.set_ylabel("Power (dB re peak)")
            ax.set_title(spec.method)
            ax.grid(True, alpha=0.3)
            self._mark_targets(ax, target_angles, target_labels, target_snrs, db_range)
            ax.legend(fontsize=8, loc="upper right")

        # --- ESPRIT panel ---
        if has_esprit:
            ax = axes[n_spectra]
            ax.set_xlim(-90, 90)
            ax.set_ylim(0, 1)
            ax.set_yticks([])
            ax.set_title("ESPRIT — DOA estimates")
            ax.set_xlabel("Bearing (°)")
            ax.grid(True, alpha=0.3, axis="x")

            for b in result.esprit.bearings_deg:
                ax.axvline(b, color="darkorange", lw=2, label=f"est {b:.1f}°")
            for ang, lbl in zip(target_angles, target_labels):
                ax.axvline(ang, color="crimson", lw=1.5, ls="--", label=f"true {lbl}")
            ax.legend(fontsize=8, loc="upper right")

        # --- shared x-label ---
        for ax in axes[:-1]:
            ax.set_xlabel("")
        axes[-1].set_xlabel("Bearing (°)")

        title = (
            f"{result.n_elements}-element ULA  ·  "
            f"{result.n_snapshots} snapshots"
        )
        if result.diagonal_loading > 0:
            title += f"  ·  diag-load={result.diagonal_loading:.3g}"
        fig.suptitle(title, fontsize=11, y=1.01)
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------
    # CSDM plot
    # ------------------------------------------------------------------

    def plot_csdm(self, result: SimulationResult) -> plt.Figure:
        """Plot magnitude of the estimated CSDM."""
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        R_abs = np.abs(result.R)
        im0 = axes[0].imshow(R_abs, aspect="auto", cmap="viridis")
        axes[0].set_title("|R̂|")
        axes[0].set_xlabel("Element")
        axes[0].set_ylabel("Element")
        plt.colorbar(im0, ax=axes[0])

        R_db = 20 * np.log10(R_abs / R_abs.max() + 1e-30)
        im1 = axes[1].imshow(R_db, aspect="auto", cmap="viridis", vmin=-60)
        axes[1].set_title("|R̂| (dB)")
        axes[1].set_xlabel("Element")
        plt.colorbar(im1, ax=axes[1])

        fig.suptitle(
            f"CSDM — {result.n_elements} elements, {result.n_snapshots} snapshots",
            fontsize=11,
        )
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _mark_targets(ax, angles, labels, snrs, db_range):
        for ang, lbl, snr in zip(angles, labels, snrs):
            ax.axvline(ang, color="crimson", lw=1.2, ls="--",
                       label=f"truth: {lbl}")
