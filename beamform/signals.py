from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from .array import UniformLinearArray


@dataclass
class Target:
    """A synthetic point source.

    Parameters
    ----------
    bearing_deg : float
        True bearing angle in degrees (0 = broadside).
    snr_db : float
        Signal-to-noise ratio in dB relative to the isotropic noise floor.
    label : str, optional
        Human-readable name shown in plots.
    """
    bearing_deg: float
    snr_db: float
    label: Optional[str] = field(default=None)

    def __post_init__(self):
        if self.label is None:
            self.label = f"{self.bearing_deg:.1f}°/{self.snr_db:.1f}dB"


class SignalGenerator:
    """Generate narrowband frequency-domain array snapshots.

    Signal model (narrowband, incoherent sources):
        x_k = sum_i  a(θ_i) · s_{i,k}  +  n_k

    where s_{i,k} ~ CN(0, σ_i²) and n_k ~ CN(0, σ_n² I).

    The noise power σ_n² is set to 1.  Each target's signal power is
    derived from its SNR:  σ_i² = 10^(SNR_i / 10).

    Parameters
    ----------
    array : UniformLinearArray
    """

    def __init__(self, array: UniformLinearArray):
        self.array = array

    def generate(
        self,
        targets: list[Target],
        n_snapshots: int,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Generate frequency-domain snapshots.

        Parameters
        ----------
        targets : list of Target
        n_snapshots : int
            Number of independent snapshots (determines CSDM quality).
        rng : np.random.Generator, optional
            Random number generator for reproducibility.

        Returns
        -------
        X : np.ndarray, shape (n_elements, n_snapshots), complex128
            Each column is one frequency-domain snapshot.
        """
        if rng is None:
            rng = np.random.default_rng()

        M = self.array.n_elements
        K = n_snapshots

        # Isotropic noise: σ_n² = 1 per element
        noise = (rng.standard_normal((M, K)) + 1j * rng.standard_normal((M, K))) / np.sqrt(2)

        X = noise.copy()
        for target in targets:
            snr_linear = 10 ** (target.snr_db / 10)
            sigma_s = np.sqrt(snr_linear)
            a = self.array.steering_vector(target.bearing_deg)  # (M,)
            # Complex Gaussian source amplitudes
            s = sigma_s * (rng.standard_normal(K) + 1j * rng.standard_normal(K)) / np.sqrt(2)
            X += np.outer(a, s)  # (M, K)

        return X
