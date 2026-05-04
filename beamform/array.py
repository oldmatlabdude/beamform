import numpy as np


class UniformLinearArray:
    """Uniform linear array (ULA) with half-wavelength spacing by default.

    Bearing angles are measured from broadside (0°) toward endfire (±90°).
    The steering vector uses the sine-space phase model:
        a(θ) = [1, e^{j·2π·d·sin(θ)}, ..., e^{j·2π·(M-1)·d·sin(θ)}]
    where d is element spacing in wavelengths.
    """

    def __init__(self, n_elements: int, spacing: float = 0.5):
        """
        Parameters
        ----------
        n_elements : int
            Number of array elements.
        spacing : float
            Inter-element spacing in wavelengths (default 0.5 = half-wavelength).
        """
        if n_elements < 2:
            raise ValueError("Array must have at least 2 elements.")
        self.n_elements = n_elements
        self.spacing = spacing
        self._indices = np.arange(n_elements, dtype=float)

    def steering_vector(self, bearing_deg: float) -> np.ndarray:
        """Return unit-norm steering vector for a single bearing.

        Parameters
        ----------
        bearing_deg : float
            Bearing angle in degrees (0 = broadside).

        Returns
        -------
        np.ndarray, shape (n_elements,), complex128
        """
        phase_per_element = 2 * np.pi * self.spacing * np.sin(np.deg2rad(bearing_deg))
        return np.exp(1j * phase_per_element * self._indices)

    def steering_matrix(self, bearings_deg) -> np.ndarray:
        """Return steering matrix for multiple bearings.

        Parameters
        ----------
        bearings_deg : array-like of float
            Bearing angles in degrees.

        Returns
        -------
        np.ndarray, shape (n_elements, n_bearings), complex128
        """
        bearings_deg = np.asarray(bearings_deg)
        phase = (
            2 * np.pi * self.spacing
            * np.outer(self._indices, np.sin(np.deg2rad(bearings_deg)))
        )
        return np.exp(1j * phase)
