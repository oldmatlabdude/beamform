import numpy as np


def estimate_csdm(
    X: np.ndarray,
    diagonal_loading: float = 0.0,
) -> np.ndarray:
    """Estimate the cross-spectral density matrix (CSDM) from snapshots.

    Uses the standard sample covariance estimator:
        R̂ = (1/K) · X · X^H

    Parameters
    ----------
    X : np.ndarray, shape (n_elements, n_snapshots), complex
        Frequency-domain snapshot matrix.
    diagonal_loading : float
        Regularisation term δ added to the diagonal:  R̂ ← R̂ + δ·I.
        Improves MVDR conditioning when snapshots are few relative to elements.
        Typical values: 1e-3 to 1e-1 × trace(R̂)/M.

    Returns
    -------
    R : np.ndarray, shape (n_elements, n_elements), complex128
        Hermitian positive-definite CSDM estimate.
    """
    M, K = X.shape
    R = (X @ X.conj().T) / K
    if diagonal_loading > 0:
        R += diagonal_loading * np.eye(M, dtype=complex)
    return R
