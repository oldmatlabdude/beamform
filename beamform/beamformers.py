"""Beamforming and direction-finding algorithms.

All spectrum-based methods accept a CSDM R (M×M) and a steering matrix A
(M×N_scan) and return a real power spectrum of length N_scan.

ESPRIT is a root-finding method and returns DOA estimates directly.
"""
from __future__ import annotations

from typing import Optional
import numpy as np


# ---------------------------------------------------------------------------
# Spectrum-based methods
# ---------------------------------------------------------------------------

def cbf(R: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Conventional (Bartlett) beamformer.

    P_CBF(θ) = a^H(θ) R a(θ)

    Parameters
    ----------
    R : np.ndarray, shape (M, M)
        CSDM estimate.
    A : np.ndarray, shape (M, N_scan)
        Steering matrix; each column is a(θ) for one scan angle.

    Returns
    -------
    power : np.ndarray, shape (N_scan,), real
    """
    # Batch: diag(A^H R A) = sum over rows of (A^H R) * A^H, but more
    # efficiently: (R @ A) gives (M, N_scan), then element-wise with A^conj.
    return np.real(np.einsum("ij,ij->j", A.conj(), R @ A))


def mvdr(R: np.ndarray, A: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Minimum Variance Distortionless Response (Capon) beamformer.

    P_MVDR(θ) = 1 / (a^H(θ) R^{-1} a(θ))

    Parameters
    ----------
    R : np.ndarray, shape (M, M)
    A : np.ndarray, shape (M, N_scan)
    eps : float
        Floor added to denominator to guard against near-zero values.

    Returns
    -------
    power : np.ndarray, shape (N_scan,), real
    """
    R_inv = np.linalg.inv(R)
    denom = np.real(np.einsum("ij,ij->j", A.conj(), R_inv @ A))
    return 1.0 / np.maximum(denom, eps)


def music(
    R: np.ndarray,
    A: np.ndarray,
    n_signals: int,
    eps: float = 1e-12,
) -> np.ndarray:
    """MUSIC (MUltiple SIgnal Classification) pseudo-spectrum.

    P_MUSIC(θ) = 1 / (a^H(θ) E_n E_n^H a(θ))

    The noise subspace E_n is formed from the (M - n_signals) smallest
    eigenvectors of R.

    Parameters
    ----------
    R : np.ndarray, shape (M, M)
    A : np.ndarray, shape (M, N_scan)
    n_signals : int
        Number of signal sources (determines noise subspace dimension).
    eps : float
        Denominator floor.

    Returns
    -------
    power : np.ndarray, shape (N_scan,), real
    """
    M = R.shape[0]
    if n_signals >= M:
        raise ValueError(f"n_signals ({n_signals}) must be < n_elements ({M}).")

    eigenvalues, eigenvectors = np.linalg.eigh(R)  # sorted ascending
    E_n = eigenvectors[:, : M - n_signals]          # noise subspace columns

    # Project steering vectors onto noise subspace
    proj = E_n.conj().T @ A               # (M-d, N_scan)
    denom = np.real(np.einsum("ij,ij->j", proj.conj(), proj))
    return 1.0 / np.maximum(denom, eps)


def minimum_norm(
    R: np.ndarray,
    A: np.ndarray,
    n_signals: int,
    eps: float = 1e-12,
) -> np.ndarray:
    """Minimum-Norm pseudo-spectrum.

    Forms the minimum-norm noise-subspace projection vector d = E_n E_n^H e_1
    (where e_1 is the first canonical basis vector) and computes:
        P_MN(θ) = 1 / |a^H(θ) d|²

    Parameters
    ----------
    R : np.ndarray, shape (M, M)
    A : np.ndarray, shape (M, N_scan)
    n_signals : int
    eps : float

    Returns
    -------
    power : np.ndarray, shape (N_scan,), real
    """
    M = R.shape[0]
    if n_signals >= M:
        raise ValueError(f"n_signals ({n_signals}) must be < n_elements ({M}).")

    eigenvalues, eigenvectors = np.linalg.eigh(R)
    E_n = eigenvectors[:, : M - n_signals]

    e1 = np.zeros(M, dtype=complex)
    e1[0] = 1.0
    d = E_n @ (E_n.conj().T @ e1)           # minimum-norm vector (M,)

    proj = A.conj().T @ d                    # (N_scan,)
    denom = np.real(proj * proj.conj())
    return 1.0 / np.maximum(denom, eps)


# ---------------------------------------------------------------------------
# Root / parametric methods
# ---------------------------------------------------------------------------

def esprit(R: np.ndarray, n_signals: int, spacing: float = 0.5) -> np.ndarray:
    """ESPRIT direction-of-arrival estimation for a ULA.

    Exploits the rotational invariance between two overlapping subarrays
    (elements 0..M-2 and 1..M-1).  Returns estimated bearings in degrees.

    Parameters
    ----------
    R : np.ndarray, shape (M, M)
        CSDM estimate.
    n_signals : int
        Number of signal sources to resolve.
    spacing : float
        ULA element spacing in wavelengths (default 0.5).

    Returns
    -------
    bearings_deg : np.ndarray, shape (n_signals,), real
        Estimated DOAs in degrees, sorted in ascending order.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(R)
    # Signal subspace: n_signals largest eigenvectors
    E_s = eigenvectors[:, -n_signals:]

    # Upper and lower subarrays
    E_s1 = E_s[:-1, :]
    E_s2 = E_s[1:, :]

    # Least-squares rotation operator: Phi = pinv(E_s1) @ E_s2
    Phi = np.linalg.lstsq(E_s1, E_s2, rcond=None)[0]

    eigenvalues_phi = np.linalg.eigvals(Phi)
    # Clip imaginary part of phase to [-1, 1] before arcsin to handle
    # numerical noise pushing |sin| slightly above 1.
    sin_theta = np.clip(
        np.angle(eigenvalues_phi) / (2 * np.pi * spacing), -1.0, 1.0
    )
    bearings_deg = np.sort(np.rad2deg(np.arcsin(sin_theta)))
    return bearings_deg
