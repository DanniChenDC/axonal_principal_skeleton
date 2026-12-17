"""Gaussian KDE, baseline subtraction, and density-based truncation.

This module implements the numerical core of the density step in manuscript
Algorithm 1.  Bifurcations on a path are represented by their scalar positions
measured from the farthest leaf toward the soma.  With ``N`` positions and
sample standard deviation :math:`\\hat\\sigma`, Scott's rule gives the
one-dimensional bandwidth

.. math:: h = \\hat\\sigma N^{-1/5}.

The density evaluated at the same positions is

.. math::

    \\rho(p) = \\frac{1}{N h \\sqrt{2\\pi}}
               \\sum_{j=1}^{N} \\exp\\left[-\\frac{(p-p_j)^2}{2h^2}\\right].

The minimum density is subtracted and the truncation threshold is
``tau = tau_factor * max(rho - min(rho))``.  The implementation follows the
manuscript rather than the older notebook heuristic: truncation requires at
least two qualifying bifurcations, and the selected node is the last qualifying
bifurcation from the leaf toward the soma.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

__all__ = [
    "DensityProfile",
    "compute_density_profile",
    "cutoff_bifurcation",
    "gaussian_kde_density",
    "scott_bandwidth",
]

_SQRT_2PI = float(np.sqrt(2.0 * np.pi))
# Keeps temporary (evaluation x training) matrices comfortably sized while
# retaining O(N^2) KDE semantics.
_CHUNK_PAIRS = 2_000_000


@dataclass(frozen=True)
class DensityProfile:
    """KDE values and cutoff metadata at one set of scalar positions.

    Arrays are stored as immutable tuples of Python floats.  ``positions``,
    ``density``, and ``baseline`` follow the ordering supplied by the caller
    (the extraction workflow supplies leaf-to-soma order).  Indices in
    ``qualifying_indices`` index those same arrays.
    """

    positions: tuple[float, ...]
    density: tuple[float, ...]
    baseline: tuple[float, ...]
    bandwidth: float
    threshold: float
    qualifying_indices: tuple[int, ...]

    @property
    def raw_density(self) -> tuple[float, ...]:
        """Alias for ``density`` used in differential diagnostics."""
        return self.density

    @property
    def tau(self) -> float:
        """Alias for the truncation threshold ``threshold``."""
        return self.threshold

    @property
    def is_degenerate(self) -> bool:
        """Whether the sample positions did not define a usable KDE."""
        return self.bandwidth <= 0.0 or max(self.baseline, default=0.0) <= 0.0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "positions": list(self.positions),
            "density": list(self.density),
            "baseline": list(self.baseline),
            "bandwidth": self.bandwidth,
            "threshold": self.threshold,
            "qualifying_indices": list(self.qualifying_indices),
            "is_degenerate": self.is_degenerate,
        }


def _as_samples(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional sequence")
    if samples.size == 0:
        raise ValueError(f"{name} must contain at least one value")
    if not np.isfinite(samples).all():
        raise ValueError(f"{name} contains non-finite values")
    return samples


def scott_bandwidth(samples: Sequence[float] | np.ndarray) -> float:
    """Return Scott's one-dimensional KDE bandwidth.

    ``h = std(samples, ddof=1) * N**(-1/5)``.  Two observations are required
    because the manuscript uses the sample standard deviation.  A constant
    sample has zero bandwidth; callers receive a flat, degenerate profile
    rather than a numerical failure.
    """
    values = _as_samples(samples, "samples")
    if values.size < 2:
        raise ValueError("Scott's bandwidth requires at least two samples")
    sigma = float(np.std(values, ddof=1))
    if sigma == 0.0:
        return 0.0
    return sigma * values.size ** (-0.2)


def _kde_density(
    samples: np.ndarray,
    evaluation_points: np.ndarray,
    bandwidth: float,
) -> np.ndarray:
    if bandwidth <= 0.0:
        return np.ones(evaluation_points.size, dtype=np.float64)

    denominator = samples.size * bandwidth * _SQRT_2PI
    density = np.empty(evaluation_points.size, dtype=np.float64)
    chunk = max(1, _CHUNK_PAIRS // max(1, samples.size))
    for start in range(0, evaluation_points.size, chunk):
        stop = min(start + chunk, evaluation_points.size)
        z = (evaluation_points[start:stop, None] - samples[None, :]) / bandwidth
        density[start:stop] = np.exp(-0.5 * z * z).sum(axis=1) / denominator
    return density


def gaussian_kde_density(
    samples: Sequence[float] | np.ndarray,
    evaluation_points: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate a univariate Scott-bandwidth Gaussian KDE.

    This is the closed-form density in manuscript Eq. (path_kde), using the
    sample standard deviation (``ddof=1``) and Scott's ``N**(-1/5)`` factor.
    It is equivalent to
    ``scipy.stats.gaussian_kde(samples, bw_method="scott")(evaluation_points)``
    for non-degenerate one-dimensional data.

    If the samples are constant, the zero-bandwidth limit cannot be evaluated
    as a density.  A flat unit profile is returned so that baseline subtraction
    yields no cutoff instead of failing or inventing a peak.
    """
    values = _as_samples(samples, "samples")
    if values.size < 2:
        raise ValueError("Gaussian KDE requires at least two samples")
    points = (
        values
        if evaluation_points is None
        else _as_samples(evaluation_points, "evaluation_points")
    )
    bandwidth = scott_bandwidth(values)
    return _kde_density(values, points, bandwidth)


def compute_density_profile(
    positions: Sequence[float] | np.ndarray,
    *,
    tau_factor: float = 0.8,
) -> DensityProfile:
    """Compute raw KDE, baseline-subtracted density, and qualifying nodes.

    Parameters
    ----------
    positions:
        Scalar positions of bifurcations ordered from the farthest leaf toward
        the soma.  At least two positions are needed for a meaningful density
        peak; the extraction workflow skips KDE when fewer exist.
    tau_factor:
        Multiplier in ``tau = tau_factor * max(rho_tilde)``.  The manuscript
        value is ``0.8`` and must be in ``(0, 1]``.

    Notes
    -----
    Qualifying nodes use the manuscript's inclusive comparison
    ``rho_tilde >= tau``.  If all baseline densities are zero (a constant
    sample or zero-bandwidth fallback), no node qualifies; truncating at an
    arbitrary last node would be an artefact of a degenerate KDE.
    """
    samples = _as_samples(positions, "positions")
    if samples.size < 2:
        raise ValueError("density profiling requires at least two positions")
    if isinstance(tau_factor, bool):
        raise ValueError("tau_factor must be a finite number in (0, 1]")
    try:
        tau_factor = float(tau_factor)
    except (TypeError, ValueError) as exc:
        raise ValueError("tau_factor must be a finite number in (0, 1]") from exc
    if not np.isfinite(tau_factor) or not 0.0 < tau_factor <= 1.0:
        raise ValueError("tau_factor must be a finite number in (0, 1]")

    bandwidth = scott_bandwidth(samples)
    raw_density = _kde_density(samples, samples, bandwidth)
    baseline = raw_density - raw_density.min()
    max_baseline = float(baseline.max())

    if bandwidth <= 0.0 or max_baseline <= 0.0:
        threshold = 0.0
        qualifying: tuple[int, ...] = ()
    else:
        threshold = tau_factor * max_baseline
        qualifying = tuple(
            int(index)
            for index in np.flatnonzero(baseline >= threshold).tolist()
        )

    return DensityProfile(
        positions=tuple(float(value) for value in samples),
        density=tuple(float(value) for value in raw_density),
        baseline=tuple(float(value) for value in baseline),
        bandwidth=float(bandwidth),
        threshold=float(threshold),
        qualifying_indices=qualifying,
    )


def cutoff_bifurcation(
    profile: DensityProfile,
    bifurcation_ids: Sequence[int],
    *,
    min_qualifying: int = 2,
) -> int | None:
    """Return the truncation node, or ``None`` when the path is retained.

    ``bifurcation_ids`` must be ordered from the farthest leaf toward the soma
    and align with ``profile.positions``.  The last qualifying node in that
    order is returned.  At least two qualifying nodes are required by
    Algorithm 1; with fewer, the initial path is retained.
    """
    ids = tuple(int(node_id) for node_id in bifurcation_ids)
    if len(ids) != len(profile.positions):
        raise ValueError(
            "bifurcation_ids and density positions must have the same length"
        )
    if min_qualifying < 1:
        raise ValueError("min_qualifying must be at least one")
    if len(profile.qualifying_indices) < min_qualifying:
        return None
    last_index = max(profile.qualifying_indices)
    return ids[last_index]
