"""The single source of randomness: every random draw in the package goes through :func:`rng`."""

from __future__ import annotations

import numpy as np


def rng(seed: int) -> np.random.Generator:
    """Return a NumPy generator seeded with ``seed`` (PCG64, stable across platforms)."""
    return np.random.default_rng(seed)
