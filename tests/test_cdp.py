"""Kiểm thử tự động cho thuật toán CDP (Rodriguez & Laio, 2014) trong ``src/cdp.py``."""

from __future__ import annotations

import numpy as np
import pytest

from src.cdp import cdp
from src.metrics import evaluate


def test_cdp_two_well_separated_clusters() -> None:
    rng = np.random.default_rng(7)
    c1 = rng.normal(loc=(0.0, 0.0), scale=0.25, size=(30, 2))
    c2 = rng.normal(loc=(8.0, 0.0), scale=0.25, size=(30, 2))
    X = np.vstack([c1, c2])
    y = np.array([0] * 30 + [1] * 30)

    labels, det = cdp(X, n_clusters=2, percent=5.0, kernel="gaussian", return_details=True)
    assert labels.shape == (60,)
    assert det["n_clusters"] == 2
    assert det["centers"].shape == (2,)
    assert det["dc"] > 0.0
    assert evaluate(y, labels)["ARI"] == pytest.approx(1.0)


def test_cdp_cutoff_kernel_and_explicit_dc() -> None:
    rng = np.random.default_rng(11)
    X = np.vstack(
        [
            rng.normal(loc=(0.0, 0.0), scale=0.2, size=(20, 2)),
            rng.normal(loc=(5.0, 5.0), scale=0.2, size=(20, 2)),
        ]
    )
    y = np.array([0] * 20 + [1] * 20)
    labels = cdp(X, n_clusters=2, dc=1.0, kernel="cutoff")
    assert evaluate(y, labels)["ARI"] == pytest.approx(1.0)


def test_cdp_chunk_size_invariance() -> None:
    rng = np.random.default_rng(19)
    X = np.vstack(
        [
            rng.normal(loc=(0.0, 0.0), scale=0.4, size=(25, 2)),
            rng.normal(loc=(4.0, 0.0), scale=0.4, size=(25, 2)),
            rng.normal(loc=(2.0, 4.0), scale=0.4, size=(25, 2)),
        ]
    )
    l_small = cdp(X, n_clusters=3, percent=3.0, chunk_size=10)
    l_large = cdp(X, n_clusters=3, percent=3.0, chunk_size=256)
    assert np.array_equal(l_small, l_large)


def test_cdp_invalid_arguments() -> None:
    X = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    with pytest.raises(ValueError):
        cdp(X, n_clusters=0)
    with pytest.raises(ValueError):
        cdp(X, n_clusters=4)
    with pytest.raises(ValueError):
        cdp(X, n_clusters=2, kernel="invalid")
    with pytest.raises(ValueError):
        cdp(X, n_clusters=2, percent=0.0)
    with pytest.raises(ValueError):
        cdp(X, n_clusters=2, dc=-1.0)
