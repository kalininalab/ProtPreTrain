import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture
def splits():
    """Three splits whose target is a linear function of the first 4 of 16 features, plus noise."""
    rng = np.random.default_rng(0)
    w = np.concatenate([rng.normal(size=4), np.zeros(12)])
    out = []
    for n in (400, 200, 200):
        x = rng.normal(size=(n, 16)) * np.linspace(5, 1, 16)
        out.append((x, x @ w + rng.normal(scale=0.1, size=n)))
    return out


def test_full_rank_matches_unreduced(splits):
    """OLS is invariant to an invertible linear map, so a full-rank PCA must not move the regression metric."""
    from pca_control import control

    assert control(splits, "regression", 0)["test/pearson"] == pytest.approx(
        control(splits, "regression", 16)["test/pearson"], abs=1e-6
    )


def test_reduction_drops_signal_and_is_reported(splits):
    """Keeping one component must lose accuracy and report less than all of the variance."""
    from pca_control import control

    full = control(splits, "regression", 0)["test/pearson"]
    one = control(splits, "regression", 1)
    assert one["test/pearson"] < full - 0.1
    assert one["explained_variance"] < 0.9
    assert control(splits, "regression", 16)["explained_variance"] == pytest.approx(1.0)


def test_k_above_width_is_refused(splits):
    """A k wider than the embedding would silently fall back to the full rank."""
    from pca_control import control

    with pytest.raises(SystemExit):
        control(splits, "regression", 17)
