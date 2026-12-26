import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture
def multilabel():
    """(x, y) with 60 correlated features and 12 sparse labels, two of them constant in train."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 20)) @ rng.normal(size=(20, 60))
    x = (x - x.mean(0)) / x.std(0)
    w = rng.normal(size=(60, 10)) * (rng.random((60, 10)) < 0.2)
    logit = x @ w
    y = (logit > np.quantile(logit, 0.9, axis=0)).astype(float)
    return x, np.hstack([y, np.zeros((len(x), 1)), np.ones((len(x), 1))])


def converged_sklearn(x, y):
    """One sklearn fit per label, run to the optimum rather than to its default stopping rule."""
    from sklearn.linear_model import LogisticRegression

    out = []
    for col in y.T:
        if len(set(col)) == 1:
            out.append(np.full(len(x), float(col[0])))
            continue
        out.append(
            LogisticRegression(class_weight="balanced", max_iter=20000, tol=1e-10).fit(x, col).predict_proba(x)[:, 1]
        )
    return np.stack(out, axis=1)


def test_matches_the_per_label_fit_at_the_optimum(multilabel):
    """Same objective: at convergence the joint fit and one sklearn fit per label agree to 1e-3 in probability."""
    from paper_probe import BatchedLogistic

    x, y = multilabel
    got = BatchedLogistic(device="cpu", dtype="float64", tol=1e-8).fit(x, y).predict_proba(x)
    assert np.abs(converged_sklearn(x, y) - got).max() < 1e-3, np.abs(converged_sklearn(x, y) - got).max()


def test_default_settings_give_the_same_f1max(multilabel):
    """What the paper reports is F1max, a sweep over the ranking: the fast default must not move it."""
    from paper_probe import BatchedLogistic, f1max

    x, y = multilabel
    got = BatchedLogistic(device="cpu").fit(x, y).predict_proba(x)
    assert f1max(y, got) == pytest.approx(f1max(y, converged_sklearn(x, y)), abs=5e-4)


def test_a_shifted_ranking_would_be_caught(multilabel):
    """The F1max check above has teeth: scrambling one label's scores moves it well past the tolerance."""
    from paper_probe import BatchedLogistic, f1max

    x, y = multilabel
    got = BatchedLogistic(device="cpu").fit(x, y).predict_proba(x)
    broken = got.copy()
    broken[:, 0] = broken[::-1, 0]
    assert abs(f1max(y, broken) - f1max(y, got)) > 5e-4


def test_keeps_a_constant_label_constant(multilabel):
    """A label with one class in train has no fit: it predicts that class everywhere, as the per-label head does."""
    from paper_probe import BatchedLogistic

    x, y = multilabel
    model = BatchedLogistic(device="cpu").fit(x, y)
    assert np.array_equal(model.predict(x)[:, -2], np.zeros(len(x)))
    assert np.array_equal(model.predict(x)[:, -1], np.ones(len(x)))
    assert model.fitted.sum() == y.shape[1] - 2


def test_reports_its_own_convergence(multilabel):
    """A fit stopped early is visible in grad_max, so a figure is never built on an unconverged probe unknowingly."""
    from paper_probe import BatchedLogistic

    x, y = multilabel
    assert BatchedLogistic(device="cpu", max_iter=2).fit(x, y).grad_max > 1e-4
    assert BatchedLogistic(device="cpu").fit(x, y).grad_max <= 1e-4
