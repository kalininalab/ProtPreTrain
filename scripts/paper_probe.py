"""Probe cached STEP embeddings the way PLMSommelier does (Joeres et al., arXiv:2608.12090), to compare metrics.

    python scripts/paper_probe.py --cache <embeddings dir> --task regression --out probe.json [--layer L]

The paper fits a closed-form linear regressor (regression) or an L2 logistic regressor with balanced class weights
(classification) to raw, mean-pooled embeddings, and reports Pearson (regression) or Matthews correlation (MCC) on the
validation split. Multi-label tasks (DeepLoc 2.0's 10 locations, EC and the GO ontologies) get one balanced logistic regressor per
label and the mean of the per-label MCCs (0 for a label without positives), as in the paper; those fits are solved
jointly on a GPU (BatchedLogistic), PROBE_BACKEND=sklearn for the one-at-a-time reference. finetune.py instead trains a head with SGD on z-scored embeddings and reports the test split, so its
numbers are not comparable with the paper's. This script reads the per-split ``train.pt``/``val.pt``/``test.pt`` that
``finetune.py --embed_cache`` writes (raw embeddings) and writes both splits' metrics, so either can be compared.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np


def multilabel_mcc(y_true, y_pred) -> float:
    """Mean over labels of the MCC of the 0/1 predictions; a label without positives, or an undefined MCC, counts 0."""
    from sklearn.metrics import matthews_corrcoef

    mccs = []
    for i in range(y_true.shape[1]):
        mccs.append(0.0 if y_true[:, i].sum() == 0 else float(matthews_corrcoef(y_true[:, i], y_pred[:, i])))
    return float(np.mean(np.nan_to_num(mccs)))


def f1max(y_true, scores) -> float:
    """CAFA's protein-centric F1max: the best over 101 thresholds of the F1 of per-protein precision and recall.

    Precision averages over the proteins that have at least one term above the threshold, recall over all of them,
    which is the definition DeepFRI, GearNet and the other GO/EC papers report.
    """
    truth = y_true > 0
    positives = np.maximum(truth.sum(1), 1)
    best = 0.0
    for threshold in np.linspace(0, 1, 101):
        predicted = scores >= threshold
        counts = predicted.sum(1)
        hits = (predicted & truth).sum(1)
        covered = counts > 0
        if not covered.any():
            continue
        precision = float(np.mean(hits[covered] / counts[covered]))
        recall = float(np.mean(hits / positives))
        if precision + recall > 0:
            best = max(best, 2 * precision * recall / (precision + recall))
    return best


class PerLabelLogistic:
    """One balanced logistic regressor per column of a 0/1 label matrix (a label with one class in train: constant)."""

    def fit(self, x, y, n_jobs=None):
        """Fit every label on its own, across cores: the fits are independent, so only the wall clock changes.

        Workers get single-threaded BLAS, so the sums reduce in a different order than one 16-thread fit does and
        scores move by ~1e-4, four orders below the three decimals the paper reports. PROBE_JOBS=1 restores the
        old single-process path exactly, for reproducing a stored json bit-for-bit.
        """
        from joblib import Parallel, delayed
        from sklearn.linear_model import LogisticRegression

        def one(col):
            if len(set(col)) == 1:
                return int(col[0])
            return LogisticRegression(class_weight="balanced", max_iter=1000).fit(x, col)

        jobs = int(os.environ.get("PROBE_JOBS", n_jobs if n_jobs is not None else -1))
        self.models = Parallel(n_jobs=jobs)(delayed(one)(col) for col in y.T)
        return self

    def predict(self, x):
        """(n, labels) 0/1 predictions."""
        return np.stack([np.full(len(x), m) if isinstance(m, int) else m.predict(x) for m in self.models], axis=1)

    def predict_proba(self, x):
        """(n, labels) probabilities of the positive class, which F1max thresholds."""
        return np.stack(
            [np.full(len(x), float(m)) if isinstance(m, int) else m.predict_proba(x)[:, 1] for m in self.models],
            axis=1,
        )


class BatchedLogistic:
    """PerLabelLogistic's model, fitted for every label at once: one (features + 1, labels) weight matrix.

    The per-label fits are independent but share ``x``, so solving them separately turns every L-BFGS step into one
    matrix-vector product per label. Solved jointly it is a single matrix-matrix product: ~5x faster on a CPU and, by
    flop count, ~1000x on a GPU. The objective is sklearn's, scaled the way sklearn scales it (the sample-weighted
    MEAN loss, L2 strength 1 / (C * sum of weights)), so ``tol`` on the largest gradient entry means what it means
    there. The default is tighter than sklearn's 1e-4: that stops well short of the optimum, and converging properly
    costs nothing here. Probabilities then differ from a stored sklearn fit by up to ~5e-2, but F1max is a sweep over
    the ranking and does not move: it agreed to four decimals over every solver setting tested.
    """

    def __init__(self, max_iter: int = 1000, tol: float = 1e-6, device: str = None, dtype: str = "float32"):
        self.max_iter, self.tol, self.device, self.dtype = max_iter, tol, device, dtype

    def fit(self, x, y):
        """Fit every non-constant label; a label with one class in train is kept as that constant, as sklearn's is."""
        import torch

        y = np.asarray(y, dtype=np.float64)
        self.constant = np.where(y.min(0) == y.max(0), y[0], np.nan)
        fitted = np.isnan(self.constant)
        dev = torch.device(
            self.device or os.environ.get("PROBE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        dt = getattr(torch, os.environ.get("PROBE_DTYPE", self.dtype))
        torch.backends.cuda.matmul.allow_tf32 = False  # TF32 keeps 10 mantissa bits: too coarse for the line search
        xb = torch.as_tensor(np.asarray(x), dtype=dt, device=dev)
        xb = torch.cat([xb, torch.ones(len(xb), 1, dtype=dt, device=dev)], 1)
        yb = torch.as_tensor(y[:, fitted], dtype=dt, device=dev)
        n, pos = len(yb), yb.sum(0)
        w_pos, w_neg = n / (2 * pos.clamp(min=1)), n / (2 * (n - pos).clamp(min=1))
        sw = torch.where(yb > 0, w_pos, w_neg)
        sw_sum = sw.sum(0)  # per label, as sklearn normalises each of its fits by its own weight sum
        w = torch.zeros(xb.shape[1], yb.shape[1], dtype=dt, device=dev)
        opt = torch.optim.LBFGS(
            [w],
            max_iter=self.max_iter,
            max_eval=4 * self.max_iter,
            tolerance_grad=self.tol,
            tolerance_change=0.0,
            history_size=10,
            line_search_fn="strong_wolfe",
        )

        def closure():
            z = xb @ w
            data = (sw * (torch.nn.functional.softplus(z) - yb * z)).sum(0)
            loss = ((data + 0.5 * w[:-1].pow(2).sum(0)) / sw_sum).sum()
            grad = xb.T @ (sw * (torch.sigmoid(z) - yb))
            grad[:-1] += w[:-1]
            w.grad = grad / sw_sum
            return loss

        with torch.no_grad():
            opt.step(closure)
            closure()  # refresh w.grad at the solution, so the caller can see whether it converged
            self.grad_max = float(w.grad.abs().max())
        self.weights, self.fitted, self.device = w.double().cpu().numpy(), fitted, str(dev)
        return self

    def _scores(self, x):
        """(n, fitted labels) logits."""
        return np.asarray(x, dtype=np.float64) @ self.weights[:-1] + self.weights[-1]

    def predict_proba(self, x):
        """(n, labels) probabilities of the positive class, which F1max thresholds."""
        out = np.repeat(np.nan_to_num(self.constant)[None, :], len(x), axis=0)
        out[:, self.fitted] = 1 / (1 + np.exp(-self._scores(x)))
        return out

    def predict(self, x):
        """(n, labels) 0/1 predictions."""
        out = np.repeat(np.nan_to_num(self.constant)[None, :], len(x), axis=0).astype(int)
        out[:, self.fitted] = (self._scores(x) > 0).astype(int)
        return out


def multilabel_model():
    """The multilabel head: joint by default, PROBE_BACKEND=sklearn for the one-label-at-a-time reference."""
    return PerLabelLogistic() if os.environ.get("PROBE_BACKEND") == "sklearn" else BatchedLogistic()


def zscore(train, *others):
    """Standardise every feature with the train split's mean and std (a constant feature keeps std 1)."""
    mean, std = train[0].mean(0), train[0].std(0)
    std = np.where(std > 0, std, 1.0)
    return [((x - mean) / std, y) for x, y in (train, *others)]


def probe(train, val, test, task: str, standardize: bool = False, extra_tests: dict = None) -> dict:
    """Fit on ``train = (X, y)``; Pearson ('regression') or MCC ('classification', 'multilabel') on val and test.

    ``extra_tests`` ({name: (X, y)}) adds ``test_<name>/<metric>`` entries (homology has three test splits).
    ``standardize`` z-scores the features with the train split's statistics first. The L2 logistic head is not
    scale-invariant: embeddings with a large constant offset and small informative variance are under-fitted raw.
    """
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.metrics import matthews_corrcoef

    extra_tests = extra_tests or {}
    if standardize:
        train, val, test, *extra = zscore(train, val, test, *extra_tests.values())
        extra_tests = dict(zip(extra_tests, extra, strict=True))
    if task == "regression":
        model = LinearRegression().fit(*train)
        score = lambda y, p: float(np.corrcoef(np.ravel(y), np.ravel(p))[0, 1])  # noqa: E731
        name = "pearson"
    elif task == "classification":
        model = LogisticRegression(class_weight="balanced", max_iter=1000).fit(*train)
        score = lambda y, p: float(matthews_corrcoef(y, p))  # noqa: E731
        name = "mcc"
    elif task == "multilabel":
        model = multilabel_model().fit(*train)
        score = multilabel_mcc
        name = "mcc"
    else:
        raise ValueError(f"task must be regression, classification or multilabel, not {task!r}")
    splits = (("val", val), ("test", test), *((f"test_{n}", d) for n, d in extra_tests.items()))
    extra_metric = (
        {f"{split}/f1max": f1max(y, model.predict_proba(x)) for split, (x, y) in splits}
        if task == "multilabel"
        else {}
    )
    return {
        "task": task,
        "metric": "f1max" if task == "multilabel" else name,
        "standardize": standardize,
        "n_train": len(train[1]),
        **({"grad_max": model.grad_max, "device": model.device} if hasattr(model, "grad_max") else {}),
        **{f"{split}/{name}": score(y, model.predict(x)) for split, (x, y) in splits},
        **extra_metric,
    }


def load_split(path: Path, layer: int = None):
    """(X, y) of a ``--embed_cache`` split: raw embeddings of the last layer, or of ``layer`` (0 = input embedding)."""
    import torch

    data = torch.load(path, weights_only=False)
    if layer is None:
        x = torch.stack([d.x.float() for d in data])
    else:
        assert "layers" in data[0], f"{path} was written without --layer: no per-layer embeddings"
        x = torch.stack([d.layers[layer].float() for d in data])
    return x.numpy(), torch.stack([d.y for d in data]).numpy()


def main():
    """Probe one cache directory and write the metrics as JSON."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--cache", required=True, type=Path, help="--embed_cache directory with train.pt, val.pt, test.pt"
    )
    parser.add_argument("--task", required=True, choices=["regression", "classification", "multilabel"])
    parser.add_argument("--layer", type=int, default=None, help="GPS layer (needs a cache written with --layer)")
    parser.add_argument("--tests", nargs="*", default=[], help="extra test splits: test_<name>.pt for each name")
    parser.add_argument(
        "--standardize", action="store_true", help="z-score features with the train split's statistics"
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    names = [
        "train",
        "val",
        "test" if (args.cache / "test.pt").exists() else f"test_{args.tests[0]}",
    ]  # homology: no test.pt
    splits = [load_split(args.cache / f"{s}.pt", args.layer) for s in names]
    extra = {n: load_split(args.cache / f"test_{n}.pt", args.layer) for n in args.tests}
    result = probe(*splits, args.task, args.standardize, extra) | {"cache": str(args.cache), "layer": args.layer}
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
