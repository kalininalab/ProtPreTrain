"""Probe cached STEP embeddings the way PLMSommelier does (Joeres et al., arXiv:2608.12090), to compare metrics.

    python scripts/paper_probe.py --cache <embeddings dir> --task regression --out probe.json [--layer L]

The paper fits a closed-form linear regressor (regression) or an L2 logistic regressor with balanced class weights
(classification) to raw, mean-pooled embeddings, and reports Pearson (regression) or Matthews correlation (MCC) on the
validation split. Multi-label tasks (DeepLoc 2.0's 10 locations) get one balanced logistic regressor per label and the
mean of the per-label MCCs (0 for a label without positives), as in the paper. finetune.py instead trains a head with SGD on z-scored embeddings and reports the test split, so its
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
        model = PerLabelLogistic().fit(*train)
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
