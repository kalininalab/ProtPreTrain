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
from pathlib import Path

import numpy as np


def multilabel_mcc(y_true, y_pred) -> float:
    """Mean over labels of the MCC of the 0/1 predictions; a label without positives, or an undefined MCC, counts 0."""
    from sklearn.metrics import matthews_corrcoef

    mccs = []
    for i in range(y_true.shape[1]):
        mccs.append(0.0 if y_true[:, i].sum() == 0 else float(matthews_corrcoef(y_true[:, i], y_pred[:, i])))
    return float(np.mean(np.nan_to_num(mccs)))


class PerLabelLogistic:
    """One balanced logistic regressor per column of a 0/1 label matrix (a label with one class in train: constant)."""

    def fit(self, x, y):
        """Fit every label on its own."""
        from sklearn.linear_model import LogisticRegression

        self.models = [
            int(col[0])
            if len(set(col)) == 1
            else LogisticRegression(class_weight="balanced", max_iter=1000).fit(x, col)
            for col in y.T
        ]
        return self

    def predict(self, x):
        """(n, labels) 0/1 predictions."""
        return np.stack([np.full(len(x), m) if isinstance(m, int) else m.predict(x) for m in self.models], axis=1)


def probe(train, val, test, task: str) -> dict:
    """Fit on ``train = (X, y)``; Pearson ('regression') or MCC ('classification', 'multilabel') on val and test."""
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.metrics import matthews_corrcoef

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
    return {
        "task": task,
        "metric": name,
        "n_train": len(train[1]),
        **{f"{split}/{name}": score(y, model.predict(x)) for split, (x, y) in (("val", val), ("test", test))},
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
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    splits = [load_split(args.cache / f"{s}.pt", args.layer) for s in ("train", "val", "test")]
    result = probe(*splits, args.task) | {"cache": str(args.cache), "layer": args.layer}
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
