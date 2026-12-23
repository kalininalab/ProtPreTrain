"""Probe-capacity control: reduce one ``--embed_cache`` to k dimensions, then run the paper-protocol probe.

    python scripts/pca_control.py --cache <embeddings dir> --task regression --k 320 --out out.json

The paper protocol z-scores the d raw features and fits an unregularised OLS (regression) or an L2 logistic with
C = 1 (classification), so a wider encoder hands the probe more free parameters before pre-training is accounted for
at all. This reduces every encoder to the same k features, so that model size can be compared at equal probe
capacity. Pipeline: z-score on the train split's statistics, PCA(k) fitted on train, then ``paper_probe.probe``
without further standardising. The PCA whitens by default, which keeps every reduced feature at unit variance, as
the unreduced protocol does; the L2 logistic is not scale-invariant, so this matters for the classification tasks
and ``--no_whiten`` is the alternative. Whitening alone is not a no-op for them: a full-rank k = d run moves the
8M SCOPe40 fold MCC from 0.759 to 0.814, so compare only runs with the same k and the same whitening.

``--k 0`` skips the reduction and must reproduce the published number, exactly for the regressions, where OLS is
invariant to an invertible linear map, and to ~0.003 MCC for the classifications (lbfgs). Single-test-split caches
only: remote homology, which has three test splits and no ``test.pt``, is not handled.
"""

import argparse
import json
from pathlib import Path

from paper_probe import load_split, probe, zscore


def control(splits, task: str, k: int, whiten: bool = True) -> dict:
    """Probe ``splits = [(X, y)] * 3`` at ``k`` PCA dimensions, or unreduced for ``k = 0``."""
    dim = splits[0][0].shape[1]
    if k > dim:
        raise SystemExit(f"--k {k} exceeds the embedding width {dim}")
    if k == 0:
        return probe(*splits, task, True, {}) | {"k": k, "dim": dim, "whiten": whiten}
    from sklearn.decomposition import PCA

    train, val, test = zscore(*splits)
    pca = PCA(n_components=k, whiten=whiten, random_state=0).fit(train[0])
    reduced = [(pca.transform(x), y) for x, y in (train, val, test)]
    return probe(*reduced, task, False, {}) | {
        "explained_variance": float(pca.explained_variance_ratio_.sum()),
        "k": k,
        "dim": dim,
        "whiten": whiten,
    }


def main():
    """Probe one cache at k dimensions and write the metrics as JSON."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True, type=Path, help="--embed_cache directory with train.pt, val.pt, test.pt")
    p.add_argument("--task", required=True, choices=["regression", "classification", "multilabel"])
    p.add_argument("--k", required=True, type=int, help="PCA components; 0 = no reduction (reproduction check)")
    p.add_argument("--no_whiten", action="store_true", help="keep the components' own variances")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    splits = [load_split(args.cache / f"{s}.pt", None) for s in ("train", "val", "test")]
    result = control(splits, args.task, args.k, not args.no_whiten) | {"cache": str(args.cache)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
