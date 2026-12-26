"""Paper-protocol probe (z-scored linear / logistic) of every layer in one ``--embed_cache`` directory.

    python scripts/layer_probe.py --cache <embeddings dir> --task regression --out paper_z_layers_<dataset>.json

The cache must have been written with ``finetune.py --layer``. Loads each split once and fits ``paper_probe.probe`` on
layer 0 (input embedding) .. last layer and on the final pooled embedding ``x`` (key ``last``); the json maps layer -> metrics.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from paper_probe import probe


def load(path: Path):
    """(layers [n, L, d] float16, x [n, d] float16, y) of one cache split."""
    data = torch.load(path, weights_only=False)
    assert "layers" in data[0], f"{path} has no per-layer embeddings"
    layers = torch.stack([d.layers for d in data]).half().numpy()
    return layers, torch.stack([d.x for d in data]).half().numpy(), torch.stack([d.y for d in data]).numpy()


def main():
    """Probe all layers of one cache and write one json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--task", required=True, choices=["regression", "classification", "multilabel"])
    parser.add_argument("--tests", nargs="*", default=[], help="extra test splits test_<name>.pt (homology)")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    names = ["train", "val", "test" if (args.cache / "test.pt").exists() else f"test_{args.tests[0]}"]
    splits = [load(args.cache / f"{s}.pt") for s in names]
    extra = [load(args.cache / f"test_{n}.pt") for n in args.tests]
    n_layers = splits[0][0].shape[1]
    # A multilabel probe of a deep encoder runs for hours, long enough to be evicted or killed; write after every layer
    # and skip the layers already in the file, so an interrupted run keeps its work and a rerun finishes it.
    result = json.loads(args.out.read_text()) if args.out.exists() else {}
    if (result.get("cache"), result.get("n_layers")) != (str(args.cache), n_layers):
        result = {}  # a file left by another cache or another encoder is not ours to continue
    result.update(cache=str(args.cache), n_layers=n_layers)
    result.setdefault("layers", {})
    for key in [*range(n_layers), "last"]:
        if str(key) in result["layers"]:
            continue
        pick = (lambda s: s[1]) if key == "last" else (lambda s, k=key: s[0][:, k])
        xy = [(pick(s).astype(np.float32), s[2]) for s in (*splits, *extra)]
        result["layers"][str(key)] = probe(*xy[:3], args.task, True, dict(zip(args.tests, xy[3:], strict=True)))
        print(key, {k: round(v, 4) for k, v in result["layers"][str(key)].items() if "/" in k}, flush=True)
        args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
