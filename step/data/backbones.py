"""Look up the true N/CA/C backbone of a downstream sample (built by ``scripts/build_backbones.py``)."""

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


@lru_cache(maxsize=None)
def _cache(dataset: str) -> dict:
    root = Path("data") / dataset.replace("_fold", "")
    path = root / "backbones.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `python scripts/build_backbones.py {dataset}`")
    return torch.load(path, weights_only=False)


def lookup(data, dataset: str) -> tuple:
    """(structure's sequence, [L, 3, 3] float32 N/CA/C) of a sample, found from its raw CA ``pos``."""
    ca = np.ascontiguousarray(data.pos.numpy(), dtype=np.float32)
    k = hashlib.sha1(ca.tobytes()).hexdigest()
    cache = _cache(dataset)
    if k not in cache:
        raise KeyError(
            f"{dataset}: no cached backbone for a {len(ca)}-residue sample; was a pre_transform applied to pos? use processed_name='processed_raw'"
        )
    return cache[k]


@lru_cache(maxsize=None)
def _tokens(dataset: str) -> tuple:
    root = Path("data") / dataset.replace("_fold", "")
    return torch.load(root / "tokens3di.pt", weights_only=False), torch.load(
        root / "backbone_extra.pt", weights_only=False
    )


def tokens3di(data, dataset: str) -> tuple:
    """(Foldseek 3Di string, pLDDT [L] float16 or None) of a sample's structure (``scripts/build_3di.py``)."""
    k = hashlib.sha1(np.ascontiguousarray(data.pos.numpy(), dtype=np.float32).tobytes()).hexdigest()
    tokens, extra = _tokens(dataset)
    return tokens[k], extra[k][1]
