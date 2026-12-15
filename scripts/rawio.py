"""Writing the raw files of a downstream dataset, shared by the build scripts."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def write_raw(raw: Path, prefix: str, records: dict, coords: dict):
    """Write ``<prefix>_structures.h5`` (key -> float32 (N, 3) CA coordinates) and ``<prefix>_{split}.json``.

    Every file goes through a ``.part`` file, so an interrupted build never leaves a half-written raw file. Prints
    each file's size and SHA-256.
    """
    raw.mkdir(parents=True, exist_ok=True)
    h5_path = raw / f"{prefix}_structures.h5"
    with h5py.File(h5_path.with_name(h5_path.name + ".part"), "w") as h5:
        for key, ca in sorted(coords.items()):
            h5.create_dataset(key, data=np.asarray(ca, dtype=np.float32))
    h5_path.with_name(h5_path.name + ".part").replace(h5_path)
    for split, recs in records.items():
        path = raw / f"{prefix}_{split}.json"
        path.with_name(path.name + ".part").write_text(json.dumps(recs))
        path.with_name(path.name + ".part").replace(path)
        print(f"{split:<6} {len(recs):>6} records")
    for path in sorted(raw.iterdir()):
        print(
            f"{path}: {path.stat().st_size / 2**20:.1f} MiB  sha256 {hashlib.file_digest(open(path, 'rb'), 'sha256').hexdigest()}"
        )
