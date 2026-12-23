"""One-hot baseline: mean-pooled one-hot encoding of the sequence (= 20-d amino-acid composition), probed like every model.

    python scripts/run_ohe.py [--only DATASET ...] [--out data/pz_ohe]

Same datasets, splits, 1,022-residue cut and z-scored linear/logistic probe (``scripts/paper_probe.py --standardize``) as
the pre-trained models; the features are the fraction of each of the 20 standard residues (X and other letters count
towards the length only). Caches and ``paper_z_<dataset>.json`` go to ``<out>/ohe/``.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

AA = "ARNDCQEGHILKMFPSTWYV"
MAX_LEN = 1022


def main():
    """Embed every split of every dataset as composition and probe it."""
    import torch
    from run_miae_overnight import DATASETS, dataset_class
    from torch_geometric.data import Data

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--out", type=Path, default=REPO / "data/pz_ohe")
    args = parser.parse_args()
    index = {a: i for i, a in enumerate(AA)}
    for name in args.only or list(DATASETS):
        task, splits, extra = DATASETS[name]
        cache = args.out / "ohe" / name
        cache.mkdir(parents=True, exist_ok=True)
        for split in splits:
            ds = dataset_class(name)(split, processed_name="processed_raw")
            data = []
            for d in ds:
                seq = d.seq[:MAX_LEN]
                x = torch.zeros(len(AA))
                for a in seq:
                    if a in index:
                        x[index[a]] += 1
                data.append(Data(x=x / len(seq), y=d.y))
            torch.save(data, cache / f"{split}.pt")
        out = args.out / "ohe" / f"paper_z_{name}.json"
        cmd = [
            sys.executable,
            str(REPO / "scripts/paper_probe.py"),
            "--cache",
            str(cache),
            "--task",
            task,
            "--standardize",
            "--out",
            str(out),
        ]
        if "tests" in extra:
            cmd += ["--tests", *extra["tests"]]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        print(
            name, {k: round(v, 3) for k, v in json.loads(out.read_text()).items() if k.startswith("test")}, flush=True
        )


if __name__ == "__main__":
    main()
