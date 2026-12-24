"""Embed every downstream probe dataset with frozen MiAE-S, -B and -B+seq (TEDBench) and probe it, run locally overnight.

Usage (from the ProtPreTrain repo root, with its .venv active):

    .venv/bin/python scripts/run_miae_overnight.py [--workers N] [--out data/pz_miae] [--models miae_s miae_b miae_b_seq]

What it does, per dataset in DATASETS:
  1. Loads each split with the existing step.data.datasets classes (same Ca-only pos/seq/y/id every other
     baseline uses; MiAE never sees anything STEP's own probes didn't already see).
  2. Idealizes N/C backbone atoms from the Ca trace with PULCHRA (the pipeline only ever kept Ca; see
     step/data/parsers.py:ProtStructure). Deduplicated per split: GB1 and Tsuboyama's variants of one domain
     share their wild type's coordinates, so PULCHRA runs once per unique trace, not once per row.
  3. Runs PULCHRA reconstruction (CPU-bound, ~10ms/residue, the actual bottleneck) in a process pool, then the
     frozen MiAE-S forward pass (GPU if available, cheap: ~20ms regardless of length) in the main process.
  4. Writes train.pt/val.pt/test*.pt in finetune.py --embed_cache's format, then shells out to
     scripts/paper_probe.py exactly like every other baseline, writing paper_z_<dataset>.json next to it.

Resumable: a dataset already probed (paper_z_<dataset>.json present) is skipped; a split already embedded
(<split>.pt present) is skipped and reloaded. A dataset that errors is logged and skipped, not fatal to the rest.
scope40_superfamily reuses scope40_fold's embeddings (same domains, same split, only the label column differs),
checked by comparing the two datasets' sequences before trusting the shortcut.

Everything these numbers carry is approximate: idealized backbone geometry, not the true structure. Say so
wherever they are reported.
"""

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

try:
    import pulchra  # noqa: F401
    import tedbench  # noqa: F401
except ImportError:
    subprocess.run(["uv", "pip", "install", "--python", sys.executable, "-q", "tedbench", "pulchra"], check=True)

MAX_LEN = 1022

CHECKPOINTS = {  # output dir -> checkpoint; B and B+seq differ only in the sequence input, S has none either
    "miae_s": "TEDBench/miae-s",
    "miae_b": "TEDBench/miae-b",
    "miae_b_seq": "TEDBench/miae-b-seq",
}

DATASETS = {
    "fluorescence": ("regression", ["train", "val", "test"], {}),
    "stability": ("regression", ["train", "val", "test"], {}),
    "gb1": ("regression", ["train", "val", "test"], {}),
    "tsuboyama": ("regression", ["train", "val", "test"], {}),
    "deeploc": ("classification", ["train", "val", "test"], {}),
    "scope40_fold": ("classification", ["train", "val", "test"], {}),
    "scope40_superfamily": ("classification", ["train", "val", "test"], {}),
    "enzymeclass": ("classification", ["train", "val", "test"], {}),
    "ec": ("multilabel", ["train", "val", "test"], {}),
    "go_mf": ("multilabel", ["train", "val", "test"], {}),
    "go_bp": ("multilabel", ["train", "val", "test"], {}),
    "go_cc": ("multilabel", ["train", "val", "test"], {}),
    "homology": (
        "classification",
        ["train", "val", "test_fold", "test_superfamily", "test_family"],
        {"tests": ["fold", "superfamily", "family"]},
    ),
}


def log(msg: str):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def dataset_class(name: str):
    from step.data.datasets import (
        DeepLocDataset,
        ECDataset,
        EnzymeClassDataset,
        FluorescenceDataset,
        GB1Dataset,
        GOBPDataset,
        GOCCDataset,
        GOMFDataset,
        HomologyDataset,
        Scope40FoldDataset,
        Scope40SuperfamilyDataset,
        StabilityDataset,
        TsuboyamaDataset,
    )

    return {
        "fluorescence": FluorescenceDataset,
        "stability": StabilityDataset,
        "gb1": GB1Dataset,
        "tsuboyama": TsuboyamaDataset,
        "deeploc": DeepLocDataset,
        "scope40_fold": Scope40FoldDataset,
        "scope40_superfamily": Scope40SuperfamilyDataset,
        "enzymeclass": EnzymeClassDataset,
        "ec": ECDataset,
        "go_mf": GOMFDataset,
        "go_bp": GOBPDataset,
        "go_cc": GOCCDataset,
        "homology": HomologyDataset,
    }[name]


_pulchra = None


def _init_worker():
    global _pulchra
    from pulchra import Pulchra

    _pulchra = Pulchra(ca_optimize=False, rebuild_sidechains=False, verbose=False)


def _reconstruct(pos_np, seq: str):
    """(L, 3, 3) N, CA, C coordinates as a plain list (picklable); None on failure (caller falls back)."""
    try:
        mol = _pulchra.reconstruct_coords(pos_np, seq)
        return [[list(r.n.coords), list(r.ca.coords), list(r.c.coords)] for r in mol.residues]
    except Exception as e:  # pulchra can choke on odd chains (gaps, nonstandard residues); skip, don't crash the pool
        return f"ERROR: {e}"


def _encode(model, coords, seq, vocab, dev):
    """Mean-pooled last-layer embedding of one backbone ([L, 3, 3] list) and sequence on device `dev`."""
    import torch

    coords_t = torch.tensor(coords, dtype=torch.float32).unsqueeze(0).to(dev)
    length = coords_t.shape[1]
    mask = torch.ones(1, length, dtype=torch.bool, device=dev)
    residue_index = torch.arange(length, device=dev).unsqueeze(0)
    seq_ids = torch.tensor([[vocab.get(a, vocab["<unk>"]) for a in seq]], dtype=torch.long, device=dev)
    with torch.no_grad():
        emb = model(coords_t, mask, residue_index, seq_tokens=seq_ids, mask_ratio=0.0, noise=0.0)
    return emb["last_hidden_state"][0].mean(0).cpu()


def embed_split(ds, models, vocab, pool, device, dataset=None):
    """{model name: list of (x, y)} pooled embeddings of one dataset split, one PULCHRA pass shared by all models."""
    import numpy as np
    import torch

    items = list(ds)
    if dataset:  # true backbones from data/<dataset>/backbones.pt (scripts/build_backbones.py): no reconstruction
        return embed_split_true(items, models, vocab, device, dataset)
    # Chains are cut to the first MAX_LEN residues, as for ESM-2 (1,024 tokens) and in STEP's pre-training.
    # Dedup backbone reconstruction: identical Ca traces (GB1/Tsuboyama variants of one domain) share one PULCHRA call
    keyed = {}
    for d in items:
        keyed.setdefault(
            d.pos[:MAX_LEN].numpy().tobytes(), (d.pos[:MAX_LEN].numpy().astype(np.float64), d.seq[:MAX_LEN])
        )
    keys = list(keyed)
    log(
        f"    {len(items)} items, {len(keys)} unique backbones, {sum(len(d.seq) > MAX_LEN for d in items)} cut to {MAX_LEN}"
    )
    results = pool.starmap(
        _reconstruct, [keyed[k] for k in keys], chunksize=max(1, len(keys) // (4 * pool._processes))
    )
    backbone_by_key = dict(zip(keys, results, strict=True))

    out = {name: [] for name in models}
    cpu_models = {}
    skipped = oom = 0
    for d in items:
        coords = backbone_by_key[d.pos[:MAX_LEN].numpy().tobytes()]
        if isinstance(coords, str):  # reconstruction failed for this trace
            skipped += 1
            continue
        seq = d.seq[:MAX_LEN]
        for name, model in models.items():
            try:
                x = _encode(model, coords, seq, vocab, device)
            except torch.OutOfMemoryError:  # pairwise attention bias is O(L^2): long chains go to a CPU copy
                torch.cuda.empty_cache()
                cpu_models.setdefault(name, copy.deepcopy(model).cpu())
                x = _encode(cpu_models[name], coords, seq, vocab, "cpu")
                oom += 1
            out[name].append((x, d.y))
    if skipped:
        log(f"    WARNING: {skipped}/{len(items)} items skipped (PULCHRA reconstruction failed)")
    if oom:
        log(f"    {oom} model passes ran on the CPU after a GPU out-of-memory")
    return out


def embed_split_true(items, models, vocab, device, dataset):
    """Like embed_split, with the true N/CA/C backbone. S and B ignore the sequence: one pass per unique backbone."""
    import torch

    from step.data.backbones import lookup

    out = {name: [] for name in models}
    memo = {}
    for d in items:
        bb = lookup(d, dataset)[1][:MAX_LEN].tolist()
        seq = d.seq[:MAX_LEN]
        for name, model in models.items():
            key = (name, d.pos[:MAX_LEN].numpy().tobytes()) if name in ("miae_s", "miae_b") else None
            if key not in memo:
                try:
                    memo[key] = _encode(model, bb, seq, vocab, device)
                except torch.OutOfMemoryError:  # pairwise attention bias is O(L^2): long chains go to the CPU
                    torch.cuda.empty_cache()
                    memo[key] = _encode(copy.deepcopy(model).cpu(), bb, seq, vocab, "cpu")
            x = memo[key]
            if key is None:
                memo.pop(key)
            out[name].append((x, d.y))
    return out


def run_dataset(name: str, out_root: Path, models, vocab, pool, device, true=False):
    import torch
    from torch_geometric.data import Data

    task, splits, extra = DATASETS[name]
    todo = [m for m in models if not (out_root / m / f"paper_z_{name}.json").exists()]
    if not todo:
        log(f"{name}: already probed for every model, skipping")
        return
    cls = dataset_class(name)
    for split in splits:
        cache = {m: out_root / m / name / f"{split}.pt" for m in todo}
        missing = [m for m in todo if not cache[m].exists()]
        for m in todo:
            cache[m].parent.mkdir(parents=True, exist_ok=True)
        if not missing:
            log(f"{name}/{split}: caches exist, skipping")
            continue
        log(f"{name}/{split}: loading dataset (embedding for {missing})")
        ds = cls(split, processed_name="processed_raw") if true else cls(split)
        if name == "scope40_superfamily":
            from step.data.datasets import Scope40FoldDataset

            reuse = [m for m in missing if (out_root / m / "scope40_fold" / f"{split}.pt").exists()]
            if reuse:
                fold_ds = (
                    Scope40FoldDataset(split, processed_name="processed_raw") if true else Scope40FoldDataset(split)
                )
                same = len(fold_ds) == len(ds) and all(a.seq == b.seq for a, b in zip(fold_ds, ds, strict=True))
                if same:
                    for m in reuse:
                        log(f"{name}/{split}/{m}: reusing scope40_fold embeddings (same domains, same order)")
                        fold_data = torch.load(out_root / m / "scope40_fold" / f"{split}.pt", weights_only=False)
                        torch.save([Data(x=fd.x, y=d.y) for fd, d in zip(fold_data, ds, strict=True)], cache[m])
                    missing = [m for m in missing if m not in reuse]
                else:
                    log(f"{name}/{split}: scope40_fold split does not line up 1:1, embedding from scratch")
        if not missing:
            continue
        t0 = time.time()
        pairs = embed_split(
            ds,
            {m: models[m] for m in missing},
            vocab,
            pool,
            device,
            ("scope40_fold" if name == "scope40_superfamily" else name) if true else None,
        )
        for m in missing:
            torch.save([Data(x=x, y=y) for x, y in pairs[m]], cache[m])
        log(f"{name}/{split}: embedded {len(ds)} items for {missing} in {time.time() - t0:.0f}s")

    for m in todo:
        probe_json = out_root / m / f"paper_z_{name}.json"
        cmd = [
            sys.executable,
            str(REPO / "scripts" / "paper_probe.py"),
            "--cache",
            str(out_root / m / name),
            "--task",
            task,
            "--standardize",
            "--out",
            str(probe_json),
        ]
        if "tests" in extra:
            cmd += ["--tests", *extra["tests"]]
        log(f"{name}/{m}: probing")
        subprocess.run(cmd, check=True)
        log(f"{name}/{m}: done, {probe_json}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=None, help="PULCHRA process-pool size (default: cpu_count)")
    parser.add_argument("--out", type=Path, default=REPO / "data" / "pz_miae", help="one subdirectory per model")
    parser.add_argument("--models", nargs="*", default=list(CHECKPOINTS), choices=list(CHECKPOINTS))
    parser.add_argument(
        "--backbones",
        choices=["pulchra", "true"],
        default="pulchra",
        help="rebuild N/C from CA, or use data/<dataset>/backbones.pt",
    )
    parser.add_argument("--only", nargs="*", default=None, help="run only these dataset names (default: all)")
    args = parser.parse_args()
    true = args.backbones == "true"
    if true and args.out == REPO / "data" / "pz_miae":
        args.out = REPO / "data" / "pz_miae_true"

    import multiprocessing as mp

    import torch
    from minesm.utils.constants import esm3 as C
    from tedbench.utils.io import load_from_hf

    vocab = {c: i for i, c in enumerate(C.SEQUENCE_VOCAB)}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device={device}  models={args.models}  workers={args.workers or mp.cpu_count()}")
    models = {m: load_from_hf(CHECKPOINTS[m]).eval().to(device) for m in args.models}

    args.out.mkdir(parents=True, exist_ok=True)
    names = args.only or list(DATASETS)
    # spawn, not fork: the main process has already initialized CUDA (model.to(device) above), and forking a
    # CUDA-initialized process is unsafe (silent worker crashes)
    with mp.get_context("spawn").Pool(1 if true else args.workers, initializer=_init_worker) as pool:
        for name in names:
            log(f"=== {name} ===")
            try:
                run_dataset(name, args.out, models, vocab, pool, device, true)
            except Exception as e:
                log(f"{name}: FAILED, skipping rest of this dataset: {e!r}")

    log("all datasets done")
    for m in args.models:
        for name in names:
            p = args.out / m / f"paper_z_{name}.json"
            if p.exists():
                log(f"{m}/{name}: {json.loads(p.read_text())}")


if __name__ == "__main__":
    main()
