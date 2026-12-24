"""Embed every downstream probe dataset with the frozen ESM-IF1 encoder and probe it like the other baselines.

    uv run --with fair-esm --with "biotite<1" -- python scripts/run_esmif.py [--only DATASET ...] [--selftest]

ESM-IF1 - GVPTransformer, 142M parameters, pre-trained on 12M AlphaFold2 structures of UniRef50 plus CATH - is an
inverse-folding model, so its encoder reads the N/CA/C backbone and nothing else: the embedding of a protein does not
depend on its residue types. It is therefore a structure-only baseline, and every variant of a mutational scan that
shares one wild-type structure gets one embedding, as for the structure-only MiAE models. Backbones are the true ones
from ``scripts/build_backbones.py``; chains are cut at 1,022 residues as for every other model; the embedding is the
mean of the encoder output over the chain's own residues. Each distinct structure is embedded once across all
datasets, and structures are batched shortest-first by token budget. ``--selftest`` asserts that batching changes no
embedding, then exits.

``torch_scatter`` is stubbed out with the equivalent ``torch_geometric`` call: ESM-IF1 imports it but only calls it on
the autoregressive decoding path, which embedding never takes. ``biotite<1`` because ``filter_backbone`` was renamed
in biotite 1.0, which fair-esm has not followed.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

MAX_LEN = 1022
AREA_BUDGET = [
    500_000
]  # batch by L^2, not L: attention, not the chain, is what fills the GPU. Halved for good on an OOM, so one GPU's limit is found once instead of per batch
MAX_BATCH = 64
MEMO = {}  # sha1(backbone coordinates) -> embedding, shared across datasets so SCOPe40's two label sets embed once


def log(msg: str):
    """Timestamped progress line."""
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def load_model(device: str):
    """The frozen ESM-IF1 model and its alphabet, with the torch_scatter stub installed."""
    from torch_geometric.utils import scatter as pyg_scatter

    stub = types.ModuleType("torch_scatter")
    stub.scatter = lambda src, index, dim=-1, dim_size=None, reduce="sum": pyg_scatter(
        src, index, dim=dim, dim_size=dim_size, reduce=reduce
    )
    stub.scatter_add = lambda src, index, dim=-1, dim_size=None: pyg_scatter(
        src, index, dim=dim, dim_size=dim_size, reduce="sum"
    )
    sys.modules.setdefault("torch_scatter", stub)
    import esm

    model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
    return model.eval().requires_grad_(False).to(device), alphabet


def encode_batch(model, alphabet, device, batch: list) -> list:
    """Mean encoder output per backbone; each chain's own residues only, with bos, eos and padding excluded.

    CoordBatchConverter puts the bos at index 0 and the eos at index len+1 of each chain, then pads with NaN, so
    chain ``i`` of the batch owns output rows ``1 .. len_i``.
    """
    from esm.inverse_folding.util import CoordBatchConverter

    coords, confidence, _, _, padding_mask = CoordBatchConverter(alphabet)(
        [(c, None, None) for c in batch], device=device
    )
    out = model.encoder.forward(coords, padding_mask, confidence, return_all_hiddens=False)["encoder_out"][0]
    return [out[1 : 1 + len(c), i].mean(0).float().cpu() for i, c in enumerate(batch)]


def embed_all(model, alphabet, device, todo: dict, label: str):
    """Fill MEMO for every structure in ``todo``, shortest first, batched by area and halving on any OOM."""
    import torch

    order = sorted(todo, key=lambda k: len(todo[k]))
    done, t0, i = 0, time.time(), 0
    while i < len(order):
        length = len(todo[order[i]])
        size = max(1, min(AREA_BUDGET[0] // (length * length), MAX_BATCH, len(order) - i))
        while True:
            chunk = order[i : i + size]
            try:
                with torch.no_grad():
                    xs = encode_batch(model, alphabet, device, [todo[k] for k in chunk])
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if size == 1:
                    raise
                AREA_BUDGET[0] = max(length * length, AREA_BUDGET[0] // 2)
                size = max(1, min(size // 2, AREA_BUDGET[0] // (length * length)))
                log(f"{label}: OOM at length {length}; batch {size}, area budget now {AREA_BUDGET[0]}")
        MEMO.update(zip(chunk, xs, strict=True))
        i += len(chunk)
        done += len(chunk)
        if done % 4000 < len(chunk):
            log(f"{label}: {done}/{len(order)} structures, {done / max(time.time() - t0, 1e-9):.0f}/s")


def selftest(model, alphabet, device):
    """Batching must not change an embedding: compare a mixed-length batch against one-at-a-time."""
    import numpy as np
    import torch

    bb = torch.load(REPO / "data/deeploc/backbones.pt", weights_only=False)
    picks = sorted(bb.values(), key=lambda v: len(v[0]))[:3] + sorted(bb.values(), key=lambda v: -len(v[0]))[:1]
    batch = [np.ascontiguousarray(v[1][:MAX_LEN], dtype=np.float32) for v in picks]
    with torch.no_grad():
        together = encode_batch(model, alphabet, device, batch)
        alone = [encode_batch(model, alphabet, device, [c])[0] for c in batch]
    for c, a, b in zip(batch, alone, together, strict=True):
        d = (a - b).abs().max()
        log(f"selftest L={len(c)}: max |batched - single| = {d:.2e}")
        assert d < 2e-3, f"batching changed the embedding of a {len(c)}-residue chain by {d}"
    log("selftest passed")


def run_dataset(name, out_root, model, alphabet, device):
    """Embed every split of one dataset, then probe it."""
    import numpy as np
    import torch
    from run_miae_overnight import DATASETS, dataset_class
    from torch_geometric.data import Data

    from step.data.backbones import lookup

    probe_json = out_root / f"paper_z_{name}.json"
    if probe_json.exists():
        log(f"{name}: already probed")
        return
    task, splits, extra = DATASETS[name]
    source = "scope40_fold" if name == "scope40_superfamily" else name
    for split in splits:
        cache = out_root / name / f"{split}.pt"
        if cache.exists():
            continue
        cache.parent.mkdir(parents=True, exist_ok=True)
        ds = dataset_class(name)(split, processed_name="processed_raw")
        t0 = time.time()
        keys, todo = [], {}
        for d in ds:
            coords = np.ascontiguousarray(lookup(d, source)[1][:MAX_LEN], dtype=np.float32)
            key = hashlib.sha1(coords.tobytes()).hexdigest()
            keys.append(key)
            if key not in MEMO:
                todo[key] = coords
        embed_all(model, alphabet, device, todo, f"{name}/{split}")
        torch.save([Data(x=MEMO[k], y=d.y) for k, d in zip(keys, ds, strict=True)], cache)
        log(f"{name}/{split}: {len(ds)} items, {len(todo)} new structures, {time.time() - t0:.0f}s")
    cmd = [
        sys.executable,
        str(REPO / "scripts/paper_probe.py"),
        "--cache",
        str(out_root / name),
        "--task",
        task,
        "--standardize",
        "--out",
        str(probe_json),
    ]
    if "tests" in extra:
        cmd += ["--tests", *extra["tests"]]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    log(f"{name}: {json.loads(probe_json.read_text())}")


def main():
    """Embed and probe every dataset."""
    import torch
    from run_miae_overnight import DATASETS

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--out", type=Path, default=REPO / "data/pz_esmif/esmif")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, alphabet = load_model(device)
    log(f"ESM-IF1 on {device}: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters")
    if args.selftest:
        selftest(model, alphabet, device)
        return
    for name in args.only or list(DATASETS):
        try:
            run_dataset(name, args.out, model, alphabet, device)
        except Exception as e:  # one dataset failing must not lose the rest of an overnight run
            log(f"{name}: FAILED {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
