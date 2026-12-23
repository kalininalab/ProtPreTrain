"""How good is PULCHRA's backbone from a CA trace, and does it change MiAE's DeepLoc probe?

    python scripts/backbone_recon_check.py [--n_geometry 500] [--models miae_b miae_b_seq]

DeepLoc's structures are AlphaFold models with every atom (``data/deeploc/backbones.pt``, built by
``scripts/build_backbones.py``). (1) Geometry: rebuild N and C from the CA trace of a random sample with PULCHRA, as
``run_miae_overnight.py`` does, and compare with the true atoms. (2) Probes: embed all of DeepLoc with MiAE on the true
backbones, probe it like ``data/pz_miae`` (reconstructed backbones; must already exist) and compare scores and per-protein
embeddings. Writes ``data/pz_miae_true/recon_check.json``.
"""

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))


def dihedral(p0, p1, p2, p3):
    """Dihedral angles in degrees of consecutive point quadruples, arrays [n, 3]."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1, axis=1, keepdims=True)
    v = b0 - (b0 * b1).sum(1, keepdims=True) * b1
    w = b2 - (b2 * b1).sum(1, keepdims=True) * b1
    return np.degrees(np.arctan2((np.cross(b1, v) * w).sum(1), (v * w).sum(1)))


def phi_psi(bb):
    """phi and psi (degrees) of every interior residue of a [L, 3, 3] N/CA/C backbone."""
    n, ca, c = bb[:, 0], bb[:, 1], bb[:, 2]
    return dihedral(c[:-2], n[1:-1], ca[1:-1], c[1:-1]), dihedral(n[1:-1], ca[1:-1], c[1:-1], n[2:])


def angle_err(a, b):
    """Absolute circular difference in degrees."""
    d = np.abs(a - b) % 360
    return np.minimum(d, 360 - d)


def geometry(proteins, workers):
    """Per-protein errors of the PULCHRA backbone against the true one."""
    from run_miae_overnight import _init_worker, _reconstruct

    with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
        recon = pool.starmap(_reconstruct, [(bb[:, 1].astype(np.float64), seq) for seq, bb in proteins], chunksize=4)
    rows = []
    for (seq, true), rec in zip(proteins, recon, strict=True):
        if isinstance(rec, str):
            rows.append(None)
            continue
        rec = np.array(rec, dtype=np.float32)
        assert np.allclose(rec[:, 1], true[:, 1], atol=1e-3), "PULCHRA moved the CA atoms"
        phi_t, psi_t = phi_psi(true)
        phi_r, psi_r = phi_psi(rec)
        rows.append(
            {
                "length": len(seq),
                "rmsd_N": float(np.sqrt(((rec[:, 0] - true[:, 0]) ** 2).sum(1).mean())),
                "rmsd_C": float(np.sqrt(((rec[:, 2] - true[:, 2]) ** 2).sum(1).mean())),
                "peptide_bond_true": float(np.linalg.norm(true[1:, 0] - true[:-1, 2], axis=1).mean()),
                "peptide_bond_rec": float(np.linalg.norm(rec[1:, 0] - rec[:-1, 2], axis=1).mean()),
                "phi_mae": float(angle_err(phi_r, phi_t).mean()),
                "psi_mae": float(angle_err(psi_r, psi_t).mean()),
            }
        )
    failed = sum(r is None for r in rows)
    rows = [r for r in rows if r]
    summary = {"n": len(rows), "failed": failed}
    for k in rows[0]:
        v = np.array([r[k] for r in rows])
        summary[k] = {"mean": float(v.mean()), "median": float(np.median(v)), "p95": float(np.percentile(v, 95))}
    return summary


def embed_true(models, out_root: Path, device: str):
    """MiAE embeddings of every DeepLoc split from the true backbones, in finetune.py's cache format."""
    import torch
    from minesm.utils.constants import esm3 as C
    from run_miae_overnight import CHECKPOINTS, MAX_LEN, _encode
    from tedbench.utils.io import load_from_hf
    from torch_geometric.data import Data

    from step.data.backbones import lookup
    from step.data.datasets import DeepLocDataset

    vocab = {c: i for i, c in enumerate(C.SEQUENCE_VOCAB)}
    nets = {m: load_from_hf(CHECKPOINTS[m]).eval().to(device) for m in models}
    for split in ("train", "val", "test"):
        ds = DeepLocDataset(split, processed_name="processed_raw")
        out = {m: [] for m in models}
        for d in ds:
            _, bb = lookup(d, "deeploc")
            for m, net in nets.items():
                out[m].append(Data(x=_encode(net, bb[:MAX_LEN].tolist(), d.seq[:MAX_LEN], vocab, device), y=d.y))
        for m in models:
            (out_root / m / "deeploc").mkdir(parents=True, exist_ok=True)
            torch.save(out[m], out_root / m / "deeploc" / f"{split}.pt")
        print(f"embedded {split} ({len(ds)})", flush=True)


def probe(cache: Path):
    """paper_probe.py (z-scored, as everywhere in the paper) on one cache directory."""
    out = cache / "paper_z_deeploc.json"
    subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts/paper_probe.py"),
            "--cache",
            str(cache),
            "--task",
            "classification",
            "--standardize",
            "--out",
            str(out),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return json.loads(out.read_text())


def embedding_shift(rec_dir: Path, true_dir: Path) -> dict:
    """Per-protein cosine of true vs reconstructed embeddings, and the shift relative to the between-protein spread."""
    import torch

    cos, shift, spread = [], [], []
    for split in ("train", "val", "test"):
        a = torch.stack([d.x for d in torch.load(rec_dir / f"{split}.pt", weights_only=False)])
        b = torch.stack([d.x for d in torch.load(true_dir / f"{split}.pt", weights_only=False)])
        assert a.shape == b.shape, f"{split}: reconstructed {a.shape} vs true {b.shape} (PULCHRA failures drop rows)"
        cos.append(torch.nn.functional.cosine_similarity(a, b, dim=1))
        shift.append((a - b).norm(dim=1))
        spread.append(torch.cdist(b[:500], b[:500]).mean().expand(len(a)))
    cos, shift, spread = map(torch.cat, (cos, shift, spread))
    return {
        "cosine_mean": cos.mean().item(),
        "cosine_p05": cos.quantile(0.05).item(),
        "shift_over_spread_mean": (shift / spread).mean().item(),
    }


def main():
    """Run both parts and write the report."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n_geometry", type=int, default=500)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--models", nargs="*", default=["miae_b", "miae_b_seq"])
    parser.add_argument(
        "--rec", type=Path, default=REPO / "data/pz_miae", help="existing reconstructed-backbone caches"
    )
    parser.add_argument("--out", type=Path, default=REPO / "data/pz_miae_true")
    args = parser.parse_args()

    import torch

    from step.data.backbones import _cache

    out_json = args.out / "recon_check.json"
    args.out.mkdir(parents=True, exist_ok=True)
    cache = _cache("deeploc")
    rng = np.random.default_rng(0)
    keys = list(cache)
    pick = rng.choice(len(keys), args.n_geometry, replace=False)
    sample = [cache[keys[i]] for i in pick if len(cache[keys[i]][0]) <= 1022]
    result = {"geometry": geometry(sample, args.workers or mp.cpu_count())}
    print(json.dumps(result["geometry"], indent=1), flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed_true(args.models, args.out, device)
    for m in args.models:
        rec, true = probe(args.rec / m / "deeploc"), probe(args.out / m / "deeploc")
        result[m] = {
            "reconstructed": rec,
            "true": true,
            "embedding": embedding_shift(args.rec / m / "deeploc", args.out / m / "deeploc"),
        }
        print(m, json.dumps(result[m], indent=1), flush=True)
    out_json.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
