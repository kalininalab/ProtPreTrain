"""Embed every downstream probe dataset with frozen SaProt (AF2 models) and probe it like the other baselines.

    python scripts/run_saprot.py --model 35M [--mode full|sequence|structure] [--no_plddt_mask] [--only DATASET ...]

Input is SaProt's structure-aware sequence: for each residue the row's own amino acid (upper case) followed by the
structure's Foldseek 3Di letter (lower case, ``scripts/build_3di.py`` on the true backbones). Where the structure has a
pLDDT (AlphaFold, ESMFold) the 3Di letter becomes ``#`` below 70, as the model card recommends. Modes: ``sequence``
masks every 3Di letter, ``structure`` every amino acid. The embedding is the mean of the last hidden state over the
residues (no special tokens); chains are cut at 1,022 residues. Caches and probes are written like
``run_miae_overnight.py`` to ``data/pz_saprot/<tag>/<dataset>/`` and ``paper_z_<dataset>.json``. Resumable.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

MAX_LEN = 1022
TOKEN_BUDGET = 16384


def log(msg: str):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def sa_string(seq: str, di: str, plddt, mode: str, mask_plddt: bool) -> str:
    """SaProt's structure-aware sequence of one chain."""
    out = []
    for i, (aa, s) in enumerate(zip(seq, di.lower(), strict=True)):
        if mode == "sequence" or (mask_plddt and plddt is not None and plddt[i] < 70):
            s = "#"
        out.append(("#" if mode == "structure" else aa.upper()) + s)
    return "".join(out)


def embed(model, tok, strings: list, device: str) -> list:
    """Mean last-layer hidden state per string, batched by length under a token budget."""
    import torch

    order = sorted(range(len(strings)), key=lambda i: len(strings[i]))
    out = [None] * len(strings)
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and (j - i + 1) * (len(strings[order[j]]) // 2 + 2) <= TOKEN_BUDGET:
            j += 1
        j = max(j, i + 1)
        idx = order[i:j]
        enc = tok([strings[k] for k in idx], return_tensors="pt", padding=True).to(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            hidden = model(**enc).last_hidden_state.float()
        mask = enc["attention_mask"].clone()
        mask[:, 0] = 0
        mask[torch.arange(len(idx)), enc["attention_mask"].sum(1) - 1] = 0
        pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        for k, v in zip(idx, pooled.cpu(), strict=True):
            out[k] = v
        i = j
    return out


def run_dataset(name, tag, out_root, model, tok, device, mode, mask_plddt):
    """Embed the splits of one dataset and probe it."""
    import torch
    from run_miae_overnight import DATASETS, dataset_class
    from torch_geometric.data import Data

    from step.data.backbones import tokens3di

    probe_json = out_root / tag / f"paper_z_{name}.json"
    if probe_json.exists():
        log(f"{name}: already probed")
        return
    task, splits, extra = DATASETS[name]
    source = "scope40_fold" if name == "scope40_superfamily" else name
    for split in splits:
        cache = out_root / tag / name / f"{split}.pt"
        if cache.exists():
            continue
        cache.parent.mkdir(parents=True, exist_ok=True)
        ds = dataset_class(name)(split, processed_name="processed_raw")
        strings = []
        for d in ds:
            di, plddt = tokens3di(d, source)
            strings.append(sa_string(d.seq[:MAX_LEN], di[:MAX_LEN], plddt, mode, mask_plddt))
        t0 = time.time()
        xs = embed(model, tok, strings, device)
        torch.save([Data(x=x, y=d.y) for x, d in zip(xs, ds, strict=True)], cache)
        log(f"{name}/{split}: {len(ds)} items in {time.time() - t0:.0f}s")
    cmd = [
        sys.executable,
        str(REPO / "scripts/paper_probe.py"),
        "--cache",
        str(out_root / tag / name),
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
    """Run SaProt over the datasets."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["35M", "650M"], required=True)
    parser.add_argument("--mode", choices=["full", "sequence", "structure"], default="full")
    parser.add_argument("--no_plddt_mask", action="store_true")
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--out", type=Path, default=REPO / "data/pz_saprot")
    args = parser.parse_args()

    import torch
    from run_miae_overnight import DATASETS
    from transformers import EsmModel, EsmTokenizer

    repo = f"westlake-repl/SaProt_{args.model}_AF2"
    tag = (
        f"saprot_{args.model.lower()}"
        + ("" if args.mode == "full" else f"_{args.mode}")
        + ("_nomask" if args.no_plddt_mask else "")
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = EsmTokenizer.from_pretrained(repo)
    model = EsmModel.from_pretrained(repo, add_pooling_layer=False).eval().to(device)
    assert len(tok("MdEvVp")["input_ids"]) == 5, "SaProt tokenizer does not split structure-aware pairs"
    log(f"{tag} on {device}")
    for name in args.only or list(DATASETS):
        try:
            run_dataset(name, tag, args.out, model, tok, device, args.mode, not args.no_plddt_mask)
        except Exception as e:  # keep going: one broken dataset must not stop the rest
            log(f"{name}: FAILED {e!r}")


if __name__ == "__main__":
    main()
