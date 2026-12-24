"""Write ``data/<dataset>/tokens3di.pt``: Foldseek 3Di strings of every structure in ``backbones.pt``.

    python scripts/build_3di.py deeploc homology ... [--foldseek PATH] [--threads N]

Each structure is written as a PDB with N, CA, C and the real CB (``backbone_extra.pt``; Foldseek's 3Di depends on the
real CB, an idealised one changes ~2% of the letters) and run through ``foldseek structureto3didescriptor`` as SaProt's
own ``foldseek_util`` does. Keys are those of ``backbones.pt``; values are the upper-case 3Di letters, one per residue.
"""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch

from step.data.parsers import ONE_TO_THREE

FOLDSEEK = Path.home() / "tools/foldseek_dl/foldseek/bin/foldseek"


def pdb_text(seq: str, bb, cb) -> str:
    """N, CA, C (and CB where present) of one chain as PDB ATOM lines."""
    lines, n = [], 1
    for r, aa in enumerate(seq):
        atoms = [("N", bb[r, 0]), ("CA", bb[r, 1]), ("C", bb[r, 2])]
        if cb is not None and not (cb[r] != cb[r]).any():
            atoms.append(("CB", cb[r]))
        for name, c in atoms:
            lines.append(
                f"ATOM  {n % 100000:5d} {name:^4s} {ONE_TO_THREE[aa] if aa in ONE_TO_THREE and aa != 'X' else 'ALA'} A{(r + 1) % 10000:4d}    "
                f"{c[0]:8.3f}{c[1]:8.3f}{c[2]:8.3f}  1.00  0.00           {name[0]}"
            )
            n += 1
    return "\n".join(lines) + "\nEND\n"


def three_di(name: str, foldseek: Path, threads: int, only: set = None) -> dict:
    """{cache key: 3Di string} for one dataset."""
    root = Path("data") / name.replace("_fold", "")
    cache = torch.load(root / "backbones.pt", weights_only=False)
    extra = torch.load(root / "backbone_extra.pt", weights_only=False)
    keys = [k for k in cache if only is None or k in only]
    tmp = Path(tempfile.mkdtemp(prefix=f"3di_{name}_", dir=root))
    try:
        for k in keys:
            seq, bb = cache[k]
            (tmp / f"{k}.pdb").write_text(pdb_text(seq, bb, extra[k][0]))
        subprocess.run(
            [
                str(foldseek),
                "structureto3didescriptor",
                "-v",
                "0",
                "--threads",
                str(threads),
                "--chain-name-mode",
                "1",
                str(tmp),
                str(tmp / "out.tsv"),
            ],
            check=True,
        )
        out = {}
        for line in (tmp / "out.tsv").read_text().splitlines():
            fields = line.split("\t")
            if len(fields) >= 3:
                out[fields[0].split(".pdb")[0]] = fields[2].strip()
    finally:
        shutil.rmtree(tmp)
    missing = [k for k in keys if k not in out]  # Foldseek skips chains too short to describe
    assert len(missing) < 0.001 * len(keys) + 1, f"{name}: Foldseek returned nothing for {len(missing)} structures"
    assert all(len(cache[k][0]) < 20 for k in missing), f"{name}: Foldseek skipped a long chain, e.g. {missing[:2]}"
    bad = [k for k in keys if len(out.get(k, "")) != len(cache[k][0])]
    for (
        k
    ) in bad:  # Foldseek could not read the chain (e.g. duplicated alternate-conformation atoms): all residues masked
        out[k] = "#" * len(cache[k][0])
    print(f"{name}: {len(bad)} of {len(keys)} structures unreadable by Foldseek, their 3Di is all '#'")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--foldseek", type=Path, default=FOLDSEEK)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    for ds in args.datasets:
        tokens = three_di(ds, args.foldseek, args.threads)
        root = Path("data") / ds.replace("_fold", "")
        torch.save(tokens, root / "tokens3di.pt")
        print(f"{ds}: {len(tokens)} structures -> {root / 'tokens3di.pt'}")
