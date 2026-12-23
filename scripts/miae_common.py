"""Shared helpers for probing MiAE (frozen) on STEP's downstream datasets. See miae_tsuboyama.py for the pattern.

MiAE needs full N/CA/C backbone frames; every cached structure in this repo keeps only CA, so each of these scripts
re-derives the backbone from a source that still has it (a raw PDB file, an ASTRAL/ProteinGym archive, or foldcomp,
which stores every heavy atom and lets CA-only code discard the rest).
"""

import numpy as np
import torch

from step.data.parsers import aminoacids
from step.data.utils import HEAVY_ATOMS


def backbone_ncac(pdb_text: str) -> tuple:
    """[L, 3, 3] N/CA/C coordinates and the one-letter sequence, in residue order, from PDB ATOM records."""
    by_residue, order = {}, []
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        atom, resname, resseq = line[12:16].strip(), line[17:20].strip(), line[22:26].strip()
        if atom not in ("N", "CA", "C"):
            continue
        if resseq not in by_residue:
            by_residue[resseq] = {"name": resname}
            order.append(resseq)
        by_residue[resseq][atom] = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
    coords = np.array([[by_residue[r][a] for a in ("N", "CA", "C")] for r in order], dtype=np.float32)
    seq = "".join(aminoacids(by_residue[r]["name"], "one") for r in order)
    return coords, seq


def foldcomp_backbone(fcz: bytes) -> tuple:
    """Sequence and [L, 3, 3] N/CA/C coordinates of a foldcomp-compressed structure (see step.data.utils.foldcomp_ca)."""
    import foldcomp

    data = foldcomp.get_data(fcz)
    seq = data["residues"]
    counts = np.array([HEAVY_ATOMS[aa] for aa in seq])
    coords = np.asarray(data["coordinates"], dtype=np.float32)
    if len(coords) != counts.sum() + 1:
        raise ValueError(f"{len(coords)} atoms for a {len(seq)}-residue chain, expected {counts.sum() + 1}")
    starts = np.cumsum(counts) - counts
    return seq, coords[np.stack([starts, starts + 1, starts + 2], axis=1)]


def embed(model, coords: np.ndarray, sequences: list, device: str, batch_size: int = 128) -> np.ndarray:
    """Mean-pooled embedding for each of `sequences`, all sharing the one fixed backbone `coords` [L, 3, 3].

    `sequences` may differ from residue to residue (point substitutions): only their identity changes, not the
    backbone. A structure-only model (no `seq_embed`) cannot tell them apart, so it is run once and broadcast.
    """
    from minesm.utils.constants import esm3 as C

    core = model.model.to(device).eval()
    length = coords.shape[0]
    coords_t = torch.from_numpy(coords).to(device).unsqueeze(0)
    mask = torch.ones(1, length, dtype=torch.bool, device=device)
    residue_index = torch.arange(length, device=device).unsqueeze(0)
    use_seq = core.seq_embed is not None
    chunks = (
        [sequences[:1]]
        if not use_seq
        else [sequences[i : i + batch_size] for i in range(0, len(sequences), batch_size)]
    )
    out = []
    with torch.no_grad():
        for chunk in chunks:
            b = len(chunk)
            seq_tokens = None
            if use_seq:
                seq_tokens = torch.tensor([[C.SEQUENCE_VOCAB.index(a) for a in s] for s in chunk], device=device)
            x, _, _ = core.forward_encoder(
                coords_t.expand(b, -1, -1, -1),
                mask.expand(b, -1),
                residue_index.expand(b, -1),
                seq_tokens=seq_tokens,
                mask_ratio=0.0,
            )
            out.append(x[:, 1:].mean(dim=1).cpu().numpy())
    pooled = np.concatenate(out, axis=0)
    return np.repeat(pooled, len(sequences), axis=0) if not use_seq else pooled


def embed_one(model, coords: np.ndarray, sequence: str, device: str) -> np.ndarray:
    """Mean-pooled embedding of a single (backbone, sequence) pair -- one row per protein, not per variant."""
    return embed(model, coords, [sequence], device)[0]
