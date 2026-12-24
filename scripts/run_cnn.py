"""Learnable no-pretraining baseline: a small 1D CNN over one-hot residues, trained per task, then probed as usual.

    python scripts/run_cnn.py [--only DATASET ...] [--out data/pz_cnn] [--channels 128] [--epochs 30]

Each residue is one-hot encoded (20 amino acids + one channel for anything else) and read by two convolutions, so the
encoder sees local k-mers rather than composition alone: a per-residue MLP followed by mean pooling would be a linear
re-parameterisation of the amino-acid composition and could not learn anything beyond it. Pooling is a mean over real
residues only, so the within-batch padding never enters an embedding and no protein is padded to a global length.

The encoder is trained end-to-end on the task's train split with a linear head (the epoch is chosen on validation),
then frozen; its pooled embeddings are written in ``finetune.py --embed_cache`` format and handed to
``scripts/paper_probe.py --standardize``, the same probe every other model in the paper gets. Unlike the pre-trained
models, this encoder sees the task's training labels, so it is a no-pre-training control rather than a floor.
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
PAD = -1


def encode(seq: str):
    """Residue indices of the first MAX_LEN residues; anything outside the 20 standard letters gets its own index."""
    import torch

    index = {a: i for i, a in enumerate(AA)}
    return torch.tensor([index.get(a, len(AA)) for a in seq[:MAX_LEN]], dtype=torch.long)


def collate(batch):
    """Pad a batch of (residue indices, label) to its own longest sequence; padded positions are marked by PAD."""
    import torch

    xs, ys = zip(*batch, strict=True)
    n = max(len(x) for x in xs)
    x = torch.full((len(xs), n), PAD, dtype=torch.long)
    for i, s in enumerate(xs):
        x[i, : len(s)] = s
    return x, torch.stack(ys)


def build(channels: int, n_out: int):
    """Two convolutions over the one-hot sequence, masked mean pooling, and a linear head."""
    import torch
    from torch import nn

    class Net(nn.Module):
        """One-hot -> conv -> conv -> masked mean -> linear."""

        def __init__(self):
            super().__init__()
            self.convs = nn.ModuleList(
                [nn.Conv1d(len(AA) + 1, channels, 5, padding=2), nn.Conv1d(channels, channels, 5, padding=2)]
            )
            self.head = nn.Linear(channels, n_out)

        def embed(self, x):
            """Mean of the convolution output over the real residues of each sequence, padding excluded."""
            mask = (x != PAD).unsqueeze(1)
            h = torch.nn.functional.one_hot(x.clamp(min=0), len(AA) + 1).float().transpose(1, 2)
            for conv in (
                self.convs
            ):  # re-masked after every layer: a padded position holds the bias otherwise, and the next kernel reads it
                h = torch.nn.functional.gelu(conv(h * mask)) * mask
            return h.sum(2) / mask.sum(2)

        def forward(self, x):
            """Head applied to the pooled embedding."""
            return self.head(self.embed(x))

    return Net()


def score(task: str, y, pred):
    """Validation metric: Pearson for regression, F1max for multi-label, MCC for classification."""
    import numpy as np
    from paper_probe import f1max
    from sklearn.metrics import matthews_corrcoef

    if task == "regression":
        return float(np.corrcoef(np.ravel(y), np.ravel(pred))[0, 1])
    if task == "multilabel":
        return f1max(y, pred)
    return float(matthews_corrcoef(y, pred))


def main():
    """Train, freeze and probe the CNN on every dataset."""
    import torch
    from run_miae_overnight import DATASETS, dataset_class, log
    from torch.utils.data import DataLoader
    from torch_geometric.data import Data

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--out", type=Path, default=REPO / "data/pz_cnn")
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for name in args.only or list(DATASETS):
        task, splits, extra = DATASETS[name]
        cache = args.out / "cnn" / name
        out = args.out / "cnn" / f"paper_z_{name}.json"
        if out.exists():
            log(f"{name}: done")
            continue
        cache.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(args.seed)
        data = {}
        for split in splits:
            ds = dataset_class(name)(split, processed_name="processed_raw")
            keep = (lambda y: y.float()) if task == "multilabel" else (lambda y: y.flatten()[0])
            data[split] = [(encode(d.seq), keep(d.y)) for d in ds]
        if task == "regression":
            data = {s: [(x, y.float()) for x, y in v] for s, v in data.items()}
            n_out, loss_fn = 1, torch.nn.MSELoss()
        elif task == "multilabel":
            n_out, loss_fn = len(data["train"][0][1]), torch.nn.BCEWithLogitsLoss()
        else:
            data = {s: [(x, y.long()) for x, y in v] for s, v in data.items()}
            n_out = 1 + max(int(y) for v in data.values() for _, y in v)
            loss_fn = torch.nn.CrossEntropyLoss()
        net = build(args.channels, n_out).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=args.lr)
        train_loader = DataLoader(data["train"], args.batch_size, shuffle=True, collate_fn=collate)
        best, best_state, bad = -float("inf"), None, 0
        for epoch in range(args.epochs):
            net.train()
            for x, y in train_loader:
                opt.zero_grad()
                pred = net(x.to(device))
                loss = loss_fn(pred.squeeze(-1) if task == "regression" else pred, y.to(device))
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                preds = [net(x.to(device)).cpu() for x, _ in DataLoader(data["val"], 256, collate_fn=collate)]
            pred = torch.cat(preds)
            if task == "regression":
                pred = pred.squeeze(-1)
            elif task == "multilabel":
                pred = pred.sigmoid()
            else:
                pred = pred.argmax(1)
            val = score(task, torch.stack([y for _, y in data["val"]]).numpy(), pred.numpy())
            log(f"{name} epoch {epoch} val {val:.4f}")
            if val > best:
                best, bad = val, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        for split in splits:
            with torch.no_grad():
                emb = torch.cat(
                    [net.embed(x.to(device)).cpu() for x, _ in DataLoader(data[split], 256, collate_fn=collate)]
                )
            torch.save([Data(x=e, y=y) for e, (_, y) in zip(emb, data[split], strict=True)], cache / f"{split}.pt")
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
        log(f"{name} best val {best:.4f} -> {json.loads(out.read_text())}")


if __name__ == "__main__":
    main()
