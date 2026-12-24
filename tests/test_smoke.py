import importlib
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch, Data

from step.models import DenoiseModel
from step.utils import device_batch

SNAPSHOT = Path(__file__).parent / "snapshots" / "baseline.pt"

# Model configurations under test: constructor defaults (original architecture, random-walk PE),
# train.py defaults (sequence PE) and the rotation-invariant model with edge-length features.
CONFIGS = {
    "legacy_rw": dict(pe="rw"),
    "seq": dict(pe="seq"),
    "invariant": dict(pe="seq", invariant=True, edge_dim=8),
    "transformer": dict(arch="transformer", pe="seq", invariant=True, edge_dim=8),
}
WALK_LENGTH = 8


def make_graph(n: int, seed: int) -> Data:
    torch.manual_seed(seed)
    x = torch.randint(0, 20, (n,))
    edge_index = torch.tensor(
        [[i, i + 1] for i in range(n - 1)] + [[i + 1, i] for i in range(n - 1)],
        dtype=torch.long,
    ).T
    return Data(
        x=x,
        pos=torch.rand(n, 3) * 10,
        pe=torch.rand(n, WALK_LENGTH),
        edge_index=edge_index,
        noise=torch.rand(n, 3),
        mask=torch.rand(n) < 0.3,
        orig_x=x.clone(),
    )


def make_batch(seed: int = 0) -> Batch:
    return Batch.from_data_list([make_graph(20, seed), make_graph(13, seed + 1)])


def make_model(config: str, **kwargs) -> DenoiseModel:
    torch.manual_seed(0)
    return DenoiseModel(
        hidden_dim=64, pe_dim=4, pos_dim=8, num_layers=2, heads=2, walk_length=WALK_LENGTH, **CONFIGS[config], **kwargs
    )


def run_training(model: DenoiseModel, seed: int = 0, steps: int = 20) -> tuple[list[float], Batch]:
    """Run AdamW steps; return (losses, forward output of the last step).

    forward() clones the batch, so capture the step output with a hook.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = []
    outputs = []
    forward = model.forward

    def capture(batch):
        out = forward(batch)
        outputs.append(out)
        return out

    model.forward = capture
    model.train()
    try:
        for _ in range(steps):
            batch = make_batch(seed)
            opt.zero_grad()
            loss = model.training_step(batch, 0)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
    finally:
        model.forward = forward
    return losses, outputs[-1]


def test_import_everything():
    for name in [
        "step",
        "step.data",
        "step.data.datamodules",
        "step.data.datasets",
        "step.data.parsers",
        "step.data.samplers",
        "step.data.transforms",
        "step.data.utils",
        "step.models",
        "step.models.denoise",
        "step.models.downstream",
        "step.utils",
        "step.utils.tracking",
        "step.utils.cli",
        "step.utils.optim",
    ]:
        importlib.import_module(name)
    importlib.import_module("torch_geometric")
    importlib.import_module("lightning.pytorch")


@pytest.mark.parametrize("config", CONFIGS)
def test_forward_pass(config):
    batch = make_batch()
    model = make_model(config, predict_all=True)
    model.eval()
    inp = batch
    with torch.no_grad():
        out = model.forward(batch)
    total = out.x.shape[0]
    assert out.type_pred.shape == (total, 20)
    assert out.noise_pred.shape == (total, 3)
    # BUG-2 guard: forward must not mutate the input batch (x stays long ids).
    assert inp.x.dtype == torch.long
    assert "type_pred" not in inp


@pytest.mark.parametrize("config", CONFIGS)
def test_predict_step(config):
    """predict_step produces the frozen per-graph embeddings consumed by finetune.py."""
    batch = make_batch()
    model = make_model(config)
    model.eval()
    with torch.no_grad():
        out = model.predict_step(batch, 0)
    assert out.aggr_x.shape[0] == batch.num_graphs
    assert torch.isfinite(out.aggr_x).all()


@pytest.mark.parametrize("config", CONFIGS)
def test_training_step(config):
    batch = make_batch()
    model = make_model(config)
    loss = model.training_step(batch, 0)
    assert torch.isfinite(loss).item()
    assert loss.item() < 10.0


@pytest.mark.parametrize("config", CONFIGS)
def test_loss_decreases(config):
    model = make_model(config)
    losses, _ = run_training(model)
    assert all(torch.isfinite(torch.tensor(loss)).item() for loss in losses)
    assert losses[-1] < losses[0]


def test_invariant_model_rotation():
    """Invariant model: embeddings are rotation-invariant and noise predictions rotate with the input."""
    model = make_model("invariant", attn_type="multihead")
    model.eval()
    batch = make_batch()
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(0)))
    rotated = batch.clone()
    rotated.pos = batch.pos @ q.T
    with torch.no_grad():
        out = model.forward(batch)
        out_rot = model.forward(rotated)
    assert torch.allclose(out.x, out_rot.x, atol=1e-4)
    assert torch.allclose(out.noise_pred @ q.T, out_rot.noise_pred, atol=1e-4)


def make_protein(n: int, seed: int) -> Data:
    """Random-walk CA trace with radius-graph edges."""
    g = torch.Generator().manual_seed(seed)
    pos = (torch.randn(n, 3, generator=g) * 2.2).cumsum(0)
    edge_index = (torch.cdist(pos, pos) < 10).fill_diagonal_(False).nonzero().T
    return Data(x=torch.randint(0, 20, (n,), generator=g), pos=pos, edge_index=edge_index)


def embed(model: DenoiseModel, *graphs: Data) -> torch.Tensor:
    """Pooled embedding of the first graph, as finetune.py would compute it in a batch of ``graphs``."""
    with torch.no_grad():
        return model.predict_step(Batch.from_data_list([g.clone() for g in graphs]), 0).aggr_x[0]


def test_transformer_ignores_batch_neighbours():
    """A protein's embedding must not depend on what it is padded against (PyG's Performer fails this by 2%)."""
    model = make_model("transformer").eval()
    short, long = make_protein(50, 1), make_protein(600, 2)
    torch.testing.assert_close(embed(model, short), embed(model, short, long), atol=1e-5, rtol=1e-4)


def test_transformer_symmetries():
    """Rotation and translation leave embeddings unchanged; a mirror image must change them."""
    model = make_model("transformer").eval()
    protein = make_protein(60, 3)
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(0)))
    q = q * torch.det(q).sign()  # a proper rotation
    moved, mirrored = protein.clone(), protein.clone()
    moved.pos = protein.pos @ q.T + 5.0
    mirrored.pos = protein.pos * torch.tensor([1.0, 1.0, -1.0])
    torch.testing.assert_close(embed(model, protein), embed(model, moved), atol=1e-4, rtol=1e-3)
    assert (embed(model, protein) - embed(model, mirrored)).abs().max() > 1e-3


def test_transformer_gradients_and_layers():
    """Very uneven lengths give finite gradients that reach the pair bias; checkpointing changes nothing."""
    grads = []
    for grad_checkpoint in (False, True):
        model = make_model("transformer", grad_checkpoint=grad_checkpoint, dropout=0.0).train()
        batch = Batch.from_data_list([make_protein(5, 1), make_protein(300, 2)])
        batch.noise, batch.orig_x = torch.randn_like(batch.pos), batch.x.clone()
        batch.mask = torch.arange(batch.num_nodes) % 7 == 0
        model.training_step(batch, 0).backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert model.transformer.dist_bias.weight.grad.abs().sum() > 0
        assert model.transformer.sep_bias.weight.grad.abs().sum() > 0
        grads.append(model.transformer.blocks[0].qkv.weight.grad)
    torch.testing.assert_close(*grads)

    model = model.eval()
    model.layer_embeddings = True
    with torch.no_grad():
        out = model.predict_step(Batch.from_data_list([make_protein(30, 1)]), 0)
    assert out.layer_x.shape == (1, model.hparams.num_layers + 1, model.hparams.hidden_dim)
    torch.testing.assert_close(out.layer_x[:, -1], out.aggr_x.half())


def test_constructor_validation():
    with pytest.raises(ValueError):
        DenoiseModel(hidden_dim=64, pe_dim=32, pos_dim=32)
    with pytest.raises(ValueError):
        DenoiseModel(invariant=True, edge_dim=0)
    with pytest.raises(ValueError):
        DenoiseModel(pe="seq", pe_dim=63)


@pytest.fixture(scope="session")
def snapshot_data():
    snap = {}
    for config in CONFIGS:
        losses, batch = run_training(make_model(config), seed=1234)
        snap[config] = {
            "final_loss": float(losses[-1]),
            "noise_pred_mean": float(batch.noise_pred.detach().mean()),
            "type_pred_mean": float(batch.type_pred.detach().mean()),
        }
    if SNAPSHOT.exists():
        ref = torch.load(SNAPSHOT, weights_only=True)
        for config in snap:
            for k in snap[config]:
                assert torch.allclose(
                    torch.tensor(snap[config][k]), torch.tensor(ref[config][k]), rtol=1e-4, atol=1e-4
                ), f"{config}/{k}"
        return snap
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(snap, SNAPSHOT)
    return snap


def test_seed_snapshot(snapshot_data):
    for config in CONFIGS:
        assert snapshot_data[config]["final_loss"] > 0


def test_transforms_compose():
    """Transforms must be instantiable and compose (pyg BaseTransform.forward abstract)."""
    from torch_geometric.transforms import Compose

    from step.data.transforms import MaskType, MaskTypeAnkh, MaskTypeBERT, PosNoise

    torch.manual_seed(0)
    n = 40
    x = torch.randint(0, 20, (n,))
    edges = torch.tensor([[0, 1], [1, 0]])
    out = Compose([PosNoise(0.5), MaskType(0.15)])(Data(x=x.clone(), pos=torch.rand(n, 3), edge_index=edges))
    assert out.noise.shape == (n, 3)
    for transform in (MaskType(0.15), MaskTypeAnkh(0.15), MaskTypeBERT(0.15, mask_prob=1.0, mut_prob=0.0)):
        out = transform(Data(x=x.clone(), pos=torch.rand(n, 3), edge_index=edges))
        name = type(transform).__name__
        assert out.mask.dtype == torch.bool and out.mask.shape == (n,), name
        assert out.mask.any(), name
        assert torch.equal(out.orig_x, x), name  # full-length ground truth
        assert set(out.x[out.mask].tolist()) == {20}, name
        assert torch.equal(out.x[~out.mask], x[~out.mask]), name


def test_mask_type_ankh():
    """MaskTypeAnkh: exact quota, one node per class first, deterministic under torch.manual_seed."""
    from step.data.transforms import MaskTypeAnkh

    def run(seed, x):
        torch.manual_seed(seed)
        return MaskTypeAnkh(0.15)(Data(x=x.clone()))

    torch.manual_seed(0)
    x = torch.randint(0, 20, (200,))
    a, b = run(1, x), run(1, x)
    assert torch.equal(a.mask, b.mask)
    assert int(a.mask.sum()) == 30
    assert set(a.orig_x[a.mask].tolist()) == set(x.tolist())
    # Fewer residue types than the quota: the rest is filled from unmasked nodes.
    few = run(0, torch.randint(0, 5, (100,)))
    assert int(few.mask.sum()) == 15


def test_masks_survive_batching():
    """Boolean masks and full-length orig_x stay aligned with nodes after collation."""
    from step.data.transforms import MaskTypeAnkh, MaskTypeBERT

    torch.manual_seed(0)
    for transform in (MaskTypeAnkh(0.2), MaskTypeBERT(0.2)):
        graphs = [transform(Data(x=torch.randint(0, 20, (n,)))) for n in (30, 40)]
        batch = Batch.from_data_list(graphs)
        assert torch.equal(batch.mask, torch.cat([g.mask for g in graphs]))
        assert torch.equal(batch.orig_x, torch.cat([g.orig_x for g in graphs]))
        assert batch.orig_x.shape[0] == batch.num_nodes


def test_graph_transforms():
    """graph_transforms builds radius edges, plus RandomWalkPE only for pe == "rw"."""
    from torch_geometric.transforms import Compose

    from step.data.transforms import graph_transforms

    torch.manual_seed(0)
    data = Data(x=torch.randint(0, 20, (50,)), pos=torch.rand(50, 3) * 30)
    rw = Compose(graph_transforms(10, "rw", walk_length=WALK_LENGTH))(data.clone())
    assert rw.edge_index.shape[1] > 0
    assert rw.pe.shape == (50, WALK_LENGTH)
    seq = Compose(graph_transforms(10, "seq"))(data.clone())
    assert "pe" not in seq
    assert torch.equal(seq.edge_index, rw.edge_index)


def test_classification_step():
    """Classification head must reduce the node dim before CE/metrics (BUG-6)."""
    from step.models.downstream import ClassificationModel

    torch.manual_seed(0)
    graphs = [Data(x=torch.randn(8), y=cls) for cls in (0, 1, 2, 3)]
    batch = Batch.from_data_list(graphs)
    model = ClassificationModel(num_classes=5, hidden_dim=8, dropout=0.0)
    model.train()
    out = model.shared_step(batch, 0, step_name="train")
    loss = out["loss"]
    assert torch.isfinite(loss).item()
    assert loss.item() < 10.0
    epoch = model.stage_metrics("train").compute()
    for key in ("train/acc", "train/auc", "train/mcc"):
        assert torch.isfinite(epoch[key]).item(), key


def test_downstream_metrics_are_epoch_level():
    """Correlations/AUROC are computed over the whole split, not averaged over batches (splits can be sorted)."""
    from scipy.stats import spearmanr
    from torchmetrics.functional import auroc

    from step.models.downstream import ClassificationModel, HomologyModel, RegressionModel

    torch.manual_seed(0)
    # Regression split sorted by target, in batches: within-batch Spearman is ~0, the dataset-level one is high
    y = torch.sort(torch.randn(64)).values
    model = RegressionModel(hidden_dim=8, dropout=0.0).eval()
    preds = []
    for chunk in y.split(16):
        batch = Batch.from_data_list([Data(x=torch.randn(4), y=v) for v in chunk])
        with torch.no_grad():
            model.linear(torch.zeros(1, 4))  # materialise the lazy layer
        # make the "prediction" the target plus noise, independent of the model
        p = chunk + 0.5 * torch.randn_like(chunk)
        model._log_epoch_metrics("test", p, chunk, len(chunk))
        preds.append(p)
    epoch = model.stage_metrics("test").compute()
    assert abs(epoch["test/spearman"].item() - spearmanr(torch.cat(preds), y).statistic) < 1e-5

    # Classification split sorted by label: one class per batch would make per-batch AUROC meaningless
    clf = ClassificationModel(num_classes=3, hidden_dim=8, dropout=0.0)
    labels = torch.arange(3).repeat_interleave(10)
    logits = torch.randn(30, 3) + 2 * torch.nn.functional.one_hot(labels, 3)
    for lg, lb in zip(logits.split(10), labels.split(10), strict=True):
        clf._log_epoch_metrics("val", lg, lb, len(lb))
    epoch = clf.stage_metrics("val").compute()
    assert torch.isclose(epoch["val/auc"], auroc(logits, labels, "multiclass", num_classes=3, average="weighted"))
    assert torch.isclose(epoch["val/acc"], (logits.argmax(1) == labels).float().mean())

    # Homology keeps separate metrics per test set
    homology = HomologyModel(num_classes=3)
    for stage in ("train", "val", "test_fold", "test_superfamily", "test_family"):
        assert homology.stage_metrics(stage).prefix == f"{stage}/"


def test_mlflow_logging(tmp_path, monkeypatch):
    """A short fit logs the model hyperparameters and step losses to the MLflow store."""
    import lightning.pytorch as pl
    import mlflow
    from torch_geometric.loader import DataLoader

    from step.utils import mlflow_logger

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    logger = mlflow_logger("smoke")
    model = make_model("seq")
    loader = DataLoader([make_graph(n, seed) for seed, n in enumerate((20, 13, 17, 9))], batch_size=2)
    trainer = pl.Trainer(
        accelerator="cpu",
        max_steps=2,
        logger=logger,
        log_every_n_steps=1,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model, loader)
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["smoke"])
    assert len(runs) == 1
    run = runs.iloc[0]
    assert run["status"] == "FINISHED"
    assert run["params.pe"] == "seq" and run["params.hidden_dim"] == "64"
    assert run["metrics.train/loss_step"] > 0


def test_downstream_dataset_missing_raw_files(tmp_path, monkeypatch):
    """Downstream datasets never download implicitly; a missing raw file names the command that fetches it."""
    from step.data.datasets import FluorescenceDataset

    monkeypatch.setattr(FluorescenceDataset, "root", str(tmp_path / "fluorescence"))
    with pytest.raises(FileNotFoundError, match="fluorescence_train.json") as err:
        FluorescenceDataset("train")
    assert "python scripts/download_downstream.py fluorescence" in str(err.value)


M_JANNASCHII = Path(__file__).parents[1] / "data" / "m_jannaschii" / "raw" / "m_jannaschii"


@pytest.mark.skipif(not M_JANNASCHII.exists(), reason="needs the m_jannaschii foldcomp database in data/")
def test_deeploc_dataset(tmp_path, monkeypatch):
    """DeepLocDataset builds one graph per json record, from structures stored as foldcomp bytes in one HDF5 file."""
    import json

    import foldcomp
    import h5py
    import numpy as np

    from step.data.datasets import DeepLocDataset
    from step.data.parsers import ProtStructure
    from step.data.utils import extract_uniprot_id

    raw = tmp_path / "deeploc" / "raw"
    raw.mkdir(parents=True)
    expected = {}
    with foldcomp.open(str(M_JANNASCHII), decompress=False) as db, h5py.File(raw / "deeploc_structures.h5", "w") as h5:
        for i in range(8):
            fcz = db[i]
            title, pdb = foldcomp.decompress(fcz)
            acc = extract_uniprot_id(title)
            h5.create_dataset(acc, data=np.frombuffer(fcz, dtype=np.uint8))
            expected[acc] = ProtStructure(pdb)  # the decompress + PDB parse path the other datasets use
    accs = list(expected)
    split_accs = {"train": accs[:4], "valid": accs[4:6], "test": accs[6:]}
    for split, ids in split_accs.items():
        records = [dict(id=acc, label=(3 * i) % 10, location="x") for i, acc in enumerate(ids)]
        (raw / f"deeploc_{split}.json").write_text(json.dumps(records))

    monkeypatch.setattr(DeepLocDataset, "root", str(tmp_path / "deeploc"))
    for split, name in (("train", "train"), ("val", "valid"), ("test", "test")):
        ds = DeepLocDataset(split)
        assert len(ds) == len(split_accs[name])
        for i, graph in enumerate(ds):
            assert graph.id == split_accs[name][i]
            assert graph.y.dtype == torch.long and graph.y.numel() == 1
            assert int(graph.y) == (3 * i) % 10
            ref = Data(**expected[graph.id].get_graph())
            assert graph.seq == expected[graph.id].get_sequence() and len(graph.seq) == graph.num_nodes
            assert graph.x.dtype == torch.long and torch.equal(graph.x, ref.x)
            assert graph.pos.dtype == torch.float32 and torch.allclose(graph.pos, ref.pos, atol=1e-3)


def test_deeploc_missing_raw_files(tmp_path, monkeypatch):
    """DeepLoc's error points at the build script, not at W&B."""
    from step.data.datasets import DeepLocDataset

    monkeypatch.setattr(DeepLocDataset, "root", str(tmp_path / "deeploc"))
    with pytest.raises(FileNotFoundError, match="scripts/build_deeploc.py"):
        DeepLocDataset("train")


def test_meltome_dataset(tmp_path, monkeypatch):
    """MeltomeDataset builds one regression graph per json record from CA coordinates stored in one HDF5 file."""
    import json

    import h5py
    import numpy as np

    from step.data.datasets import MeltomeDataset

    raw = tmp_path / "meltome" / "raw"
    raw.mkdir(parents=True)
    rng = np.random.default_rng(0)
    seqs = {"P1": "MKVLA", "P2": "GGSAC", "P3": "WYHEND", "P4": "MM"}
    coords = {acc: rng.normal(size=(len(seq), 3)).astype(np.float32) for acc, seq in seqs.items()}
    with h5py.File(raw / "meltome_structures.h5", "w") as h5:
        for acc, ca in coords.items():
            h5.create_dataset(acc, data=ca)
    split_accs = {"train": ["P1", "P2"], "valid": ["P3"], "test": ["P4"]}
    sp = {"P1": 3, "P2": -1, "P3": 11, "P4": 0}  # -1: a human cell line, no species class
    for split, ids in split_accs.items():
        records = [dict(id=a, y=40.0 + 3.5 * i, species=sp[a], sequence=seqs[a]) for i, a in enumerate(ids)]
        (raw / f"meltome_{split}.json").write_text(json.dumps(records))

    monkeypatch.setattr(MeltomeDataset, "root", str(tmp_path / "meltome"))
    for split, name in (("train", "train"), ("val", "valid"), ("test", "test")):
        ds = MeltomeDataset(split)
        assert len(ds) == len(split_accs[name])
        for i, graph in enumerate(ds):
            acc = split_accs[name][i]
            assert graph.id == acc and graph.seq == seqs[acc] and graph.num_nodes == len(seqs[acc])
            assert graph.y.dtype == torch.float32 and abs(float(graph.y) - (40.0 + 3.5 * i)) < 1e-5
            assert graph.x.dtype == torch.long and torch.allclose(graph.pos, torch.from_numpy(coords[acc]))

    from step.data.datasets import MeltomeSpeciesDataset

    monkeypatch.setattr(MeltomeSpeciesDataset, "root", str(tmp_path / "meltome_species"))
    train, valid = MeltomeSpeciesDataset("train"), MeltomeSpeciesDataset("val")
    assert [g.id for g in train] == ["P1"] and train[0].y.dtype == torch.long and int(train[0].y) == 3
    assert [int(g.y) for g in valid] == [11]  # the cell line P2 is left out, and the regression files are untouched


def test_meltome_missing_raw_files(tmp_path, monkeypatch):
    """Meltome's error points at its build script."""
    from step.data.datasets import MeltomeDataset

    monkeypatch.setattr(MeltomeDataset, "root", str(tmp_path / "meltome"))
    with pytest.raises(FileNotFoundError, match="scripts/build_meltome.py"):
        MeltomeDataset("train")


def test_meltome_read_dataset(monkeypatch):
    """The paper's table gets accessions from the HF table; a sequence or Tm that disagrees must fail loudly."""
    import pandas as pd

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))  # it imports build_deeploc
    build = _load_script("build_meltome")
    hf = pd.DataFrame(
        {
            "seq_id": ["P1_Mus_musculus_lysate", "P1_Mus_musculus_cells", "P9_Homo_sapiens_K562", "P2_Danio_rerio_x"],
            "sequence": ["AAA", "AAA", "AAA", "CCC"],
            "target": [40.0, 50.0, 45.0, 60.0],
        }
    )
    paper = pd.DataFrame(
        {
            "sequence": ["AAA", "CCC"],
            "Tm": [45.0, 60.0],
            "split": ["val", "test"],
            "label": [float("nan"), 8.0],
        }
    )
    df = build.read_dataset(paper, hf).set_index("sequence")
    assert (
        df.loc["AAA", "accs"] == ["P1", "P9"] and df.loc["AAA", "split"] == "valid" and df.loc["AAA", "species"] == -1
    )
    assert df.loc["CCC", "species"] == 8 and df.loc["CCC", "y"] == 60.0
    with pytest.raises(AssertionError, match="Tm differs"):
        build.read_dataset(paper.assign(Tm=[44.0, 60.0]), hf)
    with pytest.raises(AssertionError, match="not in the HF table"):
        build.read_dataset(paper.assign(sequence=["AAA", "GGG"]), hf)


def test_paper_probe():
    """paper_probe recovers a linear signal (high Pearson / MCC) and scores noise near zero, on val and test."""
    import numpy as np

    build = _load_script("paper_probe")
    rng = np.random.default_rng(0)

    def split(n, signal=True):
        x = rng.normal(size=(n, 8)).astype(np.float32)
        return x, (x[:, 0] if signal else rng.normal(size=n)).astype(np.float32)

    res = build.probe(split(500), split(200), split(200), "regression")
    assert res["val/pearson"] > 0.95 and res["test/pearson"] > 0.95 and res["metric"] == "pearson"
    assert abs(build.probe(split(500, False), split(200, False), split(200, False), "regression")["val/pearson"]) < 0.3

    def classes(n, signal=True):
        x, y = split(n)
        return x, (y > 0).astype(int) if signal else rng.integers(0, 2, n)

    res = build.probe(classes(500), classes(200), classes(200), "classification")
    assert res["val/mcc"] > 0.8 and res["metric"] == "mcc"
    assert (
        abs(build.probe(classes(500, False), classes(200, False), classes(200, False), "classification")["val/mcc"])
        < 0.3
    )

    def multilabel(n, signal=True):
        x, _ = split(n)
        y = np.stack([x[:, 0] > 0, x[:, 1] > 0, np.zeros(n, bool)], axis=1).astype(int)  # the third label never occurs
        return x, y if signal else rng.integers(0, 2, y.shape) * np.array([1, 1, 0])

    res = build.probe(multilabel(500), multilabel(200), multilabel(200), "multilabel")
    assert 0.5 < res["val/mcc"] < 0.7  # two labels near 1, the empty one counted as 0: (1 + 1 + 0) / 3
    assert (
        abs(
            build.probe(multilabel(500, False), multilabel(200, False), multilabel(200, False), "multilabel")[
                "val/mcc"
            ]
        )
        < 0.2
    )
    with pytest.raises(ValueError):
        build.probe(split(5), split(5), split(5), "ranking")


def test_tsuboyama_dataset(tmp_path, monkeypatch):
    """TsuboyamaDataset gives each variant its wild type's coordinates and its own residue types."""
    import json

    import h5py
    import numpy as np

    from step.data.datasets import TsuboyamaDataset

    raw = tmp_path / "tsuboyama" / "raw"
    raw.mkdir(parents=True)
    coords = {
        "A_X": np.arange(12, dtype=np.float32).reshape(4, 3),
        "B_Y": -np.arange(9, dtype=np.float32).reshape(3, 3),
    }
    with h5py.File(raw / "tsuboyama_structures.h5", "w") as h5:
        for source, ca in coords.items():
            h5.create_dataset(source, data=ca)
    recs = {
        "train": [dict(id="P0", source="A_X", mutant="M1K", y=-1.5, sequence="KVLA")],
        "valid": [dict(id="P1", source="B_Y", mutant="G1W:S2C", y=0.25, sequence="WCA")],
        "test": [dict(id="P2", source="A_X", mutant="A4C", y=2.0, sequence="MVLC")],
    }
    for split, records in recs.items():
        (raw / f"tsuboyama_{split}.json").write_text(json.dumps(records))
    monkeypatch.setattr(TsuboyamaDataset, "root", str(tmp_path / "tsuboyama"))
    for split, name in (("train", "train"), ("val", "valid"), ("test", "test")):
        (graph,) = TsuboyamaDataset(split)
        rec = recs[name][0]
        assert graph.id == rec["id"] and graph.seq == rec["sequence"] and graph.source == rec["source"]
        assert graph.y.dtype == torch.float32 and abs(float(graph.y) - rec["y"]) < 1e-6
        assert torch.equal(graph.pos, torch.from_numpy(coords[rec["source"]])) and graph.x.shape == (
            len(rec["sequence"]),
        )


def _write_raw_fixture(raw, prefix, records, coords):
    """A raw directory like scripts/rawio.write_raw makes."""
    import json

    import h5py

    raw.mkdir(parents=True)
    with h5py.File(raw / f"{prefix}_structures.h5", "w") as h5:
        for key, ca in coords.items():
            h5.create_dataset(key, data=ca)
    for split, recs in records.items():
        (raw / f"{prefix}_{split}.json").write_text(json.dumps(recs))


def test_gb1_deeploc2_scope40_datasets(tmp_path, monkeypatch):
    """GB1, DeepLoc 2.0 (multi-label and binary) and SCOPe40 (fold and superfamily) graphs carry the right labels."""
    import numpy as np

    from step.data.datasets import (
        DeepLoc2BinDataset,
        DeepLoc2Dataset,
        GB1Dataset,
        Scope40FoldDataset,
        Scope40SuperfamilyDataset,
    )

    ca = {k: np.arange(3 * n, dtype=np.float32).reshape(n, 3) for k, n in (("gb1", 4), ("P1", 3), ("d1a", 5))}
    split_names = {"train": "train", "val": "valid", "test": "test"}

    _write_raw_fixture(
        tmp_path / "gb1" / "raw",
        "gb1",
        {s: [dict(id=f"V{s}", source="gb1", mutant="M1K", y=0.5, sequence="KVLA")] for s in split_names.values()},
        {"gb1": ca["gb1"]},
    )
    monkeypatch.setattr(GB1Dataset, "root", str(tmp_path / "gb1"))
    (g,) = GB1Dataset("val")
    assert g.id == "Vvalid" and g.seq == "KVLA" and torch.equal(g.pos, torch.from_numpy(ca["gb1"]))

    labels = [1, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    _write_raw_fixture(
        tmp_path / "deeploc2" / "raw",
        "deeploc2",
        {s: [dict(id="P1", labels=labels, membrane=1, sequence="MKV")] for s in split_names.values()},
        {"P1": ca["P1"]},
    )
    monkeypatch.setattr(DeepLoc2Dataset, "root", str(tmp_path / "deeploc2"))
    monkeypatch.setattr(DeepLoc2BinDataset, "root", str(tmp_path / "deeploc2_bin"))
    (multi,), (binary,) = DeepLoc2Dataset("test"), DeepLoc2BinDataset("test")
    assert multi.y.tolist() == labels and multi.y.dtype == torch.float32
    assert int(binary.y) == 1 and binary.y.dtype == torch.long and binary.id == "P1"

    _write_raw_fixture(
        tmp_path / "scope40" / "raw",
        "scope40",
        {s: [dict(id="d1a", fold=7, superfamily=9, sequence="MKVLA")] for s in split_names.values()},
        {"d1a": ca["d1a"]},
    )
    monkeypatch.setattr(Scope40FoldDataset, "root", str(tmp_path / "scope40"))
    monkeypatch.setattr(Scope40SuperfamilyDataset, "root", str(tmp_path / "scope40_superfamily"))
    (fold,), (sf,) = Scope40FoldDataset("train"), Scope40SuperfamilyDataset("train")
    assert (int(fold.y), int(sf.y)) == (7, 9) and fold.y.dtype == torch.long and fold.num_nodes == 5


def test_gb1_mutations_and_deeploc2_checks(monkeypatch):
    """GB1 mutation strings are exact; DeepLoc 2.0's HF table must agree with the paper's row for row."""
    import pandas as pd

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    gb1 = _load_script("build_gb1")
    assert gb1.mutations("MVLA", "KVLC") == "M1K:A4C"
    assert gb1.mutations("MVLA", "MVLA") == ""  # the wild type itself is a variant of the dataset
    with pytest.raises(AssertionError):  # a different length
        gb1.mutations("MVLA", "MVL")

    dl = _load_script("build_deeploc2")
    labels = {c: [1, 0] for c in dl.LOCATIONS}
    paper = pd.DataFrame({"ID": ["a", "b"], "sequence": ["MK", "MV"], **labels, "split": ["train", "val"]})
    paper_bin = pd.DataFrame({"ID": ["a", "b"], "sequence": ["MK", "MV"], "label": [0, 1], "split": ["train", "val"]})
    hf = pd.DataFrame(
        {
            "ACC": ["P1", "P2"],
            "Sequence": ["MK", "MV"],
            "Membrane": [0.0, 1.0],
            **{c: [1.0, 0.0] for c in dl.LOCATIONS},
            "split": ["train", "val"],
        }
    )
    df = dl.read_dataset(paper, paper_bin, hf)
    assert (
        df.acc.tolist() == ["P1", "P2"] and df.split.tolist() == ["train", "valid"] and df.membrane.tolist() == [0, 1]
    )
    with pytest.raises(AssertionError, match="labels differ"):
        dl.read_dataset(paper, paper_bin, hf.assign(Cytoplasm=[0.0, 1.0]))
    with pytest.raises(AssertionError, match="splits differ"):
        dl.read_dataset(paper, paper_bin, hf.assign(split=["train", "test"]))


def test_tsuboyama_check_variants(monkeypatch):
    """A variant whose listed mutations are not where its sequence differs from the wild type fails loudly."""
    import pandas as pd

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))  # it imports build_deeploc
    build = _load_script("build_tsuboyama")
    df = pd.DataFrame(
        {
            "ID": ["P0", "P1"],
            "source": ["A_X", "A_X"],
            "mutant": ["M1K", "M1K:A4C"],
            "sequence": ["KVLA", "KVLC"],
        }
    )
    build.check_variants(df, {"A_X": "MVLA"})
    with pytest.raises(AssertionError, match="do not match"):
        build.check_variants(df.assign(mutant=["M1K", "M1K"]), {"A_X": "MVLA"})
    with pytest.raises(AssertionError, match="do not match"):
        build.check_variants(df.assign(mutant=["M1W", "M1K:A4C"]), {"A_X": "MVLA"})  # wrong residue at the right place


def test_deeploc_split_matching():
    """PEER records are matched to DeepLoc entries by sequence, through PEER's truncation of long sequences."""
    import importlib.util

    path = Path(__file__).parents[1] / "scripts" / "build_deeploc.py"
    spec = importlib.util.spec_from_file_location("build_deeploc", path)
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)

    long_seq = "M" + "A" * 600 + "C" * 600 + "W"
    deeploc = [
        dict(id="P1", location="Nucleus", membrane="U", test=False, sequence="MKV"),
        dict(id="P2", location="Cytoplasm-Nucleus", membrane="S", test=False, sequence=long_seq),
        dict(id="P3", location="Nucleus", membrane="U", test=False, sequence="MKV"),  # duplicate sequence
        dict(id="P4", location="Plastid", membrane="M", test=True, sequence="MLL"),
    ]
    peer = {
        "train": [("MKV", 6), (long_seq[:500] + long_seq[-500:], 1)],
        "valid": [("MKV", 6)],
        "test": [("MLL", 8)],
    }
    splits = build.match_splits(peer, deeploc)
    assert [r["id"] for r in splits["train"]] == ["P1", "P2"]
    assert [r["id"] for r in splits["valid"]] == ["P3"]
    assert splits["train"][1]["location"] == "Cytoplasm"
    assert splits["test"][0] == dict(id="P4", label=8, location="Plastid", membrane="M", sequence="MLL")
    with pytest.raises(AssertionError):  # a label that disagrees with DeepLoc's location
        build.match_splits({"train": [("MKV", 0)], "valid": [], "test": []}, deeploc[:1])


class ToyDownstreamDataset(list):
    """Stand-in for a downstream InMemoryDataset: a few random 'proteins' per split, transforms applied eagerly."""

    def __init__(self, split: str, transform=None, pre_transform=None, **kwargs):
        sizes = {"train": 12, "val": 4, "test": 5}[split]
        gen = torch.Generator().manual_seed(len(split))
        graphs = []
        for i in range(sizes):
            n = 8 + i % 5
            g = Data(x=torch.randint(0, 20, (n,), generator=gen), pos=torch.rand(n, 3, generator=gen) * 8, y=i % 3)
            for t in (pre_transform, transform):
                g = t(g) if t is not None else g
            graphs.append(g)
        super().__init__(graphs)


def save_toy_checkpoint(path: Path, config: str = "invariant") -> Path:
    """A Lightning-loadable checkpoint of a small DenoiseModel (radius 6, so the toy graphs have edges)."""
    import lightning

    model = make_model(config, radius=6)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": lightning.__version__,
        },
        path,
    )
    return path


def toy_datamodule(ckpt: Path, **kwargs):
    """A DownstreamDataModule over ToyDownstreamDataset, embedding with the checkpoint at ``ckpt``."""
    from step.data.datamodules import DownstreamDataModule

    class ToyDataModule(DownstreamDataModule):
        dataset_class = ToyDownstreamDataset

    return ToyDataModule(
        feature_extract_model=str(ckpt),
        feature_extract_model_source="checkpoint",
        num_workers=0,
        batch_size=4,
        **kwargs,
    )


def test_make_head():
    """--head picks an MLP or a linear probe."""
    from step.models.downstream import ClassificationModel, make_head

    assert isinstance(make_head("linear", 8, 3, 0.0), torch.nn.LazyLinear)
    assert isinstance(ClassificationModel(num_classes=3, head="linear").linear, torch.nn.LazyLinear)
    with pytest.raises(ValueError):
        make_head("transformer", 8, 3, 0.0)


@pytest.mark.parametrize("config", ["invariant", "legacy_rw", "transformer"])
def test_random_init_control(tmp_path, config):
    """The random-init encoder is seeded on its own, BatchNorm-calibrated, and shared by the fit and test stages."""
    ckpt = save_toy_checkpoint(tmp_path / "toy.ckpt", config)
    dms = []
    for global_seed in (1, 2):
        torch.manual_seed(global_seed)  # stands in for the head seed
        dm = toy_datamodule(ckpt, random_init=True, random_init_seed=7, bn_calib_batches=2)
        dm.setup("fit")
        dms.append(dm)
    a, b = (dict(dm.model.state_dict()) for dm in dms)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    pretrained = torch.load(ckpt, weights_only=False)["state_dict"]
    weight = next(k for k in pretrained if k.endswith("weight") and pretrained[k].dim() == 2)
    assert not torch.equal(a[weight], pretrained[weight])
    bns = [m for m in dms[0].model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    assert bool(bns) == (config != "transformer")  # no BatchNorm there: calibration is a no-op, not a crash
    assert all(not torch.allclose(bn.running_var, torch.ones_like(bn.running_var)) for bn in bns)
    assert all(bn.num_batches_tracked == 2 and bn.momentum == 0.1 and not bn.training for bn in bns)
    model = dms[0].model
    dms[0].setup("test")
    assert dms[0].model is model  # the test split is embedded by the same network as train


def test_calibrate_bn_pretrained(tmp_path):
    """--calibrate_bn resets a checkpoint's BatchNorm stats from train batches, keeps its weights, keys its cache."""
    ckpt = save_toy_checkpoint(tmp_path / "toy.ckpt")
    pretrained = torch.load(ckpt, weights_only=False)["state_dict"]
    dm = toy_datamodule(ckpt, calibrate_bn=True, bn_calib_batches=2, embed_cache=str(tmp_path / "cache"))
    dm.setup("fit")
    state = dm.model.state_dict()
    params = dict(dm.model.named_parameters())
    assert params and all(torch.equal(p.detach(), pretrained[k]) for k, p in params.items())
    bns = [m for m in dm.model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    assert bns and all(bn.num_batches_tracked == 2 for bn in bns)
    assert any(not torch.equal(state[k], pretrained[k]) for k in state if k.endswith("running_var"))
    assert dm._cache_key()["calibrate_bn"] is True
    assert toy_datamodule(ckpt)._cache_key() == {}
    # embeddings already cached: no calibration pass (concurrent probes of one checkpoint share a GPU)
    cached = toy_datamodule(ckpt, calibrate_bn=True, bn_calib_batches=2, embed_cache=str(tmp_path / "cache"))
    cached.setup("fit")
    assert all(
        torch.equal(v, pretrained[k]) for k, v in cached.model.state_dict().items() if k.endswith("running_var")
    )


def test_embedding_standardization(tmp_path):
    """Embeddings are z-scored with the train split's statistics, and the cache holds them unstandardized."""
    ckpt = save_toy_checkpoint(tmp_path / "toy.ckpt")
    cache = tmp_path / "cache"
    dm = toy_datamodule(ckpt, embed_cache=str(cache))
    dm.setup("fit")
    dm.setup("test")
    train = torch.stack([d.x for d in dm.train])
    assert torch.allclose(train.mean(0), torch.zeros(train.shape[1]), atol=1e-5)
    assert torch.allclose(train.std(0), torch.ones(train.shape[1]), atol=1e-4)
    mean, std = dm.embed_stats
    raw_test = torch.stack([d.x for d in torch.load(cache / "test.pt", weights_only=False)])
    assert torch.allclose(torch.stack([d.x for d in dm.test]), (raw_test - mean) / std, atol=1e-5)
    # a test-only setup still standardizes with train statistics
    test_only = toy_datamodule(ckpt, embed_cache=str(cache))
    test_only.setup("test")
    assert torch.allclose(torch.stack([d.x for d in test_only.test]), torch.stack([d.x for d in dm.test]), atol=1e-5)
    raw = toy_datamodule(ckpt, standardize=False)
    raw.setup("test")
    assert torch.allclose(torch.stack([d.x for d in raw.test]), raw_test, atol=1e-5)


def test_embed_cache_key(tmp_path):
    """Pretrained caches without a key stay valid; random-init caches from another setup are recomputed."""
    ckpt = save_toy_checkpoint(tmp_path / "toy.ckpt")
    cache = tmp_path / "cache"
    cache.mkdir()
    sentinel = [Data(x=torch.full((4,), 3.0), y=0)]
    for split in ("train", "val", "test"):
        torch.save(sentinel, cache / f"{split}.pt")  # cache written before keys existed
    dm = toy_datamodule(ckpt, embed_cache=str(cache), standardize=False)
    dm.setup("fit")
    assert torch.equal(dm.train[0].x, sentinel[0].x)

    ri = toy_datamodule(ckpt, embed_cache=str(cache), standardize=False, random_init=True, bn_calib_batches=1)
    ri.setup("fit")
    assert len(ri.train) == 12 and not (cache / "test.pt").exists()  # stale test split dropped too
    ri.setup("test")
    first = torch.load(cache / "test.pt", weights_only=False)
    reseeded = toy_datamodule(
        ckpt, embed_cache=str(cache), standardize=False, random_init=True, random_init_seed=1, bn_calib_batches=1
    )
    reseeded.setup("test")
    assert not torch.allclose(reseeded.test[0].x, first[0].x)


def test_resolve_keep_steps():
    """--keep_ckpt_steps tokens expand to sorted steps within the run; bad tokens are rejected."""
    import argparse

    from step.utils import keep_step_token, resolve_keep_steps

    expect = [500, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 77345]
    assert resolve_keep_steps(["double=500", "final"], 77345) == expect
    assert resolve_keep_steps(["every=4", "0", "3", "99"], 10) == [0, 3, 4, 8]
    for bad in ["every=0", "double=x", "-1", "last"]:
        with pytest.raises(argparse.ArgumentTypeError):
            keep_step_token(bad)


def _keep_fit(tmp_path, max_steps, ckpt_path=None):
    """Fit the invariant test model for ``max_steps`` keeping steps 0, every 3rd and the last; return the callback."""
    import lightning.pytorch as pl
    from torch_geometric.loader import DataLoader

    from step.utils import KeepCheckpoints

    data = [make_graph(n, seed) for seed, n in enumerate((20, 13, 17, 9))]
    keep = KeepCheckpoints(str(tmp_path), ["0", "every=3", "final"], window=4, val_loader_fn=lambda: keep_val_loader())
    last = pl.callbacks.ModelCheckpoint(
        dirpath=tmp_path, filename="last", every_n_train_steps=4, enable_version_counter=False
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        max_steps=max_steps,
        callbacks=[keep, last],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )
    trainer.fit(make_model("invariant"), DataLoader(data, batch_size=2), ckpt_path=ckpt_path)
    return keep


def keep_val_loader():
    """Two-batch validation loader for the keep-checkpoint test."""
    from torch_geometric.loader import DataLoader

    return DataLoader([make_graph(n, seed) for seed, n in enumerate((11, 15, 8), start=10)], batch_size=2)


def test_keep_checkpoints(tmp_path):
    """Checkpoints are kept at the scheduled steps with val losses of exactly those weights, and survive a resume."""
    import json

    from step.utils import read_kept

    # First attempt: a 4-step run keeps 0, 3 and its final step 4 (last.ckpt also written at step 4)
    _keep_fit(tmp_path, 4)
    first = {r["step"]: r for r in read_kept(str(tmp_path))}
    assert sorted(first) == [0, 3, 4]

    # The sidecar's val loss is the val loss of the kept weights (eval mode, whole loader, graph-weighted)
    kept = DenoiseModel.load_from_checkpoint(tmp_path / "step_0000003.ckpt").eval()
    with torch.no_grad():
        per_batch = [(kept.losses(b), b.num_graphs) for b in keep_val_loader()]
    expect = sum(float(o["noise_loss"]) * n for o, n in per_batch) / sum(n for _, n in per_batch)
    assert first[3]["val/noise_loss"] == pytest.approx(expect, rel=1e-5)
    assert first[3]["train/window_steps"] == 3 and first[0]["train/loss_window"] is None
    assert set(first[3]) >= {"val/loss", "val/pred_loss", "val/pred_acc", "lr", "epoch", "planned_steps", "ckpt_path"}

    # Resume from last.ckpt (step 4) with a longer run: earlier kept steps are not redone, later ones are added
    mtime = (tmp_path / "step_0000003.ckpt").stat().st_mtime_ns
    keep = _keep_fit(tmp_path, 7, ckpt_path=tmp_path / "last.ckpt")
    assert [r["step"] for r in read_kept(str(tmp_path))] == [0, 3, 4, 6, 7]
    assert (tmp_path / "step_0000003.ckpt").stat().st_mtime_ns == mtime
    assert json.loads((tmp_path / "step_0000007.json").read_text())["planned_steps"] == 7
    assert keep.saved >= {0, 3, 4, 6, 7}


def test_keep_checkpoints_window_under_accumulation(tmp_path):
    """The train-loss window holds the module's losses, not Lightning's accumulation-divided ones."""
    import lightning.pytorch as pl
    from torch_geometric.loader import DataLoader

    from step.utils import KeepCheckpoints

    model, losses = make_model("invariant"), []
    step = model.training_step

    def record(*args, **kwargs):
        loss = step(*args, **kwargs)
        losses.append(loss.item())
        return loss

    model.training_step = record
    keep = KeepCheckpoints(str(tmp_path), [], window=4)
    trainer = pl.Trainer(
        accelerator="cpu",
        max_steps=2,
        accumulate_grad_batches=2,
        callbacks=[keep],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )
    data = [make_graph(n, seed) for seed, n in enumerate((20, 13, 17, 9, 11, 15, 8, 12))]
    trainer.fit(model, DataLoader(data, batch_size=2))
    assert list(keep.window) == pytest.approx(losses, rel=1e-5)


def _load_benchmark():
    spec = importlib.util.spec_from_file_location("benchmark", Path(__file__).parents[1] / "scripts" / "benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_condor_split(tmp_path):
    """Queue files beyond the per-submit job limit are split into parts."""
    bench = _load_benchmark()
    lines = [(f"store{i}.db", ["python", "x.py", "--i", str(i)]) for i in range(7)]
    paths = bench.write_condor(str(tmp_path / "q.txt"), lines, max_jobs=3)
    assert [p.name for p in paths] == ["q_part1.txt", "q_part2.txt", "q_part3.txt"]
    assert [len(p.read_text().splitlines()) for p in paths] == [3, 3, 1]
    assert bench.write_condor(str(tmp_path / "one.txt"), lines[:2])[0].name == "one.txt"


def test_dynamics_probe_and_analyze(tmp_path):
    """dynamics probe queues one job per kept checkpoint x dataset x head seed; analyze joins probes to val losses."""
    import json
    import subprocess
    import sys

    import pandas as pd

    script = Path(__file__).parents[1] / "scripts" / "benchmark.py"
    run = tmp_path / "dynamics" / "+invariant_s0"
    (run / "checkpoints").mkdir(parents=True)
    steps = [500, 1000, 2000, 4000]
    for i, step in enumerate(steps):
        stem = run / "checkpoints" / f"step_{step:07d}"
        stem.with_suffix(".ckpt").write_bytes(b"")
        record = {"step": step, "epoch": 0, "planned_steps": 4000, "val/loss": 2.0 - 0.3 * i}
        record.update(
            {"val/noise_loss": 1.0 - 0.2 * i, "val/pred_loss": 3.0 - 0.1 * i, "val/pred_acc": 0.1 + 0.02 * i}
        )
        record["train/loss_window"] = 2.1 - 0.3 * i
        stem.with_suffix(".json").write_text(json.dumps(record))
    # a checkpoint whose sidecar is not written yet is incomplete and not probed
    (run / "checkpoints" / "step_0008000.ckpt").write_bytes(b"")

    def bench(*argv):
        cmd = [sys.executable, str(script), "--out", str(tmp_path), "dynamics", *argv]
        return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout

    queue = tmp_path / "q.txt"
    probe = ["probe", "--datasets", "fluorescence", "stability", "--heads", "mlp", "--head_seeds", "0", "1"]
    probe += ["--condor", str(queue)]
    bench(*probe, "--", "--num_workers", "7")
    lines = queue.read_text().splitlines()
    assert len(lines) == len(steps) * 2 * 2
    assert all("--num_workers 7" in line and "--model_source checkpoint" in line for line in lines)
    assert any("probes/step_0000500/embeddings_fluorescence" in line for line in lines)
    assert not any("--calibrate_bn" in line for line in lines)  # only the untrained step-0 checkpoint is recalibrated

    # Fake probe results that improve as the val loss falls; finished probes are not queued again
    for i, step in enumerate(steps):
        pdir = run / "probes" / f"step_{step:07d}"
        for hs in (0, 1):
            (pdir / f"probe_fluorescence_h{hs}.json").write_text(json.dumps({"test/spearman": 0.1 * i + 0.01 * hs}))
    bench(*probe)
    assert len(queue.read_text().splitlines()) == len(steps) * 2

    bench("analyze")
    out = tmp_path / "dynamics"
    df = pd.read_csv(out / "dynamics.csv")
    assert df["step"].tolist() == steps
    assert df["fluorescence/test/spearman"].tolist() == pytest.approx([0.005, 0.105, 0.205, 0.305])
    assert df["fluorescence/test/spearman_std"].notna().all()
    corr = pd.read_csv(out / "dynamics_corr.csv").set_index(["dataset", "vs"])
    assert corr.loc[("fluorescence", "val/noise_loss"), "spearman_rho"] == pytest.approx(-1.0)
    for name in ("dynamics.md", "dynamics_vs_step.png", "dynamics_vs_loss.png"):
        assert (out / name).exists()


def test_dynamics_probe_calibrates_step0(tmp_path):
    """The untrained step-0 checkpoint is probed with --calibrate_bn; trained checkpoints are not."""
    import json
    import subprocess
    import sys

    ckpts = tmp_path / "dynamics" / "+invariant_s0" / "checkpoints"
    ckpts.mkdir(parents=True)
    for step in (0, 500):
        stem = ckpts / f"step_{step:07d}"
        stem.with_suffix(".ckpt").write_bytes(b"")
        stem.with_suffix(".json").write_text(json.dumps({"step": step, "val/loss": 1.0}))
    queue = tmp_path / "q.txt"
    script = Path(__file__).parents[1] / "scripts" / "benchmark.py"
    cmd = [sys.executable, str(script), "--out", str(tmp_path), "dynamics", "probe", "--datasets", "stability"]
    subprocess.run([*cmd, "--head_seeds", "0", "--condor", str(queue)], check=True, capture_output=True)
    lines = queue.read_text().splitlines()
    assert len(lines) == 2
    assert all(("--calibrate_bn" in line) == ("step_0000000.ckpt" in line) for line in lines)


def test_dynamics_per_checkpoint_and_linear(tmp_path):
    """--per_checkpoint queues one job per new kept checkpoint; linear-head probes get their own dynamics columns."""
    import json
    import subprocess
    import sys

    import pandas as pd

    run = tmp_path / "dynamics" / "+invariant_s0"
    (run / "checkpoints").mkdir(parents=True)
    for i, step in enumerate((500, 1000, 2000)):
        stem = run / "checkpoints" / f"step_{step:07d}"
        stem.with_suffix(".ckpt").write_bytes(b"")
        record = {"step": step, "val/loss": 2.0 - i, "val/noise_loss": 1.0 - 0.2 * i, "val/pred_loss": 3.0 - i}
        stem.with_suffix(".json").write_text(json.dumps({**record, "val/pred_acc": 0.1 * i}))
    script = Path(__file__).parents[1] / "scripts" / "benchmark.py"

    def bench(*argv):
        cmd = [sys.executable, str(script), "--out", str(tmp_path), "dynamics", "probe", "--datasets", "stability"]
        cmd += ["--heads", "mlp", "linear", "--head_seeds", "0", *argv]
        return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout

    queue = tmp_path / "q.txt"
    bench("--per_checkpoint", "--condor", str(queue), "--", "--num_workers", "7")
    lines = queue.read_text().splitlines()
    assert len(lines) == 3 and all(line.startswith("-, python scripts/benchmark.py") for line in lines)
    assert "dynamics probe --config +invariant --steps 500 " in lines[0]
    assert all("--heads mlp linear" in line and "--analyze -- --num_workers 7" in line for line in lines)
    markers = Path(f"{queue}.markers").read_text().split()
    assert markers[0] == str(run / "probes" / "step_0000500" / "queued")

    # queued (marker) and fully probed checkpoints are not queued again
    Path(markers[0]).touch()  # probe_watch.sh's touch: the marker's directory must already exist
    for i, step in enumerate((500, 1000, 2000)):
        pdir = run / "probes" / f"step_{step:07d}"
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "probe_stability_h0.json").write_text(json.dumps({"test/spearman": 0.1 * i}))
        if step != 2000:
            (pdir / "probe_stability_lin_h0.json").write_text(json.dumps({"test/spearman": 0.2 * i}))
    bench("--per_checkpoint", "--condor", str(queue))
    assert [line.split("--steps ")[1].split()[0] for line in queue.read_text().splitlines()] == ["2000"]

    # the job's own invocation: one finetune.py per head, linear passes --head linear
    out = bench("--steps", "2000", "--dry_run")
    cmds = [line for line in out.splitlines() if line.startswith("[dry-run]")]
    assert len(cmds) == 1 and "--head linear" in cmds[0] and "step_0002000" in cmds[0]

    subprocess.run([sys.executable, str(script), "--out", str(tmp_path), "dynamics", "analyze"], check=True)
    df = pd.read_csv(tmp_path / "dynamics" / "dynamics.csv")
    assert df["stability/test/spearman"].tolist() == pytest.approx([0.0, 0.1, 0.2])
    assert df["stability_lin/test/spearman"].tolist()[:2] == pytest.approx([0.0, 0.2])
    corr = pd.read_csv(tmp_path / "dynamics" / "dynamics_corr.csv")
    assert set(corr["head"]) == {"mlp", "linear"}


def test_layer_embeddings(tmp_path):
    """--layer probes one GPS layer's pooled output; the cache keeps every layer and replaces a last-layer-only cache."""
    ckpt = save_toy_checkpoint(tmp_path / "toy.ckpt")
    cache = tmp_path / "cache"
    last = toy_datamodule(ckpt, embed_cache=str(cache), standardize=False)
    last.setup("fit")
    num_layers = last.model.hparams.num_layers
    dm = toy_datamodule(ckpt, embed_cache=str(cache), standardize=False, layer=num_layers)
    dm.setup("fit")
    assert torch.allclose(dm.train[0].x, last.train[0].x, atol=1e-2, rtol=1e-2)  # last layer, stored in fp16
    assert "layers" not in dm.train[0]
    cached = torch.load(cache / "train.pt", weights_only=False)
    assert cached[0].layers.shape == (num_layers + 1, last.train[0].x.shape[0])
    first = toy_datamodule(ckpt, embed_cache=str(cache), standardize=False, layer=0)
    first.setup("fit")
    assert not torch.allclose(first.train[0].x, dm.train[0].x)


def test_dynamics_layer_probes(tmp_path):
    """dynamics probe --layers queues one probe per layer; analyze tabulates them apart from the last-layer probes."""
    import json
    import subprocess
    import sys

    import pandas as pd

    script = Path(__file__).parents[1] / "scripts" / "benchmark.py"
    run = tmp_path / "dynamics" / "+invariant_s0"
    (run / "checkpoints").mkdir(parents=True)
    for step in (500, 1000):
        stem = run / "checkpoints" / f"step_{step:07d}"
        stem.with_suffix(".ckpt").write_bytes(b"")
        record = {"step": step, "epoch": 0, "planned_steps": 1000, "val/loss": 1.0, "val/noise_loss": 1.0}
        stem.with_suffix(".json").write_text(json.dumps(record | {"val/pred_loss": 2.0, "val/pred_acc": 0.1}))

    def bench(*argv):
        cmd = [sys.executable, str(script), "--out", str(tmp_path), "dynamics", *argv]
        return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout

    queue = tmp_path / "q.txt"
    bench(
        "probe",
        "--datasets",
        "homology",
        "--heads",
        "mlp",
        "--head_seeds",
        "0",
        "--layers",
        "0",
        "2",
        "--condor",
        str(queue),
    )
    lines = queue.read_text().splitlines()
    assert len(lines) == 2 * 2 and sum("--layer 2" in line for line in lines) == 2
    assert any("probes/step_0000500/probe_L0_h0.json" in line for line in lines)

    for step in (500, 1000):
        pdir = run / "probes" / f"step_{step:07d}"
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "probe_h0.json").write_text(json.dumps({"test_fold/acc": 0.5}))
        for layer in (0, 2):
            (pdir / f"probe_L{layer}_h0.json").write_text(json.dumps({"test_fold/acc": layer / 10 + step / 1e4}))
    bench("analyze")
    out = tmp_path / "dynamics"
    assert pd.read_csv(out / "dynamics.csv")["homology/test_fold/acc"].tolist() == [0.5, 0.5]
    layers = pd.read_csv(out / "dynamics_layers.csv")
    fold = layers[layers["metric"] == "fold acc"].set_index(["step", "layer"])["value"]
    assert fold[(1000, 2)] == pytest.approx(0.3) and fold[(500, 0)] == pytest.approx(0.05)
    assert (out / "dynamics_layers.png").exists() and (out / "dynamics_layers.md").exists()


def test_dynamics_defaults_to_the_linear_head(tmp_path):
    """Without --heads only linear probes are queued, and analyze works on a run that has no MLP results at all."""
    import json
    import subprocess
    import sys

    import pandas as pd

    script = Path(__file__).parents[1] / "scripts" / "benchmark.py"
    run = tmp_path / "dynamics" / "+invariant_s0"
    (run / "checkpoints").mkdir(parents=True)
    for step in (500, 1000):
        stem = run / "checkpoints" / f"step_{step:07d}"
        stem.with_suffix(".ckpt").write_bytes(b"")
        record = {"step": step, "epoch": 0, "planned_steps": 1000, "val/loss": 1.0, "val/noise_loss": 1.0}
        stem.with_suffix(".json").write_text(json.dumps(record | {"val/pred_loss": 2.0, "val/pred_acc": 0.1}))
    queue = tmp_path / "q.txt"
    cmd = [sys.executable, str(script), "--out", str(tmp_path), "dynamics"]
    probe = [*cmd, "probe", "--datasets", "homology", "--head_seeds", "0", "--condor", str(queue)]
    subprocess.run(probe, check=True, capture_output=True)
    lines = queue.read_text().splitlines()
    assert len(lines) == 2 and all("--head linear" in x and "probe_lin_h0.json" in x for x in lines)
    for i, step in enumerate((500, 1000)):
        pdir = run / "probes" / f"step_{step:07d}"
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "probe_lin_h0.json").write_text(json.dumps({"test_fold/acc": 0.1 + i}))
    subprocess.run([*cmd, "analyze"], check=True, capture_output=True)
    table = pd.read_csv(tmp_path / "dynamics" / "dynamics.csv")
    assert table["homology_lin/test_fold/acc"].tolist() == [0.1, 1.1]


def _load_script(name: str):
    """Import a file from scripts/ as a module."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tar_source(tmp_path, members: dict, wanted: list) -> dict:
    """A download_downstream source: a local tar.gz with `members`, pinning the `wanted` files by hand-made hashes."""
    import hashlib
    import io
    import tarfile

    archive = tmp_path / "upstream.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, content in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return {
        "url": archive.as_uri(),
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "files": {name: hashlib.sha256(members[f"sub/{name}"]).hexdigest() for name in wanted},
    }


def test_download_extracts_only_pinned_files(tmp_path):
    """A pinned archive lands flat in raw/, and anything else in it, like a path-traversal member, is not extracted."""
    dl = _load_script("download_downstream")
    source = _tar_source(tmp_path, {"sub/a.json": b"labels", "../../evil": b"x"}, ["a.json"])
    dl.prepare("task", [source], tmp_path / "data")
    assert (tmp_path / "data/task/raw/a.json").read_bytes() == b"labels"
    assert sorted(p.name for p in (tmp_path / "data/task/raw").iterdir()) == ["a.json"]
    assert not list(tmp_path.rglob("evil"))


def test_download_rejects_changed_upstream_archive(tmp_path):
    """An upstream archive with other bytes than pinned fails loudly and leaves nothing behind."""
    dl = _load_script("download_downstream")
    source = _tar_source(tmp_path, {"sub/a.json": b"labels"}, ["a.json"])
    source["sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="sha256"):
        dl.prepare("task", [source], tmp_path / "data")
    assert not list((tmp_path / "data").rglob("a.json"))
    assert not list((tmp_path / "data").rglob("upstream.tar.gz*"))


def test_download_refuses_to_overwrite_changed_raw_file(tmp_path):
    """A raw file with other bytes than pinned is an error, not something to silently replace or keep using."""
    dl = _load_script("download_downstream")
    source = _tar_source(tmp_path, {"sub/a.json": b"labels"}, ["a.json"])
    raw = tmp_path / "data/task/raw"
    raw.mkdir(parents=True)
    (raw / "a.json").write_bytes(b"edited by hand")
    with pytest.raises(RuntimeError, match="a.json"):
        dl.prepare("task", [source], tmp_path / "data")
    assert (raw / "a.json").read_bytes() == b"edited by hand"


def test_download_check_never_fetches(tmp_path):
    """--check reports missing files as a failure, without downloading; complete raw files pass."""
    dl = _load_script("download_downstream")
    source = _tar_source(tmp_path, {"sub/a.json": b"labels"}, ["a.json"])
    assert dl.prepare("task", [source], tmp_path / "data", check=True) is False
    assert not (tmp_path / "data/task/raw/a.json").exists()
    dl.prepare("task", [source], tmp_path / "data")
    (tmp_path / "upstream.tar.gz").unlink()  # a second run needs nothing from upstream
    assert dl.prepare("task", [source], tmp_path / "data", check=True) is True
    assert dl.prepare("task", [source], tmp_path / "data") is True


def _fake_gh(tmp_path, monkeypatch, body: str) -> None:
    """Put a `gh` running this shell body first on PATH."""
    import stat

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "gh"
    fake.write_text(f"#!/bin/sh\n{body}\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")


def test_download_fetches_the_pinned_release_asset(tmp_path, monkeypatch):
    """Private sources ask gh for the one asset of the pinned release, and take what lands in --dir."""
    dl = _load_script("download_downstream")
    source = _tar_source(tmp_path, {"sub/a.json": b"labels"}, ["a.json"])
    source["release"] = "asset.tar.gz"
    del source["url"]
    # Same layout as the real command: `gh release download TAG --repo R --pattern NAME --dir DIR` writes DIR/NAME
    _fake_gh(tmp_path, monkeypatch, f'echo "$@" > {tmp_path}/args\ncp {tmp_path}/upstream.tar.gz "$9/$7"')

    dl.prepare("task", [source], tmp_path / "data")
    args = (tmp_path / "args").read_text().split()
    assert args[:7] == ["release", "download", dl.DATA_TAG, "--repo", dl.DATA_REPO, "--pattern", "asset.tar.gz"]
    assert (tmp_path / "data/task/raw/a.json").read_bytes() == b"labels"


@pytest.mark.parametrize("installed", [True, False])
def test_download_release_failure_says_how_to_get_access(tmp_path, monkeypatch, installed):
    """No access to the private repo, or no gh at all, ends in an error naming the repo, and leaves no file behind."""
    dl = _load_script("download_downstream")
    source = _tar_source(tmp_path, {"sub/a.json": b"labels"}, ["a.json"])
    source["release"] = "asset.tar.gz"
    del source["url"]
    if installed:
        _fake_gh(tmp_path, monkeypatch, "exit 1")
    else:
        monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(RuntimeError, match=dl.DATA_REPO):
        dl.prepare("task", [source], tmp_path / "data")
    assert not list((tmp_path / "data").rglob("*.tar.gz*"))


def test_download_manifest_covers_every_raw_file():
    """Each pinned dataset pins exactly the raw files its Dataset class requires, with well-formed hashes."""
    from step.data import datasets as ds

    dl = _load_script("download_downstream")
    classes = {
        "fluorescence": ds.FluorescenceDataset,
        "stability": ds.StabilityDataset,
        "homology": ds.HomologyDataset,
        "deeploc": ds.DeepLocDataset,
        "enzymeclass": ds.EnzymeClassDataset,
    }
    assert set(dl.DATASETS) == set(classes)
    for name, cls in classes.items():
        pinned = [f for source in dl.DATASETS[name] for f in source["files"]]
        assert sorted(pinned) == sorted(cls.raw_file_names.fget(None)), name
        hashes = [h for source in dl.DATASETS[name] for h in source["files"].values()]
        assert all(len(h) == 64 and set(h) <= set("0123456789abcdef") for h in hashes), name


def test_download_script_is_stdlib_only(tmp_path):
    """The script has to run on the conduit submit node, which has no project environment: -S hides site-packages."""
    import subprocess
    import sys

    script = Path(__file__).parents[1] / "scripts" / "download_downstream.py"
    result = subprocess.run(
        [sys.executable, "-S", str(script), "--check", "fluorescence"], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 1, result.stderr  # nothing is there yet: a clean failure, not an ImportError
    assert "ImportError" not in result.stderr and "ModuleNotFoundError" not in result.stderr
    assert "fluorescence_train.json" in result.stdout


def test_dti_missing_raw_files_says_there_is_no_source(tmp_path, monkeypatch):
    """The W&B DTI artifact has no versions, so DTI's error must not send anyone there."""
    from step.data.datasets import DTIDataset

    monkeypatch.setattr(DTIDataset, "root", str(tmp_path / "dti"))
    with pytest.raises(FileNotFoundError, match="dti_train.json") as err:
        DTIDataset("train")
    assert "no pinned source" in str(err.value)
    assert "artifact get" not in str(err.value)


def test_deeploc_download_rejects_changed_input(tmp_path):
    """build_deeploc's inputs are hash-checked, on a fresh download and when reusing one already on disk."""
    build = _load_script("build_deeploc")
    upstream = tmp_path / "upstream.fasta"
    upstream.write_bytes(b">P1 Nucleus-U\nMKV\n")
    other = "0" * 64
    path = tmp_path / "dl" / "deeploc.fasta"
    with pytest.raises(RuntimeError, match="sha256"):
        build.download(upstream.as_uri(), path, other)
    assert not path.exists()
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="sha256"):
        build.download(upstream.as_uri(), path, other)


def test_deeploc_foldcomp_db_rejects_error_page(tmp_path, monkeypatch):
    """An HTML error page served for a database file (seen: Cloudflare rate limiting) fails the build, not the science."""
    import hashlib

    build = _load_script("build_deeploc")
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    (upstream / "db").write_bytes(b"structures")
    (upstream / "db.index").write_bytes(b"<html>Error 1015: You are being rate limited</html>")
    monkeypatch.setattr(build, "FOLDCOMP_URL", (upstream / "db").as_uri())
    monkeypatch.setattr(
        build,
        "FOLDCOMP_SHA256",
        {"": hashlib.sha256(b"structures").hexdigest(), ".index": hashlib.sha256(b"0\t0\t10\n").hexdigest()},
    )
    db = tmp_path / "raw" / "db"
    with pytest.raises(RuntimeError, match="sha256"):
        build.ensure_foldcomp_db(db)
    assert not Path(f"{db}.index").exists()

    (upstream / "db.index").write_bytes(b"0\t0\t10\n")
    build.ensure_foldcomp_db(db)
    assert db.read_bytes() == b"structures" and Path(f"{db}.index").read_bytes() == b"0\t0\t10\n"


def test_per_class_recall_reaches_the_test_results():
    """per_class=True adds one scalar recall per class to trainer.test, each the fraction of that class found."""
    import lightning.pytorch as pl
    from torch_geometric.loader import DataLoader

    from step.models.downstream import ClassificationModel

    data = [Data(x=torch.randn(8), y=i % 5) for i in range(40)]  # balanced, so mean recall == accuracy
    trainer = pl.Trainer(
        accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False, max_epochs=1
    )
    model = ClassificationModel(num_classes=5, per_class=True)
    trainer.fit(model, DataLoader(data, batch_size=16), DataLoader(data, batch_size=16))
    out = trainer.test(model, DataLoader(data, batch_size=16), verbose=False)[0]
    assert sum(out[f"test/recall_{i}"] for i in range(5)) / 5 == pytest.approx(out["test/acc"])
    assert ClassificationModel(num_classes=5).class_recall is None


def test_pearson_survives_an_outlier_prediction():
    """One extreme prediction among thousands must not turn Pearson into NaN (float32 false zero variance)."""
    import numpy as np

    from step.models.downstream import RegressionModel

    g = torch.Generator().manual_seed(0)
    target = torch.randn(27217, generator=g)
    preds = 0.7 * target + torch.randn(27217, generator=g)
    preds[0] = 600.0
    metrics = RegressionModel().stage_metrics("test")
    for i in range(0, len(target), 256):
        metrics.update(preds[i : i + 256], target[i : i + 256])
    expected = np.corrcoef(preds.numpy(), target.numpy())[0, 1]
    assert metrics.compute()["test/pearson"].item() == pytest.approx(expected, abs=1e-3)


def test_unmasked_frac_leaves_whole_graphs_unmasked():
    """--unmasked_frac of the graphs get no mask at all; the rest are masked as usual; an unmasked batch has no NaN."""
    from step.data.transforms import MaskType

    torch.manual_seed(0)
    x = torch.randint(0, 20, (200,))
    masked = [MaskType(0.15, unmasked_frac=0.25)(Data(x=x.clone())).mask.any().item() for _ in range(400)]
    assert 0.18 < 1 - sum(masked) / len(masked) < 0.32
    assert all(MaskType(0.15)(Data(x=x.clone())).mask.any() for _ in range(50))

    model = make_model("invariant").eval()
    batch = make_batch()
    batch.mask = torch.zeros_like(batch.mask)
    out = model.losses(batch)
    assert all(torch.isfinite(v) for v in out.values()), out


def test_enzymeclass_keeps_one_conformation_per_residue():
    """Alternate conformations (same number, atoms on top of each other) go; insertion-coded residues stay."""
    import importlib.util

    path = Path(__file__).parents[1] / "scripts" / "build_enzymeclass.py"
    spec = importlib.util.spec_from_file_location("build_enzymeclass", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    numbers = [1, 1, 2, 2, 2, 3, 3]
    pos = [[0, 0, 0], [0.3, 0, 0], [3.8, 0, 0], [3.9, 0, 0], [3.8, 0.1, 0], [7.6, 0, 0], [11.4, 0, 0]]
    assert module.one_per_residue(numbers, pos) == [0, 2, 5, 6]


def test_layer_norm_is_the_same_in_train_and_eval():
    """norm="layer_norm" keeps no running statistics, so both modes embed identically; the default keeps BatchNorm."""
    from torch.nn.modules.batchnorm import _BatchNorm

    assert any(isinstance(m, _BatchNorm) for m in make_model("invariant").modules())
    model = make_model("invariant", norm="layer_norm", dropout=0.0)
    assert not any(isinstance(m, _BatchNorm) for m in model.modules())
    assert all(conv.norm1.mode == "node" for conv in model.convs)
    batch = make_batch()
    with torch.no_grad():
        train = model.train().encode(batch, model.edge_features(batch))
        eval_ = model.eval().encode(batch, model.edge_features(batch))
    torch.testing.assert_close(train, eval_)


def test_short_entries_are_skipped_without_decompressing(tmp_path, monkeypatch):
    """Entries below min_length (by the header's residue count) must never reach foldcomp, which can segfault."""
    from step.data import datasets

    def raw(n):
        return b"FCMP" + n.to_bytes(2, "little")

    def decompress(entry):
        n = int.from_bytes(entry[4:6], "little")
        assert n >= 17, "a short entry was decompressed"
        atom = "ATOM  {i:>5}  CA  ALA A{i:>4}    {x:8.3f}{y:8.3f}{z:8.3f}\n"
        return "X (P12345)", "".join(atom.format(i=i, x=i * 3.8, y=i % 3, z=i % 5) for i in range(1, n + 1))

    monkeypatch.setattr(datasets, "_open_db", lambda path: [raw(1), raw(20), raw(16), raw(30)])
    monkeypatch.setattr(datasets.foldcomp, "decompress", decompress)
    ds = datasets.FoldCompDataset.__new__(datasets.FoldCompDataset)
    ds.root, ds.db_name, ds.pre_transform, ds.min_length = str(tmp_path), "x", None, 17
    ds.transform, ds._indices, ds._num_entries, ds.chunk_size, ds.num_workers = None, None, 4, 4, 1
    (tmp_path / "processed" / "data").mkdir(parents=True)
    ds.process_chunk(0, 4)
    assert ds.lengths().tolist() == [0, 20, 0, 30]


def test_packed_dataset_matches_chunks(tmp_path):
    """get() reads the same structure from scripts/pack_data.py's arrays as from the HDF5 chunks."""
    from step.data.datasets import FoldCompDataset

    ds = FoldCompDataset.__new__(FoldCompDataset)
    ds.root, ds.pre_transform, ds._packed = str(tmp_path), None, None
    packed = Path(ds.processed_dir) / "packed"
    packed.mkdir(parents=True)
    np.save(packed / "x.npy", np.array([1, 2, 20, 4, 5], dtype=np.uint8))
    np.save(packed / "pos.npy", np.arange(15, dtype=np.float32).reshape(5, 3))
    np.save(packed / "offsets.npy", np.array([0, 2, 2, 5]))
    data = ds.get(2)
    assert data.x.dtype == torch.long and data.x.tolist() == [20, 4, 5]
    assert data.pos.dtype == torch.float32 and data.pos[0].tolist() == [6.0, 7.0, 8.0]


def test_bucket_batch_sampler():
    """DDP ranks get disjoint, equally many batches of similar length; each epoch reshuffles."""
    from step.data.samplers import BucketBatchSampler

    lengths = np.random.default_rng(0).integers(17, 1022, 20_003)
    shards = []
    for rank in range(2):
        sampler = BucketBatchSampler(lengths, 16, pool=20)
        sampler.rank, sampler.world_size = rank, 2
        shards.append(list(sampler))
        assert len(shards[-1]) == len(sampler)
    batches = np.array(shards[0] + shards[1])
    assert len(np.unique(batches)) == batches.size == len(lengths) // 32 * 32
    assert lengths[batches].sum() / (lengths[batches].max(1).sum() * 16) > 0.9
    sampler.set_epoch(1)
    assert list(sampler) != shards[1]


def test_batch_samplers_reshuffle_under_lightning():
    """Lightning must reach set_epoch on our batch samplers, or every epoch repeats the same batches."""
    from lightning.fabric.utilities.data import _set_sampler_epoch
    from torch.utils.data import DataLoader

    from step.data.samplers import BucketBatchSampler, DynamicBatchSampler

    lengths = np.random.default_rng(0).integers(17, 1022, 500)
    for sampler in (BucketBatchSampler(lengths, 8), DynamicBatchSampler(lengths, 4000)):
        loader = DataLoader(range(500), batch_sampler=sampler)
        first = list(sampler)
        _set_sampler_epoch(loader, 1)
        assert sampler.epoch == 1 and list(sampler) != first


def test_cell_batch_sampler_bounds_padded_grid():
    """One long protein must not drag a full batch with it; order is kept and every sample appears once."""
    import numpy as np

    from step.data.samplers import CellBatchSampler

    lengths = np.array([100] * 10 + [2000] + [100] * 10)
    batches = list(CellBatchSampler(lengths, batch_size=256, max_cells=2**26))
    assert [i for b in batches for i in b] == list(range(21))
    assert all(len(b) * lengths[b].max() ** 2 <= 2**26 for b in batches)
    assert [10] in batches or any(10 in b and len(b) * 2000**2 <= 2**26 for b in batches)
    assert len(list(CellBatchSampler(lengths, 256, 2**40))) == 1  # unbounded budget: one batch (control)


def test_device_batch():
    """The optimizer batch is the same on every GPU size and count; a GPU too small for the model fails loudly."""
    for args, expected in [
        ((128, 512, 8, 39.4, 35e6), (64, 1)),
        ((128, 512, 4, 39.4, 35e6), (64, 2)),
        ((128, 512, 4, 79.2, 35e6), (128, 1)),
        ((48, 192, 4, 79.2, 650e6), (48, 1)),
        ((48, 192, 8, 39.4, 650e6), (12, 2)),
    ]:
        assert device_batch(*args) == expected, args
    with pytest.raises(ValueError):
        device_batch(48, 192, 8, 11.0, 650e6)
    with pytest.raises(ValueError):
        device_batch(128, 512, 3, 79.2, 35e6)


def test_nmr_ensemble_reads_first_model_only():
    from step.data.parsers import ProtStructure

    line = "ATOM  {:>5}  CA  ALA A{:>4}    {:8.3f}{:8.3f}{:8.3f}  1.00  0.00           C"
    model = lambda k: [f"MODEL {k}"] + [line.format(i, i, i, k, 0) for i in (1, 2)] + ["ENDMDL"]  # noqa: E731
    struct = ProtStructure("\n".join(["REMARK " + "x" * 600] + model(1) + model(2)))
    assert len(struct) == 2 and struct.get_coords()[0, 1] == 1


def test_geometry_embed_is_invariant_and_discriminative():
    import numpy as np
    import torch

    from step.data.datamodules import GEOMETRY_FEATURES, geometry_embed

    n, spacing = 100, 3.8
    line = torch.zeros(n, 3)
    line[:, 0] = torch.arange(n) * spacing
    out = geometry_embed(line)
    assert out.shape == (len(GEOMETRY_FEATURES),)
    assert out[0] == n
    # a straight rod: Rg = d * sqrt((N^2 - 1) / 12), and two gyration axes collapse
    assert out[2] == pytest.approx(spacing * np.sqrt((n**2 - 1) / 12), rel=1e-4)
    assert out[7] == pytest.approx(0.0, abs=1e-3) and out[8] == pytest.approx(0.0, abs=1e-3)
    assert out[6] == pytest.approx(spacing * (n - 1), rel=1e-4)

    theta = 0.7
    rot = torch.tensor(
        [[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    moved = line @ rot.T + torch.tensor([13.0, -4.0, 9.0])
    assert torch.allclose(geometry_embed(moved), out, atol=1e-2)

    # must fail to be discriminative if it only measured length: a compact globule of the same N differs
    rng = np.random.default_rng(0)
    globule = torch.tensor(rng.normal(scale=8.0, size=(n, 3)), dtype=torch.float32)
    other = geometry_embed(globule)
    assert other[0] == out[0]
    assert other[2] < out[2] / 2
    assert other[4] > out[4]


def test_hf_layers_match_the_pooled_embedding_on_the_last_layer():
    import torch

    from step.data.datamodules import hf_embed, hf_layers

    seq = "MKTAYIAK"
    n_layers, dim = 4, 6
    states = [torch.randn(1, len(seq) + 2, dim) for _ in range(n_layers + 1)]

    class Tokens(dict):
        """What a tokenizer really returns: a mapping that can also be moved to a device."""

        def to(self, device):
            """Stay put; the stub model ignores the ids anyway."""
            return self

    class Pipe:
        """The parts of a feature-extraction pipeline that hf_embed and hf_layers use."""

        device = "cpu"

        def __call__(self, s, tokenize_kwargs=None):
            """The pipeline's own output: the last hidden state, special tokens included."""
            assert tokenize_kwargs == {"truncation": True, "max_length": 1024}
            return states[-1].tolist()

        def tokenizer(self, s, **kwargs):
            """Token ids are never read here, only handed back to the model."""
            assert kwargs == {"truncation": True, "max_length": 1024, "return_tensors": "pt"}
            return Tokens(input_ids=torch.zeros(1, len(s) + 2, dtype=torch.long))

        def model(self, output_hidden_states=False, **inputs):
            """Stand-in for the encoder behind the pipeline."""
            assert output_hidden_states
            return type("Out", (), {"hidden_states": states})

    pipe = Pipe()
    out = hf_layers(pipe, seq)
    assert out.shape == (n_layers + 1, dim)
    # the last row is what the pipeline-based path returns, so per-layer and pooled probes stay comparable
    assert torch.allclose(out[-1], hf_embed(pipe, seq), atol=1e-6)
    # BOS/EOS must be dropped from every layer, not just the last: the mean over all tokens differs
    assert not torch.allclose(out[0], states[0].squeeze(0).mean(dim=0), atol=1e-4)
    assert torch.allclose(out[0], states[0].squeeze(0)[1:-1].mean(dim=0), atol=1e-6)


def test_layer_needs_a_model_source_that_has_layers():
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "finetune.py", "--dataset", "fluorescence", "--model_source", "ankh", "--layer", "3"],
        capture_output=True,
        text=True,
    )
    assert out.returncode != 0
    assert "--layer needs --model_source checkpoint or huggingface" in out.stderr
