import argparse
import json

import lightning.pytorch as pl
import torch

from step.data import (
    DeepLoc2BinDataModule,
    DeepLoc2DataModule,
    DeepLocDataModule,
    ECDataModule,
    EnzymeClassDataModule,
    FluorescenceDataModule,
    GB1DataModule,
    GOBPDataModule,
    GOCCDataModule,
    GOMFDataModule,
    HomologyDataModule,
    MeltomeDataModule,
    MeltomeSpeciesDataModule,
    Scope40FoldDataModule,
    Scope40SuperfamilyDataModule,
    StabilityDataModule,
    TsuboyamaDataModule,
)
from step.data.datamodules import DTIDataModule
from step.models import ClassificationModel, DTIModel, HomologyModel, RegressionModel
from step.utils import mlflow_logger, progress_bar

torch.set_float32_matmul_precision("medium")
torch.multiprocessing.set_sharing_strategy("file_system")


parser = argparse.ArgumentParser()
parser.add_argument(
    "--dataset",
    type=str,
    default="fluorescence",
    choices=[
        "fluorescence",
        "stability",
        "homology",
        "deeploc",
        "meltome",
        "meltome_species",
        "tsuboyama",
        "gb1",
        "deeploc2",
        "deeploc2_bin",
        "scope40_fold",
        "scope40_superfamily",
        "enzymeclass",
        "ec",
        "go_mf",
        "go_bp",
        "go_cc",
        "dti",
    ],
)
parser.add_argument("--model_source", type=str, choices=["checkpoint", "huggingface", "ankh", "prostt5", "geometry"])
parser.add_argument("--model", type=str, help="Local .ckpt path (checkpoint) or model name")
parser.add_argument("--hidden_dim", type=int, default=512)
parser.add_argument("--dropout", type=float, default=0.2)
parser.add_argument("--batch_size", type=int, default=256)
parser.add_argument("--num_workers", type=int, default=0)
parser.add_argument(
    "--ablation",
    type=str,
    default="none",
    choices=["none", "sequence", "structure"],
)
parser.add_argument(
    "--ablation_maskfrac",
    type=float,
    default=1.0,
    help="Fraction of residues masked by --ablation structure",
)
parser.add_argument(
    "--random_init", action="store_true", help="No-pretraining control: reinitialise the checkpoint model's weights"
)
parser.add_argument(
    "--random_init_seed", type=int, default=0, help="Seed of the --random_init weights, independent of --seed"
)
parser.add_argument(
    "--bn_calib_batches",
    type=int,
    default=50,
    help="--random_init/--calibrate_bn: train batches whose activations set the BatchNorm running stats (0 = keep)",
)
parser.add_argument(
    "--calibrate_bn",
    action="store_true",
    help="Recalibrate the checkpoint's BatchNorm running stats before embedding (untrained checkpoints, e.g. step 0)",
)
parser.add_argument(
    "--standardize",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Z-score embedding features with the train split's mean/std before the head",
)
parser.add_argument("--head", type=str, default="linear", choices=["mlp", "linear"], help="Head on frozen embeddings")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_epochs", type=int, default=10000)
parser.add_argument("--experiment", type=str, default=None, help="MLflow experiment name; defaults to the dataset")
parser.add_argument(
    "--embed_cache",
    type=str,
    default=None,
    help="Directory for per-split embeddings; reused if present, so head seeds embed only once per encoder",
)
parser.add_argument(
    "--layer",
    type=int,
    default=None,
    help="checkpoint or huggingface: probe the pooled output of this layer (0 = input embedding) instead of the last one",
)
parser.add_argument(
    "--embed_only",
    action="store_true",
    help="Only embed the splits into --embed_cache and exit; the paper-protocol datasets (PAPER_ONLY) are used this way, "
    "with scripts/paper_probe.py",
)
parser.add_argument("--summary_json", type=str, default=None, help="Write the test metrics here as JSON")
config = parser.parse_args()
# no head here: their metrics come from scripts/paper_probe.py
PAPER_ONLY = [
    "gb1",
    "deeploc2",
    "deeploc2_bin",
    "scope40_fold",
    "scope40_superfamily",
    "ec",
    "go_mf",
    "go_bp",
    "go_cc",
]
if config.embed_only and not config.embed_cache:
    parser.error("--embed_only needs --embed_cache")
if config.dataset in PAPER_ONLY and not config.embed_only:
    parser.error(f"--dataset {config.dataset} needs --embed_only (then scripts/paper_probe.py)")
if config.layer is not None and config.model_source not in ("checkpoint", "huggingface"):
    parser.error("--layer needs --model_source checkpoint or huggingface")
pl.seed_everything(config.seed)

logger = mlflow_logger(config.experiment or config.dataset)
logger.log_hyperparams(vars(config))
print(config)
head_kwargs = dict(hidden_dim=config.hidden_dim, dropout=config.dropout, head=config.head)
if config.dataset in PAPER_ONLY:
    model = None
elif config.dataset == "homology":
    model = HomologyModel(num_classes=1195, **head_kwargs)
elif config.dataset == "deeploc":
    model = ClassificationModel(num_classes=10, per_class=True, **head_kwargs)
elif config.dataset == "meltome_species":
    model = ClassificationModel(num_classes=12, per_class=True, **head_kwargs)
elif config.dataset == "enzymeclass":
    model = ClassificationModel(num_classes=7, per_class=True, **head_kwargs)
elif config.dataset == "dti":
    if config.head != "mlp":
        parser.error("--head linear is not supported for dti")
    model = DTIModel(hidden_dim=config.hidden_dim, dropout=config.dropout)
else:
    model = RegressionModel(**head_kwargs)
data = {
    "fluorescence": FluorescenceDataModule,
    "stability": StabilityDataModule,
    "homology": HomologyDataModule,
    "deeploc": DeepLocDataModule,
    "meltome": MeltomeDataModule,
    "meltome_species": MeltomeSpeciesDataModule,
    "tsuboyama": TsuboyamaDataModule,
    "gb1": GB1DataModule,
    "deeploc2": DeepLoc2DataModule,
    "deeploc2_bin": DeepLoc2BinDataModule,
    "scope40_fold": Scope40FoldDataModule,
    "scope40_superfamily": Scope40SuperfamilyDataModule,
    "enzymeclass": EnzymeClassDataModule,
    "ec": ECDataModule,
    "go_mf": GOMFDataModule,
    "go_bp": GOBPDataModule,
    "go_cc": GOCCDataModule,
    "dti": DTIDataModule,
}[config.dataset](
    feature_extract_model=config.model,
    feature_extract_model_source=config.model_source,
    num_workers=config.num_workers,
    batch_size=config.batch_size,
    ablation=config.ablation,
    ablation_maskfrac=config.ablation_maskfrac,
    random_init=config.random_init,
    random_init_seed=config.random_init_seed,
    bn_calib_batches=config.bn_calib_batches,
    calibrate_bn=config.calibrate_bn,
    standardize=config.standardize,
    embed_cache=config.embed_cache,
    layer=config.layer,
)
if config.embed_only:
    data.setup()  # fit and test splits, written to --embed_cache
    print(f"embedded {config.dataset} into {config.embed_cache}")
    raise SystemExit(0)
trainer = pl.Trainer(
    accelerator="auto",
    devices="auto",
    # CPUs without native bf16 run bf16 autocast several times slower than fp32
    precision="bf16-mixed" if torch.cuda.is_available() else "32-true",
    max_epochs=config.max_epochs,
    logger=logger,
    callbacks=[
        # per-run directory: concurrent jobs would overwrite each other's checkpoints
        pl.callbacks.ModelCheckpoint(monitor="val/loss", mode="min", dirpath=f"checkpoints/{logger.run_id}"),
        progress_bar(),
        pl.callbacks.RichModelSummary(),
        pl.callbacks.LearningRateMonitor(),
        pl.callbacks.EarlyStopping(monitor="val/loss", patience=10, mode="min"),
    ],
)
trainer.fit(model, data)
results = trainer.test(model, data, ckpt_path="best")
if config.summary_json:
    with open(config.summary_json, "w") as f:
        json.dump({k: v for r in results for k, v in r.items()}, f, indent=2)
