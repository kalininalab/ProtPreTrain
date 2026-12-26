#!/bin/bash
# Embed a downstream dataset with a checkpoint (unless the ckpt is "-": probe an existing cache on a CPU), then run the
# paper-protocol probe with z-scored features: every layer (scripts/layer_probe.py) or the last layer only.
#
#   layer_probe.sh <dataset> <checkpoint|-> <cache dir> <out dir> <n_layers|0> [finetune.py args, e.g. --ablation sequence]
#
# n_layers > 0 embeds with --layer (a cache without per-layer embeddings is embedded again) and writes
# <out dir>/paper_z_layers_<dataset>.json; 0 writes <out dir>/paper_z_<dataset>.json. Queue-file line: `-, bash hpc/layer_probe.sh ...`.
set -euo pipefail
DATASET="${1:?dataset}" CKPT="${2:?checkpoint or -}" CACHE="${3:?cache dir}" OUTDIR="${4:?out dir}" NL="${5:?n_layers}"
shift 5
case "$DATASET" in
    fluorescence | stability | gb1 | tsuboyama) TASK=regression TESTS="" ;;
    deeploc | scope40_fold | scope40_superfamily | enzymeclass) TASK=classification TESTS="" ;;
    homology) TASK=classification TESTS="--tests fold superfamily family" ;;
    ec | go_bp | go_mf | go_cc) TASK=multilabel TESTS="" ;;
    *) echo "unknown dataset $DATASET" >&2; exit 2 ;;
esac
mkdir -p "$OUTDIR"
if [ "$CKPT" != "-" ]; then
    python finetune.py --dataset "$DATASET" --model_source checkpoint --model "$CKPT" --embed_cache "$CACHE" \
        --embed_only --batch_size 256 --num_workers 7 $([ "$NL" -gt 0 ] && echo "--layer $NL") "$@"
fi
# The joblib backend fans out over hundreds of label columns, where a BLAS pool per worker only oversubscribes (512
# threads on 16 cores), so give each worker one thread. The default batched backend is the opposite: one big matmul
# that wants every thread (or the GPU). A single-output task has nothing to fan out over either way.
if [ "$TASK" = multilabel ] && [ "${PROBE_BACKEND:-}" = sklearn ]; then
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
fi
if [ "$NL" -gt 0 ]; then
    python scripts/layer_probe.py --cache "$CACHE" --task "$TASK" $TESTS --out "$OUTDIR/paper_z_layers_$DATASET.json"
else
    python scripts/paper_probe.py --cache "$CACHE" --task "$TASK" $TESTS --standardize --out "$OUTDIR/paper_z_$DATASET.json"
fi
