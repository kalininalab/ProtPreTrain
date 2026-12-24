#!/bin/bash
# Embed a downstream dataset with a checkpoint, then score the embeddings with PLMSommelier's probe protocol.
#
#   embed_probe.sh <dataset> <task> <checkpoint> <cache dir> <out json>
#
# Writes <out json> (raw) and <out>_z.json (standardized, the protocol the paper reports).
# <task> is regression, classification or multilabel (scripts/paper_probe.py). Runs as a GPU job: the embedding is the
# expensive part, the probe fits on the CPU afterwards. Queue-file line: `-, bash hpc/embed_probe.sh ...`.
set -euo pipefail
DATASET="${1:?dataset}" TASK="${2:?task}" CKPT="${3:?checkpoint}" CACHE="${4:?cache dir}" OUT="${5:?out json}"
python finetune.py --dataset "$DATASET" --model_source checkpoint --model "$CKPT" --embed_cache "$CACHE" \
    --embed_only --batch_size 256 --num_workers 7
python scripts/paper_probe.py --cache "$CACHE" --task "$TASK" --out "$OUT"
python scripts/paper_probe.py --cache "$CACHE" --task "$TASK" --standardize --out "${OUT%.json}_z.json"
