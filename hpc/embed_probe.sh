#!/bin/bash
# Embed a downstream dataset with a checkpoint, then score the embeddings with PLMSommelier's probe protocol.
#
#   embed_probe.sh <dataset> <task> <checkpoint> <cache dir> <out json> [ablation]
#
# [ablation] is none (default), sequence or structure: the probe-time modality ablation. The cache does not key on
# it, so give each mode its own cache dir.
# Writes <out json> (raw) and, beside it, the standardized probe the paper reports, named paper_z_<rest> so that
# step-paper's sync_results.sh picks it up; <out json> must therefore be called paper_<rest>.json.
# <task> is regression, classification or multilabel (scripts/paper_probe.py). Runs as a GPU job: the embedding is the
# expensive part, the probe fits on the CPU afterwards. Queue-file line: `-, bash hpc/embed_probe.sh ...`.
set -euo pipefail
DATASET="${1:?dataset}" TASK="${2:?task}" CKPT="${3:?checkpoint}" CACHE="${4:?cache dir}" OUT="${5:?out json}"
ABLATION="${6:-none}"
# Before the embedding, not after it: a bad name should cost a second, not an hour of GPU.
case "$(basename "$OUT")" in paper_*) ;; *) echo "out json must be named paper_<rest>.json, got $OUT" >&2; exit 1 ;; esac
python finetune.py --dataset "$DATASET" --model_source checkpoint --model "$CKPT" --embed_cache "$CACHE" \
    --embed_only --batch_size 256 --num_workers 7 --ablation "$ABLATION"
python scripts/paper_probe.py --cache "$CACHE" --task "$TASK" --out "$OUT"
python scripts/paper_probe.py --cache "$CACHE" --task "$TASK" --standardize \
    --out "$(dirname "$OUT")/paper_z_$(basename "$OUT" | cut -c7-)"
