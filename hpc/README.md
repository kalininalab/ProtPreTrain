# Running STEP on the Saarland HPC (conduit, HTCondor)

The cluster only accepts containerised jobs (`universe = docker`). The image `ghcr.io/ilsenatorov/step` carries
**only the environment** (installed from `uv.lock`); the code is a git clone on the shared filesystem that every job
mounts. A code change needs a `git pull` on the cluster, not a rebuild. Rebuild the image (`hpc/build.sh`, on a
machine with docker) only when `pyproject.toml`/`uv.lock` change.

**The submit node has a 2 GB memory limit.** Run nothing heavier than `git`, `condor_*` and the stdlib-only queue
generator (`python3 scripts/benchmark.py ... --condor`) there. Everything else - data preparation, training,
aggregation, MLflow merging - is a job (`hpc/cpu.sub` or `hpc/gpu.sub`).

## Layout

```
/home/s8ilsena/step/          # `root` in hpc/common.sub (on /home: the group /scratch quota is ~full)
├── ProtPreTrain/             # git clone, branch hpc - submit from here
│   └── data -> ../data
├── data/                     # foldcomp databases (+ processed HDF5); downstream raw files in data/<task>/raw
├── runs/                     # your runs: checkpoints, per-job MLflow stores, summaries
├── bench/                    # scripts/benchmark.py --out
├── cache/                    # torch / HF / matplotlib caches
└── runlogs/                  # condor .out / .err / .log
```

## One-time setup

```bash
ssh conduit
git clone -b hpc git@github.com:kalininalab/ProtPreTrain.git /tmp/step-bootstrap
bash /tmp/step-bootstrap/hpc/setup_cluster.sh
```

Downstream datasets are fetched by `scripts/download_downstream.py`, which pins every file by SHA-256. Their structure
files are in the private GitHub repo `ilsenatorov/step-data`, so fetch them on a machine with `gh` and access to it, copy
them over, and verify on the submit node (the script is standard library only):

```bash
python scripts/download_downstream.py homology
rsync -a data/homology/raw/ conduit:/home/s8ilsena/step/data/homology/raw/
ssh conduit 'cd /home/s8ilsena/step/ProtPreTrain && python3 scripts/download_downstream.py --check homology'
```

DeepLoc (`--dataset deeploc`, 10-class subcellular localization) is the exception: it is built by a CPU job,
`condor_submit -a 'runfile=hpc/runs/build_deeploc.txt' hpc/cpu.sub`. It downloads DeepLoc 1.0, the PEER split and
the ~3 GB `afdb_swissprot_v4` foldcomp database into `data/`, and writes `data/deeploc/raw/` (~120 MB; ~1 min and
~1.2 GB RAM once the database is there). Check its outputs with `--check deeploc` afterwards.

## Jobs

Two submit files, one queue-file format. Each line of a queue file is one job:

```
<mlflow store | ->, <command>
/home/s8ilsena/step/runs/demo/mlflow.db, python train.py --dataset m_jannaschii ... --ckpt_dir ... --resume auto
```

The first column is that job's own MLflow SQLite store (`-` for jobs that log nothing). One store per job because
SQLite locking is not safe across nodes on NFS. Commands must not contain commas: condor splits columns on them.

```bash
cd /home/s8ilsena/step/ProtPreTrain
condor_submit -a 'runfile=hpc/runs/smoke.txt' hpc/gpu.sub                 # GPU, image, mounts, network
condor_submit -a 'runfile=hpc/runs/prepare_afdb_rep_v4.txt' hpc/cpu.sub   # download + process before pretraining
condor_submit -a 'runfile=hpc/runs/pretrain_demo.txt' hpc/gpu.sub
condor_submit -a 'runfile=hpc/runs/finetune_demo.txt' hpc/gpu.sub         # after pretrain_demo finished
```

`condor_submit -a` inserts its argument just before the `queue` line, so it overrides any setting, e.g. a 4-GPU DDP
pretraining run: `-a 'request_GPUs=4' -a 'request_CPUs=32' -a 'request_memory=128G'`. Defaults are 1 GPU / 8 CPUs /
32 GB: modest asks match far more slots on this pool. Pass `--num_workers 7` (CPUs - 1) to train.py/finetune.py.

For pretraining on whatever GPU matches, add `--global_batch_size G` to train.py: `--batch_size` is then the per-GPU
batch on an 80 GB card, scaled down to the GPU's memory, with gradients accumulated so the optimizer batch stays `G`
(steps, LR schedule and logged hyperparameters don't depend on the hardware).

| Queue file | Submit with | What |
|---|---|---|
| `smoke.txt` | gpu.sub | `hpc/smoke.py`: versions, GPU, kernels, foldcomp server reachable |
| `prepare_<db>.txt` | cpu.sub | `scripts/prepare_data.py`: download + process a foldcomp DB, cache lengths |
| `build_deeploc.txt` | cpu.sub | `scripts/build_deeploc.py`: DeepLoc raw files, structures from afdb_swissprot_v4 |
| `pretrain_demo.txt` | gpu.sub | small restart-safe pretraining run on m_jannaschii |
| `finetune_demo.txt` | gpu.sub | fluorescence probe of the demo checkpoint, 2 head seeds |
| `aggregate.txt` | cpu.sub | `scripts/aggregate_results.py` over every store -> `results.csv` |
| `bench_table.txt` | cpu.sub | `scripts/benchmark.py table` |
| `merge_mlflow.txt` | cpu.sub | merge every store into `merged.db` for `mlflow ui` |
| `dynamics_analyze.txt` | cpu.sub | `scripts/benchmark.py dynamics analyze` (see Pretraining dynamics) |

### The benchmark matrix

`scripts/benchmark.py` writes queue files instead of running when given `--condor` (stdlib only - fine on the
submit node). The probe file needs the finished pretraining runs' `pretrain.json`, so generate it afterwards:

```bash
python3 scripts/benchmark.py --out /home/s8ilsena/step/bench pretrain --preset scale --seeds 0 1 2 \
    --condor hpc/runs/bench_pretrain.txt -- --num_workers 7
condor_submit -a 'runfile=hpc/runs/bench_pretrain.txt' hpc/gpu.sub
# ...once they have finished:
python3 scripts/benchmark.py --out /home/s8ilsena/step/bench probe --condor hpc/runs/bench_probe.txt -- --num_workers 7
condor_submit -a 'runfile=hpc/runs/bench_probe.txt' hpc/gpu.sub
# other downstream datasets (homology is the default): fluorescence, stability, deeploc
python3 scripts/benchmark.py --out /home/s8ilsena/step/bench probe --dataset stability \
    --condor hpc/runs/bench_probe_stability.txt -- --num_workers 7
condor_submit -a 'runfile=hpc/runs/bench_probe_stability.txt' hpc/gpu.sub
condor_submit -a 'runfile=hpc/runs/bench_table.txt' hpc/cpu.sub   # -> bench/results.md
```

Homology probes write `probe_h<seed>.{json,log,mlflow.db}` and cache embeddings in `<run>/embeddings/`; any other
dataset writes `probe_<dataset>_h<seed>.*` and `<run>/embeddings_<dataset>/`. `table` reports every dataset that has
results (metrics per dataset: `PROBE_METRICS` in the script). A run whose summary json already exists is skipped, so
regenerating a queue file after failures only resubmits what is missing. `probe` runs a linear probe
(`--head mlp` for an MLP) (`probe_lin_h<seed>`, `probe_<dataset>_lin_h<seed>`; `table --head linear` -> `results_linear.md`). `--preset scale` needs
`prepare_afdb_rep_v4.txt` to have finished first.

### Rerunning probes after a protocol change

`probe` skips runs whose summary json exists, so move the old probe outputs aside first (a plain loop is fine on the
submit node):

```bash
cd /home/s8ilsena/step/bench
for d in */; do mkdir -p "$d/probe_v1"; find "$d" -maxdepth 1 -name 'probe_*' ! -name probe_v1 -exec mv {} "$d/probe_v1/" \; ; done
```

Pretrained-encoder embedding caches (`embeddings*/`) stay valid across probe-protocol changes that only touch the head
or standardization. Random-init caches carry a `key.json`, and a cache written under another key (or none) is dropped
and recomputed automatically.

### Pretraining dynamics

How does downstream performance grow with pretraining, and does it track the pretraining loss? `benchmark.py
dynamics` pretrains one config (`+invariant` by default, `--config`) with checkpoints kept at log-spaced steps
(`--keep_steps`, default `0 double=500 final`: 0, 500, 1k, 2k, ..., 64k and 77,345 at the scale preset, 10
checkpoints), then probes every kept checkpoint on every downstream dataset. Step 0 is the untrained network; its
probes run with `--calibrate_bn`, so its BatchNorm stats come from data as for the `random_init` control.

```bash
cd /home/s8ilsena/step/ProtPreTrain
python3 scripts/benchmark.py --out /home/s8ilsena/step/bench dynamics pretrain --seeds 0 \
    --condor hpc/runs/bench_dynamics_pretrain.txt -- --num_workers 7
condor_submit -a 'runfile=hpc/runs/bench_dynamics_pretrain.txt' hpc/gpu.sub      # 1 job per seed, ~5 h
# any time after the first checkpoints appear; re-run later for the rest (finished probes are skipped):
python3 scripts/benchmark.py --out /home/s8ilsena/step/bench dynamics probe \
    --condor hpc/runs/bench_dynamics_probe.txt -- --num_workers 7
condor_submit -a 'runfile=hpc/runs/bench_dynamics_probe.txt' hpc/gpu.sub         # 10 x 4 x 3 = 120 jobs per seed
condor_submit -a 'runfile=hpc/runs/dynamics_analyze.txt' hpc/cpu.sub             # -> bench/dynamics/dynamics.md
```

- Each kept checkpoint is `checkpoints/step_<N>.ckpt` (weights only, ~130 MB at 32M params; ~1.3 GB per seed) plus
  `step_<N>.json`: validation losses of those weights (fixed noise, so steps compare cleanly), mean train loss over
  the last 200 steps, epoch, lr. A checkpoint counts once its json exists. MLflow has the same values as `kept/...`.
- Probes of step N live in `<run>/probes/step_<N>/` (`probe_*.json`, logs, stores, one embedding cache per dataset,
  a few hundred MB per step). `--datasets`, `--head_seeds` and `--steps` narrow the queue.
- More than 150 jobs (e.g. 3 seeds: 360) are split into `bench_dynamics_probe_part<i>.txt`; submit each.
- Don't regenerate the probe file while its jobs are still queued: unfinished probes have no json yet, so they would
  be queued twice.
- `analyze` writes `dynamics.csv` (one row per seed x step: pretraining losses, probe mean/std over head seeds),
  `dynamics_corr.csv` (Pearson and Spearman of each probe metric against `val/loss`, `val/noise_loss`,
  `val/pred_loss`, `val/pred_acc`, the train loss and log10 step, pooled over seeds), `dynamics.md`,
  `dynamics_vs_step.png` and `dynamics_vs_loss.png`.

### The full pretraining run, probed while it trains

The final model trains on the whole afdb_rep_v4 (`--preset full`: the scale model, all 2.24M structures, 10 epochs)
through the dynamics machinery, so it keeps checkpoints at steps 0, 500, 1k, 2k, 4k, ... and the last step. A watcher
job on the submit node (`hpc/watch.sub`, scheduler universe) checks every 15 min for new kept checkpoints and queues
one GPU job per checkpoint: it embeds the four downstream datasets once, trains a linear head on each
(one head seed), and refreshes `<out>/dynamics/dynamics.{csv,md}`, `dynamics_vs_step.png` and `dynamics_vs_loss.png`.

```bash
cd /home/s8ilsena/step/ProtPreTrain
python3 scripts/benchmark.py --out /home/s8ilsena/step/full dynamics pretrain --config +invariant --preset full \
    --condor hpc/runs/full_pretrain.txt -- --num_workers 7
condor_submit -a 'request_GPUs=2' -a 'request_CPUs=16' -a 'request_memory=64G' \
    -a 'runfile=hpc/runs/full_pretrain.txt' hpc/gpu.sub          # DDP: one process per GPU, 7 loader workers each
condor_submit -a 'config=+invariant' hpc/watch.sub               # exits once training is done and all is queued
# afterwards, the final checkpoint with all head seeds:
python3 scripts/benchmark.py --out /home/s8ilsena/step/full dynamics probe --config +invariant --steps <last step> \
    --heads linear --head_seeds 0 1 2 --condor hpc/runs/full_final_probe.txt -- --num_workers 7
```

- Steps count optimizer steps, so the schedule depends on the GPU count: with DDP the global batch is
  32 × GPUs and an epoch has proportionally fewer steps.
- Each queued checkpoint gets `probes/step_<N>/queued`. Delete it to queue that checkpoint again (after a failed
  job); restarting the watcher is safe. `watch.<cluster>.out` in `runlogs/` logs each round.
- Probe stores sit next to their jsons (`probes/step_<N>/<stem>.mlflow.db`), one per probe.

## Accounting groups

The account is mapped to two groups (checked 2026-12-13). Each has its own quota of 544, and unused quota is not
shared between them. A job counts as 24 × GPUs + CPUs (8 GPUs + 64 CPUs = 256, 1 GPU + 8 CPUs = 32).

| Group | How to use it |
|---|---|
| `chair_kalinina.general` | the default |
| `chair_kalinina.long_running` | `condor_submit -a 'accounting_group=chair_kalinina.long_running' -a 'runfile=...' hpc/gpu.sub` |

- Idle jobs with `submitter limit exceeded` in `condor_q -better-analyze` mean the group's quota is full: submit to
  the other one. Usage per group: `condor_userprio -allusers -all | grep -E '^chair_kalinina|s8ilsena'`.
- Despite the name, no runtime or preemption rule specific to `long_running` was found in the readable scheduler
  config (the cluster wiki could not be read).
- The quotas are shared with the rest of the chair.
- A queued job's group cannot be changed: remove it and submit it again. The probe watcher (`hpc/watch.sub`) submits
  to the default group.
- Not yet tried: nothing had been submitted to `long_running` from this account when this was written.

## Restarts

Pretraining queued through these files uses `--ckpt_dir <run>/checkpoints --resume auto`: `last.ckpt` is refreshed at
every epoch end (and every `--ckpt_every_n_steps` steps if set), and a rerun of the same command continues from it in
the same MLflow run. Kept checkpoints (`--keep_ckpt_steps`) resume too: steps already kept are not redone, and a step
reached again after a crash is rewritten, checkpoint and json together. The rerun must be the *same* command: MLflow
refuses a changed hyperparameter (e.g. `--max_epochs`) on the continued run. `gpu.sub` sets `max_retries = 2`, so a job that crashes is restarted automatically; one that is
removed can simply be resubmitted.

## Results and MLflow

Each job writes its own store. To read them:

- `aggregate.txt` (cpu job) -> `/home/s8ilsena/step/results.csv`, mean ± 95% CI over seeds.
- Browse in the MLflow UI on your own machine:

  ```bash
  rsync -a --include='*/' --include='*.db' --exclude='*' conduit:/home/s8ilsena/step/ step_stores/
  python scripts/merge_mlflow.py --src 'step_stores/*/**/*.db' --dest sqlite:///merged.db
  mlflow ui --backend-store-uri sqlite:///merged.db
  ```

## Monitoring

```bash
condor_q -nobatch                 # your jobs
condor_q -better-analyze <id>     # why is it idle?
condor_tail -f <id>               # follow stdout
condor_ssh_to_job <id>            # shell inside the running container
condor_rm <id>
tail -f ../runlogs/gpu.<cluster>.<proc>.out
```

## Gotchas

- **Never add `environment = ...` to a submit file.** The cluster injects `HOME` only when it is unset, and the home
  mount depends on it. Put variables in `hpc/job.sh`.
- **`GPUs_Capability >= 7.5` is load-bearing.** The cu130 torch wheels carry sm_75..sm_120 (A100, L40S, H200,
  Blackwell); the P100/V100 nodes would fail at the first kernel launch. They also need a CUDA 13 driver, which every
  node has (2026-10).
- **At most 150 jobs per `condor_submit`** (`SUBMIT_REQUIREMENT_MaxMaterializations`). Split bigger queue files.
- **HTTPS to github.com fails from the submit nodes**; clone and pull over SSH.
- **Shared data is prepared once.** Concurrent jobs that need the same foldcomp database, downstream dataset or
  `--embed_cache` file-lock it: one prepares, the rest wait. Still, run `prepare_<db>.txt` before a big pretraining
  batch so GPU jobs don't sit idle waiting for a download.
- **Images are pinned by content tag** (`env-<hash of uv.lock + hpc/Dockerfile>`) in `hpc/common.sub`;
  `hpc/build.sh` updates that line after pushing - commit it. Never point jobs at `:latest`: execute nodes cache
  images and do not re-pull a tag they already have, so a rebuilt `:latest` keeps running the old image there.
  The first pull of a new image on a node takes a few minutes (several GB).
- **Triton needs a C compiler at runtime** (torch 2.14 JIT-compiles some eager-mode kernels), so the image carries
  `gcc`; without it training dies at the first backward pass.
- **The group `/scratch` quota (10 TiB, shared) was at 9.84 TiB on 2026-10-04.** A full quota refuses every write,
  even a symlink. Check `/scratch/chair_kalinina/.quota_info` before moving `root` there.
