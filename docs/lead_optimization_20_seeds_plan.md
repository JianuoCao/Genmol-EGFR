# Lead Optimization 20-Seed Run Plan

## Goal

Run GenMol lead optimization with 20 random seeds for every target and every original parent molecule.

Experiment matrix:

```text
targets: parp1, fa7, 5ht1b, braf, jak2
start_mol_idx: 0, 1, 2
seeds: 0, 1, 2, ..., 19
similarity threshold: 0.4
```

Total runs for one method:

```text
5 targets x 3 parent molecules x 20 seeds = 300 runs
```

If comparing random baseline against attribution remasking:

```text
300 random runs + 300 attribution runs = 600 runs
```

## Working Directory

Run commands from the project directory:

```bash
cd /home/zhangxs/ancy/genmol-ancy
conda activate genmol
```

If `conda activate` is not available in the shell, use:

```bash
/home/zhangxs/anaconda3/bin/conda run --no-capture-output -n genmol python ...
```

For long tmux/screen runs, prefer the explicit Python path below. This avoids the case where the shell prompt shows `(genmol)` but `python` is not actually the GenMol environment Python.

```bash
PYTHON=/home/zhangxs/anaconda3/envs/genmol/bin/python
```

Check the environment before launching many runs:

```bash
cd /home/zhangxs/ancy/genmol-ancy
/home/zhangxs/anaconda3/envs/genmol/bin/python -c "import sys, pandas, rdkit; print(sys.executable); print('env ok')"
```

Expected first line:

```text
/home/zhangxs/anaconda3/envs/genmol/bin/python
```

## Single-Run Command

Random baseline:

```bash
PYTHON=/home/zhangxs/anaconda3/envs/genmol/bin/python
CUDA_VISIBLE_DEVICES=0 ${PYTHON} scripts/exps/lead/run.py \
  -o parp1 \
  -i 0 \
  -d 0.4 \
  -s 0 \
  -m ../genmol-0/ckpts/model.ckpt \
  --remask_strategy random
```

Attribution remasking:

```bash
PYTHON=/home/zhangxs/anaconda3/envs/genmol/bin/python
CUDA_VISIBLE_DEVICES=0 ${PYTHON} scripts/exps/lead/run.py \
  -o parp1 \
  -i 0 \
  -d 0.4 \
  -s 0 \
  -m ../genmol-0/ckpts/model.ckpt \
  --remask_strategy attribution \
  --attribution_scorer population \
  --attribution_temp 0.5
```

Output files are written to:

```text
scripts/exps/lead/results/
```

Random result naming:

```text
{target}_id{start_mol_idx}_thr0.4_{seed}.csv
```

Attribution result naming:

```text
{target}_id{start_mol_idx}_thr0.4_{seed}_attribution_population_t0p5.csv
```

## Recommended GPU Execution With tmux

### Step 1: Create a tmux session

```bash
tmux new -s genmol_lead20
```

### Step 2: Initialize every tmux pane

Inside each tmux pane, run:

```bash
cd /home/zhangxs/ancy/genmol-ancy
PYTHON=/home/zhangxs/anaconda3/envs/genmol/bin/python
mkdir -p scripts/exps/lead/logs/lead20
${PYTHON} -c "import sys, pandas, rdkit; print(sys.executable); print('env ok')"
```

Use multiple GPUs by assigning different seed ranges to different tmux panes or windows.

Example: split 20 seeds across 4 GPUs.

```text
GPU 0: seeds 0-4
GPU 1: seeds 5-9
GPU 2: seeds 10-14
GPU 3: seeds 15-19
```

### tmux Useful Keys

```text
Ctrl-b d        detach session
tmux attach -t genmol_lead20
Ctrl-b "        split pane horizontally
Ctrl-b %        split pane vertically
Ctrl-b arrow    switch pane
Ctrl-b c        create new window
Ctrl-b ,        rename current window
```

### Step 3: Start one command per pane

Open four panes. In each pane, run the initialization commands above, then paste one of the GPU commands below.

If you want to use GPUs `0,1,2,3`:

```text
Pane 1: GPU_ID=0, SEED_START=0,  SEED_END=4
Pane 2: GPU_ID=1, SEED_START=5,  SEED_END=9
Pane 3: GPU_ID=2, SEED_START=10, SEED_END=14
Pane 4: GPU_ID=3, SEED_START=15, SEED_END=19
```

If GPU `0/1` are busy, use another set, for example:

```text
Pane 1: GPU_ID=2, SEED_START=0,  SEED_END=4
Pane 2: GPU_ID=3, SEED_START=5,  SEED_END=9
Pane 3: GPU_ID=4, SEED_START=10, SEED_END=14
Pane 4: GPU_ID=5, SEED_START=15, SEED_END=19
```

## Random Baseline Loop

Run one shard per GPU. Change `GPU_ID`, `SEED_START`, and `SEED_END` for each pane.

```bash
cd /home/zhangxs/ancy/genmol-ancy
PYTHON=/home/zhangxs/anaconda3/envs/genmol/bin/python
mkdir -p scripts/exps/lead/logs/lead20

GPU_ID=0
SEED_START=0
SEED_END=4

for target in parp1 fa7 5ht1b braf jak2; do
  for start_id in 0 1 2; do
    for seed in $(seq ${SEED_START} ${SEED_END}); do
      out="scripts/exps/lead/results/${target}_id${start_id}_thr0.4_${seed}.csv"
      log="scripts/exps/lead/logs/lead20/random_${target}_id${start_id}_seed${seed}.log"

      if [ -s "$out" ] && [ "$(wc -l < "$out")" -ge 1000 ]; then
        echo "[skip] $out"
        continue
      fi

      echo "[run] gpu=${GPU_ID} target=${target} start_id=${start_id} seed=${seed}"
      if ! CUDA_VISIBLE_DEVICES=${GPU_ID} ${PYTHON} scripts/exps/lead/run.py \
        -o ${target} \
        -i ${start_id} \
        -d 0.4 \
        -s ${seed} \
        -m ../genmol-0/ckpts/model.ckpt \
        --remask_strategy random \
        > "$log" 2>&1; then
        echo "[failed] target=${target} start_id=${start_id} seed=${seed}; see ${log}"
        exit 1
      fi
    done
  done
done
```

For the other panes:

```text
GPU_ID=1, SEED_START=5,  SEED_END=9
GPU_ID=2, SEED_START=10, SEED_END=14
GPU_ID=3, SEED_START=15, SEED_END=19
```

## Attribution Loop

Run this only if comparing the new method against random baseline.

```bash
cd /home/zhangxs/ancy/genmol-ancy
PYTHON=/home/zhangxs/anaconda3/envs/genmol/bin/python
mkdir -p scripts/exps/lead/logs/lead20

GPU_ID=0
SEED_START=0
SEED_END=4

for target in parp1 fa7 5ht1b braf jak2; do
  for start_id in 0 1 2; do
    for seed in $(seq ${SEED_START} ${SEED_END}); do
      out="scripts/exps/lead/results/${target}_id${start_id}_thr0.4_${seed}_attribution_population_t0p5.csv"
      log="scripts/exps/lead/logs/lead20/attribution_${target}_id${start_id}_seed${seed}.log"

      if [ -s "$out" ] && [ "$(wc -l < "$out")" -ge 1000 ]; then
        echo "[skip] $out"
        continue
      fi

      echo "[run] gpu=${GPU_ID} target=${target} start_id=${start_id} seed=${seed}"
      if ! CUDA_VISIBLE_DEVICES=${GPU_ID} ${PYTHON} scripts/exps/lead/run.py \
        -o ${target} \
        -i ${start_id} \
        -d 0.4 \
        -s ${seed} \
        -m ../genmol-0/ckpts/model.ckpt \
        --remask_strategy attribution \
        --attribution_scorer population \
        --attribution_temp 0.5 \
        > "$log" 2>&1; then
        echo "[failed] target=${target} start_id=${start_id} seed=${seed}; see ${log}"
        exit 1
      fi
    done
  done
done
```

## screen Alternative

Create one screen session per GPU:

```bash
screen -S lead20_gpu0
```

Inside the screen:

```bash
cd /home/zhangxs/ancy/genmol-ancy
PYTHON=/home/zhangxs/anaconda3/envs/genmol/bin/python
mkdir -p scripts/exps/lead/logs/lead20
${PYTHON} -c "import sys, pandas, rdkit; print(sys.executable); print('env ok')"
```

Paste the loop for that GPU shard.

Detach:

```text
Ctrl-a d
```

Reattach:

```bash
screen -r lead20_gpu0
```

List sessions:

```bash
screen -ls
```

## Monitoring

Check GPU usage:

```bash
nvidia-smi
```

Check running GenMol processes:

```bash
ps -ef | grep "scripts/exps/lead/run.py" | grep -v grep
```

Check logs:

```bash
tail -f scripts/exps/lead/logs/lead20/random_parp1_id0_seed0.log
```

Check whether a result file is complete:

```bash
wc -l scripts/exps/lead/results/parp1_id0_thr0.4_0.csv
```

A complete default run should have:

```text
1000 rows
```

because:

```text
num_iter = 10
num_gen = 100
10 x 100 = 1000
```

If a shard finishes in a few seconds, it almost certainly failed. Check the logs:

```bash
tail -n 80 scripts/exps/lead/logs/lead20/random_jak2_id2_seed4.log
```

Common environment error:

```text
ModuleNotFoundError: No module named 'pandas'
```

Fix: use the explicit GenMol Python path in the loop:

```bash
PYTHON=/home/zhangxs/anaconda3/envs/genmol/bin/python
CUDA_VISIBLE_DEVICES=${GPU_ID} ${PYTHON} scripts/exps/lead/run.py ...
```

## After Running

Create or update summary tables from the completed CSV files.

Useful summaries to produce:

```text
1. Per-run summary
2. Per-parent mean over 20 seeds
3. Random vs attribution pairwise comparison
4. Start DS vs optimized DS delta
```

Important definitions:

```text
Top DS:
  Best docking score among generated molecules in one run.

Mean DS:
  Average docking score over all generated molecules in one run.

Delta vs start:
  If using optimized-minus-start:
    optimized DS - original start DS

  If using start-minus-optimized:
    original start DS - optimized DS
```

For this project's stored DS values:

```text
larger DS is better
```

So `optimized DS - start DS > 0` means the generated molecule improved over the original parent molecule.
