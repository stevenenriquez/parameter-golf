# Lean Experiment Workflow

This repo already has the important parts: a trainer, a metric, and a hard artifact limit. The goal here is not to add a config system. The goal is to make experiments easy to launch, easy to compare, and easy to promote.

## Principles

- Keep the editable surface small. Most of your work should happen in `train_gpt.py`, with occasional preset edits in `experiments/*.env`.
- Keep one fixed comparison lane. The default lane is `cuda_1xh100_fast`: same machine class, same wallclock budget, same validation cadence. This is the closest thing here to the autoresearch idea of a stable, repeatable research loop.
- Promote sparingly. Only move ideas from `cuda_1xh100_fast` to `cuda_1xh100_long`, then to `cuda_8xh100_timed` or `cuda_8xh100_fun` once they have earned it.
- Every run gets its own folder with the preset, trainer snapshot, resolved env, stdout, and git metadata.

## Files

- `experiments/*.env`: readable presets. Copy one to start a new lane, or override a few values on the command line.
- `scripts/run_experiment.sh`: launches a preset and captures everything into `runs/<name>/<timestamp>/`.
- `scripts/compare_runs.py`: parses existing trainer logs and prints a compact comparison table.
- `scripts/update_run_summaries.py`: writes one minimal `summary.txt` per run and rebuilds the scrollable run journal at `runs/RUNS.csv`.
- `scripts/promote_run.sh`: promotes a promising run into `records/` with a scaffolded `README.md` and `submission.json`.
- `runs/latest`: symlink to the newest run directory.
- `runs/RUNS.csv`: one-line journal of all runs with final result, short note, and `run_id`.

## Suggested Loop

1. Use `mlx_smoke` only to verify that a new code path is not broken.
2. Do almost all real experimentation on `cuda_1xh100_fast`.
3. When a change wins more than once on `cuda_1xh100_fast`, promote it to `cuda_1xh100_long`.
4. Only use `cuda_8xh100_timed` for leaderboard-shaped validation and `cuda_8xh100_fun` for longer non-record runs.

## Commands

Smoke test on a Mac:

```bash
./scripts/run_experiment.sh mlx_smoke
```

Main single-GPU research loop:

```bash
./scripts/run_experiment.sh cuda_1xh100_fast
./scripts/run_experiment.sh cuda_1xh100_fast NAME=qk_gain_17 QK_GAIN_INIT=1.7
./scripts/run_experiment.sh cuda_1xh100_fast NAME=deeper NUM_LAYERS=10 MODEL_DIM=448
```

Promote a promising run:

```bash
./scripts/run_experiment.sh cuda_1xh100_long NAME=qk_gain_17_long QK_GAIN_INIT=1.7
./scripts/run_experiment.sh cuda_8xh100_timed NAME=qk_gain_17_8gpu QK_GAIN_INIT=1.7
./scripts/run_experiment.sh cuda_8xh100_fun NAME=qk_gain_17_4h QK_GAIN_INIT=1.7
```

Compare your runs:

```bash
python3 scripts/compare_runs.py
python3 scripts/compare_runs.py runs records/track_10min_16mb/2026-03-17_NaiveBaseline
python3 scripts/compare_runs.py runs/latest
```

Read the minimal run journal:

```bash
cat runs/RUNS.csv
cat runs/latest/summary.txt
./scripts/run_experiment.sh cuda_1xh100_fast NAME=qk_gain_17 NOTE="raise qk gain only" QK_GAIN_INIT=1.7
```

Promote a run into `records/`:

```bash
./scripts/promote_run.sh runs/latest --track fun --slug qk_gain_17_4h
./scripts/promote_run.sh runs/latest --track timed --slug qk_gain_17_8gpu
./scripts/promote_run.sh records/track_10min_16mb/2026-03-17_NaiveBaseline --track timed --slug baseline_copy --dry-run
```

## What To Modify

- Change `train_gpt.py` when you are testing model, optimizer, batching, or serialization ideas.
- Change or copy a preset in `experiments/` when you are defining a new comparison lane.
- Add `NOTE="..."` on the command line only when the preset diff is not enough to explain the run. Otherwise the summary note is inferred from what changed versus the preset.
- Avoid inventing many presets early. A good default is to keep only four lanes: `mlx_smoke`, `cuda_1xh100_fast`, `cuda_1xh100_long`, and one 8-GPU lane.
- Keep `runs/` for high-velocity experiments. Only move things into `records/` when they are worth preserving or packaging for submission.

## Graduation Criteria For 8xH100

- The idea improves `final_int8_zlib_roundtrip_exact val_bpb` on the fixed `cuda_1xh100_fast` lane.
- The gain is repeatable, not just a single noisy win.
- Artifact size remains comfortably under `16,000,000` bytes after roundtrip.
- You understand the wallclock and validation behavior well enough that an 8-GPU run is unlikely to be wasted on debugging.
