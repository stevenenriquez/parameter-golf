#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  ./scripts/run_experiment.sh <preset-or-path> [KEY=VALUE ...]

Examples:
  ./scripts/run_experiment.sh mlx_smoke
  ./scripts/run_experiment.sh cuda_1xh100_fast NAME=qk_gain_sweep QK_GAIN_INIT=1.7
  ./scripts/run_experiment.sh experiments/cuda_8xh100_fun.env NAME=4h_try MAX_WALLCLOCK_SECONDS=7200
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" || $# -lt 1 ]]; then
  usage
  exit 0
fi

preset_arg="$1"
shift

if [[ "$preset_arg" == */* || "$preset_arg" == *.env ]]; then
  preset_path="$preset_arg"
else
  preset_path="$repo_root/experiments/${preset_arg}.env"
fi

if [[ ! -f "$preset_path" ]]; then
  echo "Preset not found: $preset_path" >&2
  exit 1
fi

set -a
# shellcheck disable=SC1090
source "$preset_path"
set +a

for override in "$@"; do
  if [[ "$override" != *=* ]]; then
    echo "Invalid override: $override" >&2
    echo "Overrides must look like KEY=VALUE" >&2
    exit 1
  fi
  export "$override"
done

preset_name="$(basename "$preset_path" .env)"
export PRESET_NAME="$preset_name"
name="${NAME:-$preset_name}"
safe_name="$(printf '%s' "$name" | tr -cs 'A-Za-z0-9._-' '_')"
timestamp="$(date +%Y%m%d_%H%M%S)"

export TRAINER="${TRAINER:-train_gpt.py}"
export DATA_PATH="${DATA_PATH:-./data/datasets/fineweb10B_sp1024}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-./data/tokenizers/fineweb_1024_bpe.model}"
export VOCAB_SIZE="${VOCAB_SIZE:-1024}"
export RUN_ID="${RUN_ID:-${safe_name}_${timestamp}}"

run_dir="$repo_root/runs/$safe_name/$timestamp"
mkdir -p "$run_dir"
ln -sfn "$run_dir" "$repo_root/runs/latest"

cp "$preset_path" "$run_dir/preset.env"
cp "$repo_root/$TRAINER" "$run_dir/$(basename "$TRAINER")"

if git -C "$repo_root" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git -C "$repo_root" rev-parse HEAD > "$run_dir/git_commit.txt"
  git -C "$repo_root" branch --show-current > "$run_dir/git_branch.txt"
  git -C "$repo_root" status --short > "$run_dir/git_status.txt"
fi

resolved_env="$run_dir/resolved.env"
resolved_vars=(
  NAME NOTE PRESET_NAME RUN_ID TRAINER NPROC_PER_NODE OUT_DIR
  DATA_PATH TOKENIZER_PATH VOCAB_SIZE
  ITERATIONS MAX_WALLCLOCK_SECONDS TRAIN_BATCH_TOKENS TRAIN_SEQ_LEN
  VAL_BATCH_SIZE VAL_LOSS_EVERY TRAIN_LOG_EVERY
  NUM_LAYERS MODEL_DIM NUM_HEADS NUM_KV_HEADS MLP_MULT
  TIE_EMBEDDINGS TIED_EMBED_LR TIED_EMBED_INIT_STD
  EMBED_LR HEAD_LR MATRIX_LR SCALAR_LR
  MUON_MOMENTUM MUON_BACKEND_STEPS MUON_MOMENTUM_WARMUP_START MUON_MOMENTUM_WARMUP_STEPS
  BETA1 BETA2 ADAM_EPS GRAD_CLIP_NORM
  WARMUP_STEPS WARMDOWN_ITERS QK_GAIN_INIT ROPE_BASE LOGIT_SOFTCAP
  GRAD_ACCUM_STEPS MLX_MAX_MICROBATCH_TOKENS LOGIT_CHUNK_TOKENS
)

if [[ "$TRAINER" == *"mlx"* ]]; then
  export OUT_DIR="${OUT_DIR:-$run_dir}"
  command=(python3 "$repo_root/$TRAINER")
else
  export NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
  command=(torchrun --standalone --nproc_per_node="$NPROC_PER_NODE" "$repo_root/$TRAINER")
fi

{
  for var_name in "${resolved_vars[@]}"; do
    if [[ -n "${!var_name-}" ]]; then
      printf '%s=%q\n' "$var_name" "${!var_name}"
    fi
  done
} > "$resolved_env"

command_file="$run_dir/command.sh"
{
  echo "#!/usr/bin/env bash"
  echo "set -euo pipefail"
  echo "cd $(printf '%q' "$repo_root")"
  while IFS= read -r line; do
    echo "export $line"
  done < "$resolved_env"
  printf '%q ' "${command[@]}"
  echo
} > "$command_file"
chmod +x "$command_file"

stdout_log="$run_dir/stdout.log"
echo "run_dir=$run_dir"
echo "run_id=$RUN_ID"
printf 'command='
printf '%q ' "${command[@]}"
echo

set +e
(
  cd "$repo_root"
  "${command[@]}"
) 2>&1 | tee "$stdout_log"
status=${PIPESTATUS[0]}
set -e

cuda_log="$repo_root/logs/$RUN_ID.txt"
if [[ -f "$cuda_log" ]]; then
  cp "$cuda_log" "$run_dir/trainer.log"
fi

echo "$status" > "$run_dir/exit_code.txt"

if ! python3 "$repo_root/scripts/update_run_summaries.py" "$run_dir" >/dev/null; then
  echo "Warning: failed to update run summaries." >&2
fi

if [[ $status -ne 0 ]]; then
  echo "Run failed with exit code $status" >&2
  echo "See $stdout_log" >&2
  echo "Summary: $run_dir/summary.txt" >&2
  exit "$status"
fi

echo "Run completed successfully."
echo "Summary: $run_dir/summary.txt"
echo "Run journal: $repo_root/runs/RUNS.csv"
echo "Compare with: python3 scripts/compare_runs.py $run_dir"
