#!/bin/bash
# One run of the unmodified official DreamerV3 (danijar/dreamerv3) on Atari-100k,
# the reference arm for this template's port:
#
#   sbatch --job-name=... --output=... slurm/official_dreamer.sbatch OUT_ROOT TASK SEED [flag...]
#   e.g. OUT_ROOT=~/runs/dreamer-parity  TASK=bank_heist  SEED=1
#
# The official defaults are kept: `--configs atari100k` is train ratio 256,
# bfloat16, 1.1e5 agent steps. Only the logger output is changed (jsonl).
# Scores are the training-episode returns in $OUT_ROOT/official/<task>-seed<N>/.
# JAX_VERSION overrides the pinned jax, whose CUDA libraries predate Blackwell GPUs.
#
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append

set -euo pipefail

OUT_ROOT=$1 TASK=$2 SEED=$3
shift 3
COMMIT=e01491fad6434b2245a3b8ca201dd7faedcc458c
JAX_VERSION="${JAX_VERSION:-0.4.33}"
CELL="${TASK}-seed${SEED}"
OUT="$OUT_ROOT/official/$CELL"
DONE="$OUT_ROOT/done/official-$CELL.done"

echo "===== $(date -Is)  job=$SLURM_JOB_ID  restart=${SLURM_RESTART_COUNT:-0}  host=$(hostname)  jax=$JAX_VERSION"
nvidia-smi -L || true
[[ -f "$DONE" ]] && { echo "already done"; exit 0; }

NODE_CACHE="${NODE_CACHE:-/scratch/node-cache/$(id -u)}"
[[ -d "$NODE_CACHE" && -w "$NODE_CACHE" ]] || NODE_CACHE="${TMPDIR:-/tmp}/node-cache"
mkdir -p "$NODE_CACHE"/{uv-cache,uv-python,venvs}
export UV_CACHE_DIR="$NODE_CACHE/uv-cache" UV_PYTHON_INSTALL_DIR="$NODE_CACHE/uv-python"
export UV_LINK_MODE=hardlink UV_PYTHON_PREFERENCE=only-managed UV_NO_PROGRESS=1
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"

CODE="$(mktemp -d "${TMPDIR:-/tmp}/official.XXXXXX")"
trap 'rm -rf "$CODE"' EXIT
git init -q "$CODE"
git -C "$CODE" fetch -q --depth=1 https://github.com/danijar/dreamerv3.git "$COMMIT"
git -C "$CODE" checkout -q --detach FETCH_HEAD
[[ "$(git -C "$CODE" rev-parse HEAD)" == "$COMMIT" ]]

VENV="$NODE_CACHE/venvs/official-dreamer-${COMMIT:0:8}-jax$JAX_VERSION"
(
  flock -x 9
  if [[ ! -f "$VENV.ok" ]]; then
    rm -rf "$VENV"
    "$UV" venv -q --python 3.11 "$VENV"
    cp "$CODE/requirements.txt" "$CODE/req.txt"
    if [[ "$JAX_VERSION" != 0.4.33 ]]; then  # newer jax needs a newer nvcc than the pin
      sed -i "s/^jax\[cuda12\]==.*/jax[cuda12]==$JAX_VERSION/; /^nvidia-cuda-nvcc/d" "$CODE/req.txt"
    fi
    "$UV" pip install -q --python "$VENV/bin/python" -r "$CODE/req.txt"
    touch "$VENV.ok"
  fi
) 9>"$VENV.lock"

# The replay buffer is not reused after a preemption: restart from scratch.
rm -rf "$OUT"
mkdir -p "$OUT" "$OUT_ROOT/done"
"$UV" pip freeze --python "$VENV/bin/python" > "$OUT/dependencies.txt"
cd "$CODE"
set -x
PYTHONUNBUFFERED=1 "$VENV/bin/python" dreamerv3/main.py \
  --configs atari100k --task "atari100k_$TASK" --seed "$SEED" \
  --logger.outputs jsonl --logdir "$OUT" "$@"
set +x
rm -rf "$OUT/ckpt" "$OUT/replay"
touch "$DONE"
echo "===== $(date -Is)  done: $CELL"
