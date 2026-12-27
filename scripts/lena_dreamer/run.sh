#!/usr/bin/env bash
# Run a single Lena preflight with persistent outputs under INSJOB_OUT.
set -euo pipefail

arm=$1
game=$2
seed=$3
steps=$4
episodes=${5:-2}
fastrl_amp=${6:-off}
root=$(git rev-parse --show-toplevel)
out="${INSJOB_OUT:?}/$arm-$game-seed$seed"
mkdir -p "$out"
export PYTHONUNBUFFERED=1

checkout() {
    local url=$1 revision=$2 destination=$3
    git init -q "$destination"
    git -C "$destination" fetch -q --depth=1 "$url" "$revision"
    git -C "$destination" checkout -q --detach FETCH_HEAD
    test "$(git -C "$destination" rev-parse HEAD)" = "$revision"
}

case "$arm" in
    fastrl)
        source "$UV_PROJECT_ENVIRONMENT/bin/activate"
        cd "$root"
        python src/train.py experiment=dreamer/atari100k "environment.task=$game" \
            "trainer.total_frames=$steps" "trainer.seed=$seed" \
            algorithm.train_ratio=128 \
            algorithm.dreamer_config.compile=false \
            "algorithm.dreamer_config.perf.amp=$fastrl_amp" \
            algorithm.dreamer_config.perf.tf32=false \
            algorithm.dreamer_config.perf.cudnn_benchmark=false \
            algorithm.dreamer_config.perf.channels_last=false \
            algorithm.buffer_config.pin_memory=false \
            algorithm.world_model_video_log_every=0 algorithm.agent_video_log_every=0 \
            evaluation.every_n_steps=100000 "evaluation.num_episodes=$episodes" \
            "evaluation.final_num_episodes=$episodes" checkpoint.enabled=false \
            logger.0.mode=offline "logger.0.save_dir=$out" \
            "hydra.run.dir=$out" "paths.output_dir=$out"
        ;;
    torchrl)
        upstream=/tmp/lena-torchrl
        checkout https://github.com/pytorch/rl.git \
            73ff8e79e4a459204784d22648e52b2d90d14988 "$upstream"
        uv venv --python 3.11 /tmp/lena-torchrl-venv
        python=/tmp/lena-torchrl-venv/bin/python
        uv pip install --python "$python" 'torchrl==0.15.*' hydra-core \
            'ale-py==0.11.2' 'gymnasium==1.2.3' opencv-python-headless matplotlib
        export PYTHONPATH="$upstream:$root:$root/scripts/lena_dreamer"
        uv pip freeze --python "$python" > "$out/dependencies.txt"
        "$python" "$upstream/sota-implementations/dreamer_v3/train.py" \
            env.backend=custom env.factory=torchrl_atari_env:make_atari \
            "+env.factory_kwargs.game=$game" "env.seed=$seed" \
            env.vector_key=null env.pixels_key=image env.max_episode_steps=27000 \
            collector.backend=sync collector.num_envs=1 collector.frames_per_batch=8 \
            "collector.total_frames=$steps" collector.count_reset_records=false \
            replay_buffer.seq_len=64 replay_buffer.batch_size=16 \
            "replay_buffer.buffer_size=$steps" replay_buffer.warmup_factor=0 \
            networks.rnn_hidden_dim=8192 networks.hidden_dim=1024 \
            networks.num_categoricals=32 networks.num_classes=64 \
            optimization.train_ratio=128 optimization.compile=off \
            optimization.mixed_precision=false collector.exploration=random \
            logger.eval_every=100000 "logger.eval_episodes=$episodes" \
            "logger.metrics_jsonl=$out/metrics.jsonl" \
            logger.output_plot=null "hydra.run.dir=$out"
        ;;
    jax)
        upstream=/tmp/lena-jax-dreamer
        checkout https://github.com/danijar/dreamerv3.git \
            e01491fad6434b2245a3b8ca201dd7faedcc458c "$upstream"
        uv venv --python 3.11 /tmp/lena-dreamer-venv
        python=/tmp/lena-dreamer-venv/bin/python
        uv pip install --python "$python" -r "$upstream/requirements.txt"
        uv pip freeze --python "$python" > "$out/dependencies.txt"
        case "$game" in
            BankHeist) task=bank_heist ;;
            UpNDown) task=up_n_down ;;
            Pong) task=pong ;;
            *) echo "Unsupported game: $game" >&2; exit 2 ;;
        esac
        cd "$upstream"
        XLA_PYTHON_CLIENT_PREALLOCATE=false "$python" dreamerv3/main.py \
            --configs atari100k --task "atari100k_$task" --seed "$seed" \
            --run.steps "$steps" --run.train_ratio 128 \
            --jax.compute_dtype float32 --logger.outputs jsonl --logdir "$out"
        ;;
    *) echo "Unknown arm: $arm" >&2; exit 2 ;;
esac
