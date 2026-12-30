# Evaluation & benchmarks

## Evaluation protocol

Evaluation is its own config group. One override selects both the eval env
stack and the protocol:

```yaml
# configs/experiment/dqn/ale.yaml
defaults:
  - override /environment: ale
  - override /evaluation: ale       # pulls in ale_eval + cadence + episode count
```

```yaml
# configs/evaluation/atari100k.yaml
defaults:
  - none                                              # the base schema
  - override /environment@eval_environment: atari100k_eval
  - _self_

every_n_steps: 10_000    # periodic eval cadence in agent steps; 0 = final only
num_episodes: 10         # episodes per periodic eval point
final_num_episodes: 100  # official Atari-100k protocol
policy: eval             # eval | explore
canonical_source: eval   # which stream feeds charts/episodic_return
```

`sync_obs_norm` (default `true`, set in `none.yaml`) copies the training env's
`VecNorm` statistics into the eval env and freezes them before every
evaluation, so a policy trained on normalised observations is measured with
the statistics it was trained on (SB3's `sync_envs_normalization`). It only
reads the training env, and it is a no-op when the eval stack has no `VecNorm`.

Shipped protocols: `none` (training stream only), `gym`, `ale`, `atari100k`,
`atari100k_native`, `dmc`. Any scalar is overridable — drop back to a single
final number with `evaluation.every_n_steps=0`.

Algorithms compared on the same benchmark select the same protocol, so their
curves are read off one axis: the three Atari-100k experiments all evaluate
every 10k steps and finish with the official 100 episodes, and the three DMC
experiments all evaluate every 10k steps on the deterministic policy.
`atari100k_native` is `atari100k` with `eval_environment` left `null` — the eval
env is a fresh instance of the experiment's own training stack. DreamerV3 uses
it because its 64x64 RGB stack cannot be served by the shared grayscale,
frame-stacked `atari100k_eval`, and does not need to be: that stack has no
episodic-life truncation and no reward clipping, so it already measures true
game scores.

Recurrent policies are safe to evaluate: the rollout advances with
`env.step_mdp`, the same transition the collector uses, so policy state carried
at the root of the tensordict (DreamerV3's RSSM) survives across steps.

The `_eval` env configs interpolate `name: ALE/${environment.task}-v5` — an
*absolute* reference, so composed under the `eval_environment` package they read
the train env's task. One `environment.task=Breakout` moves both envs.

`canonical_source` exists because the training stream is not always a true
score. On `atari100k`, `EpisodicLifeEnv` sets `terminated=True` at life loss, so
`RewardSum` resets there and a "training episode" is a life-long fragment —
those benchmarks measure from eval rollouts instead. On `ale`, torchrl's
`EndOfLifeTransform` deliberately does *not* set `done`, and `SignTransform`
sits after `RewardSum`, so training episodes already are unclipped game scores.

## Stages

`train:` and `eval:` are top-level flags:

```shell
python src/train.py experiment=dqn/gym eval=false     # skip the final evaluation
python src/eval.py  experiment=dqn/gym checkpoint.resume_from=logs/.../last.pt
```

`src/eval.py` logs to W&B like training does. By default it creates a separate
run tagged `eval`; add `logger.0.resume=must` to append the results to the
training run that produced the checkpoint (it reads the run id from the
`wandb_run.json` sidecar written next to the checkpoint).

## Benchmarking with openrlbenchmark

Runs are logged in a layout [openrlbenchmark](https://github.com/openrlbenchmark/openrlbenchmark)
can consume directly, so results can be compared against CleanRL, baselines,
Tianshou and friends without post-processing.

| W&B key | Meaning |
|---|---|
| `charts/episodic_return` / `_length` | canonical return, one row per episode (source per `canonical_source`) |
| `charts/train_episodic_return` / `_length` | always the training stream |
| `charts/eval_episodic_return` / `_length` | always eval rollouts |
| `eval/return_mean`, `_std`, `_min`, `_max`, `eval/episodes` | one row per eval point |
| `eval/final_return_mean` / `_std` | run summary: last `summary_window` canonical episodes |
| `train/*` | every algorithm-side metric: losses, exploration, schedules, update counts |
| `global_step` | **agent steps** (post frame-skip); on every row |
| `frames` | `global_step * environment.action_repeat`; on every row |

Run config carries top-level `env_id`, `exp_name` and `seed`. `env_id` omits the
`ALE/` prefix (`Pong-v5`), because openrlbenchmark's human-normalised-score
table is keyed that way and `ALE/Pong-v5` raises `KeyError`.

Three seeds, then compare:

```shell
python src/train.py -m experiment=dqn/ale trainer.seed=1,2,3

python -m openrlbenchmark.rlops --scan-history \
  --filters '?we=<entity>&wpn=torchrl-hydra-template&ceik=env_id&cen=exp_name&metric=charts/episodic_return' \
    'dqn?seed=1&seed=2&seed=3&cl=DQN (template)' \
  --env-ids Pong-v5 --output-filename compare
```

Three caveats worth knowing: openrlbenchmark skips runs that are not `finished`;
`--rliable` truncates every cell to the smallest seed count in the comparison,
so keep seed counts uniform across games; and a run that *crashed* still reports
as `finished`, because the trainer closes its logger in a `finally`. Check the
per-experiment runtimes `rlops` prints — a truncated run shows up there long
before it shows up in the curve.

`scripts/make_figures.sh` wraps this for the committed comparison groups.

### Sweeps

A **sweep** is a set of runs launched together from one definition — N jobs ×
M seeds. Each file in `scripts/sweeps/` is one sweep, read by `scripts/jobs.py`.
Jobs carry no evaluation settings: each takes the protocol committed with its
experiment.

There are two runners, that read the sweep config files:

| | |
|---|---|
| `scripts/run_sweep.sh` | Queue-balanced across GPUs. For getting runs finished. |
| `scripts/run_measured_sweep.sh` | Serial, one pinned idle GPU, thread-capped. For wall-clock, which parallelism destroys. |

`scripts/sweeps/dmc_benchmark.yaml` extends the DMC side to six more tasks
(walker-walk, walker-run, quadruped-run, finger-turn_hard, reacher-hard,
hopper-hop) for TD-MPC2, DreamerV3 and PPO under the W&B tag `dmc-v1`;
`dmc_benchmark_ddpg.yaml` runs DDPG on the same tasks plus cheetah-run on CPU.

`scripts/sweeps/benchmarks.yaml` is the committed cross-algorithm sweep — PPO,
BBF and DreamerV3 on Atari-100k Jamesbond, plus PPO, TD-MPC2 and DreamerV3 on
DMC cheetah-run — at three seeds each.

```shell
./scripts/run_sweep.sh --dry-run           # print the 18 commands
./scripts/run_sweep.sh --smoke             # tiny budgets; validates every spec
./scripts/run_sweep.sh --gpus 2,3          # the real sweep
./scripts/run_sweep.sh --only bbf,tdmpc2   # subset by job name
./scripts/run_sweep.sh --tag template-v2   # own W&B tag for this sweep
./scripts/run_sweep.sh --sweep scripts/sweeps/dreamer_optimisations_ablation.yaml
```

For a sweep whose result is a *runtime*, use the serial runner instead — it
pins one card, refuses to start if that card is busy, caps OMP/MKL threads, and
records `wall_seconds` per cell alongside the GPU and host state at that cell's
start:

```shell
GPU=2 ./scripts/run_measured_sweep.sh --sweep scripts/sweeps/dreamer_optimisations_ablation.yaml
```

Use `--tag` whenever the evaluation protocol has changed since the last sweep.
W&B tags are the only thing separating one sweep from the next — old runs keep
their tag forever and still report as `finished`, and `rlops` cannot tell two
protocols apart. A tagged sweep plus `make_figures.sh --tag <name>` compares
only what belongs together.

Workers pull from a shared queue instead of taking a fixed slice, because the
jobs differ in cost by more than an order of magnitude — a static split would
leave a GPU idle for hours. Each finished run drops a marker in
`logs/sweeps/done/`, so the sweep is interruptible and resumable. Runs are
tagged `template` for `scripts/update_algo_results.py`.

Jobs carry **no** protocol overrides. Each experiment commits its own
`evaluation` config, so every run in a comparison group is measured the same
way. Overriding cadence or episode count per job would define the protocol in
two places — and `rlops` cannot tell two protocols apart, so the figure would
silently compare unlike runs.

### Figures

`scripts/make_figures.sh` wraps openrlbenchmark's own `rlops` CLI — comparison
curves plus rliable aggregates, performance profiles and sample-efficiency
plots, with no plotting code of ours. It needs no adapters because the logging
contract above is what `rlops` expects; the first run builds an isolated
`.venv-openrlbenchmark` (openrlbenchmark's pins are kept away from the training
env).

```shell
./scripts/make_figures.sh                                    # every group, W&B tag `template`
./scripts/make_figures.sh --group atari100k                  # one comparison group
./scripts/make_figures.sh --tag template-v2 --full --publish # regenerate docs/figures/
```

`--full` matters: by default the script runs with openrlbenchmark's own
10-rep quick-test setting for rliable's Stratified Bootstrap CIs (sample
efficiency, performance profile, interval estimates), which is fine for
checking layout but too few reps to trust the interval widths. `--full`
switches to openrlbenchmark's recommended rep counts (50000 / 2000 / 2000);
use it for anything committed to `docs/figures/`. The three
`--bootstrap-reps-sample-efficiency` / `--bootstrap-reps-performance-profile`
/ `--bootstrap-reps-interval-estimates` flags override individually.

Figures are plotted on `charts/eval_episodic_return`, not the canonical
`charts/episodic_return`, so a comparison always shows the *same measurement*
for every algorithm in it. `canonical_source` is a per-experiment decision and
legitimate either way, but it means the canonical key is eval rollouts for BBF
and DreamerV3 and the training stream for `ppo/ale` — a stochastic-policy curve
next to two deterministic-protocol ones. On DMC the two keys are identical.

Read the script's header before trusting a plot. `rlops` averages the last 100
logged points of whatever metric it is given, from whatever stream produced it,
so runs recorded under different evaluation protocols are silently incomparable
— and a run whose episodes all sit at one step renders as a flat line, because
the single point is back-filled across the axis. Use `--tag` to keep one
sweep's runs together (see [Multi-GPU benchmark sweeps](#multi-gpu-benchmark-sweeps)).

## rliable benchmark figures

The multi-task results in the [README](../README.md#benchmark-results) come from a
second, separate pipeline, modelled on the paper repository's figure configs
(`raphaelschwinger/paper-template`): each figure is one config file, W&B is read
in exactly one place, and what W&B returned is committed.

```
benchmarks/<name>.yml        the W&B query (data:) and the figure (plot:)
  --scripts/benchmarks/fetch.py-->  benchmarks/data/<name>.csv, one row per run
                                    benchmarks/data/wandb.lock.yml, the run IDs behind it
  --scripts/benchmarks/plot.py-->   docs/figures/rliable/<name>.{png,md}
```

```shell
uv run scripts/benchmarks/fetch.py                  # re-read the pinned runs (needs wandb login)
uv run scripts/benchmarks/fetch.py dmc --refresh    # re-run one query; prints runs that entered/left
uv run scripts/benchmarks/plot.py                   # render from the cache; no W&B access needed
```

Both are PEP 723 scripts, so `uv run` gives them their own environment and
`rliable` never enters the training env (it needs `pandas<3`).

* **Statistics.** All of it is `rliable`: `aggregate_{median,iqm,mean,optimality_gap}`
  with `get_interval_estimates` (stratified bootstrap, 50,000 reps, 95%) and
  `create_performance_profile` (2,000 reps). Optimality gap uses γ = 1 on the
  normalised scale (DMC: score / 1000; Atari: human-normalised).
* **Score.** One number per run: its final evaluation, `eval/final_return_mean`.
  Unlike `rlops`, nothing depends on how many episodes were logged when.
* **Run selection.** A stratified bootstrap needs the same number of runs on every
  task for every arm. If one (arm, task, seed) was run more than once, the newest
  finished run counts (the Atari test sweep was launched twice for BBF and
  DreamerV3; this keeps the second launch, the same runs the paper uses). A task
  some arm lacks is an error, unless the config sets `drop_incomplete_tasks:
  true`, in which case it leaves the comparison and the script says so.
* **Reproducible.** Fixed bootstrap seed and DejaVu fonts, so re-rendering an
  unchanged cache gives a byte-identical PNG. Never hand-edit
  `benchmarks/data/` or `docs/figures/rliable/`; change the config and re-run.

To add a benchmark, write `benchmarks/<name>.yml` (copy the closest one), fetch
with `--refresh`, read the run list it prints, plot, and embed the PNG in the
README.

## Benchmark results

Three seeds per algorithm, produced by `./scripts/run_sweep.sh --gpus 2,3
--tag template-v2` and plotted with `./scripts/make_figures.sh --tag
template-v2 --full --publish`. Shaded bands are ±1 std over seeds; every
number is the mean of the last 100 logged evaluation episodes. All DreamerV3
results in this document are from the hand-written version that the TorchRL-based
one replaced on 2026-12-30.

**Read these as a template smoke test, not as a benchmark claim.** Each suite
here is a *single* task, so rliable's median / IQM / mean necessarily coincide
(visible below) and the performance profile is close to degenerate — those
panels only start carrying information across many tasks. Three seeds on one
task is also far too few to separate implementations that land close together.

### Atari-100k — Jamesbond

|              | DreamerV3      | BBF             | PPO           |
|:-------------|:---------------|:----------------|:--------------|
| Jamesbond-v5 | 385.33 ± 38.35 | 825.83 ± 309.25 | 25.67 ± 19.15 |

![Atari-100k Jamesbond return](figures/atari100k.png)

100k agent steps (400k game frames), 10-episode evaluations every 10k steps.
The ordering is the expected one — BBF, the sample-efficiency specialist,
clears DreamerV3, while PPO sits at random play (29.0 on this game) at a budget
it was never designed for. BBF's ±309 spread across three seeds is not noise in
the plot but the task: the official RR2 release reports mean ≈ 1125 over 14
seeds with min 573 and max 1490 (see
[BBF's README](../src/algorithms/bbf/README.md)), so our three seeds
(1251 / 702 / 524) sit inside that spread with the mean pulled low. The spike
near 30k is the same effect at a 10-episode measurement — which is why the
protocol also takes 100 episodes at the end.

![Atari-100k aggregate metrics](figures/atari100k_aggregate.png)
![Atari-100k performance profile](figures/atari100k_performance_profile.png)
![Atari-100k sample efficiency](figures/atari100k_sample_efficiency.png)
![Atari-100k sample and walltime efficiency](figures/atari100k_sample_walltime_efficiency.png)

Scores are human-normalised with openrlbenchmark's Atari table (Jamesbond:
random 29.0, human 302.8), so 1.0 is human level.

![Atari-100k return vs walltime](figures/atari100k-time.png)

The same curves against wall-clock: at this budget BBF costs ~108 minutes per
seed on one GPU and DreamerV3 ~95, against PPO's ~5.

### DMC Proprio — cheetah-run

|             | DreamerV3      | TD-MPC2       | PPO            |
|:------------|:---------------|:--------------|:---------------|
| cheetah-run | 775.60 ± 65.02 | 907.27 ± 9.31 | 463.07 ± 93.30 |

![DMC cheetah-run return](figures/dmc.png)

1M agent steps on state observations, 10-episode evaluations every 10k steps.
TD-MPC2 reaches ~900 within 200k steps and is the tightest across seeds
(±9.31) — above the 866.9 ± 11.1 this port measures from the *official*
`cheetah-run-1.pt` checkpoint (see
[TD-MPC2's README](../src/algorithms/tdmpc2/README.md)), which is the closest
thing here to a ground-truth reference. DreamerV3 is slower but still climbing
at 1M; PPO plateaus around 460. All three run the same `environment: dmc`
stack, so this is a like-for-like comparison.

![DMC aggregate metrics](figures/dmc_aggregate.png)
![DMC performance profile](figures/dmc_performance_profile.png)
![DMC sample efficiency](figures/dmc_sample_efficiency.png)
![DMC sample and walltime efficiency](figures/dmc_sample_walltime_efficiency.png)

Scores here are min-max normalised over the runs in the comparison (no human
baseline exists for DMC), so 1.0 is the best run in the plot, not an absolute
ceiling.

![DMC return vs walltime](figures/dmc-time.png)

Against wall-clock the ranking shifts: TD-MPC2's ~900 costs ~219 minutes per
seed (MPPI planning dominates), DreamerV3 reaches ~775 in ~124, and PPO's ~460
takes ~49.


### DMC Proprio — six more tasks (`dmc-v1`)

`scripts/sweeps/dmc_benchmark.yaml` and `dmc_benchmark_ddpg.yaml`, 3 seeds per
cell, run on 8x RTX 2080 Ti in Nov 2026. TD-MPC2 and DreamerV3 ran 500k agent
steps, PPO and DDPG 1M. Each cell is the 3-seed mean ± std of the final
10-episode evaluation; the published reference is in brackets.

| Task | TD-MPC2 (paper) | DreamerV3 (TD-MPC2 rerun) | PPO (cleanRL) | DDPG (SAC ref) |
|:-----|:----------------|:--------------------------|:--------------|:---------------|
| walker-walk | 978 ± 0 (979) | 942 ± 21 (878) | 348 ± 80 (393) | 973 ± 1 (957) |
| walker-run | 810 ± 4 (820) | 545 ± 139 (514) | 118 ± 59 (126) | 786 ± 7 (635) |
| quadruped-run | 951 ± 9 (940) | 403 ± 180 (239) | 171 ± 68 (180) | 730 ± 61 (257) |
| finger-turn_hard | 943 ± 56 (876) | 920 ± 40 (804) | 200 ± 0 (61) | 931 ± 51 (766) |
| reacher-hard | 976 ± 5 (914) | 957 ± 6 (856) | 370 ± 283 (444) | 906 ± 116 (928) |
| hopper-hop | 333 ± 28 (303) | 29 ± 48 (163) | 0 ± 0 (0.5) | 308 ± 143 (70) |
| cheetah-run | 907 ± 9 at 1M (844) | 776 ± 65 at 1M (638) | 463 ± 93 (433) | 854 ± 29 (730) |

References: TD-MPC2, DreamerV3 and SAC from the per-seed CSVs in
[nicklashansen/tdmpc2 `results/`](https://github.com/nicklashansen/tdmpc2/tree/main/results)
(at 500k agent steps for TD-MPC2/DreamerV3, 1M for SAC; their x-axis counts
agent steps with action repeat 2, like ours); PPO from
[cleanRL's dm_control table](https://docs.cleanrl.dev/rl-algorithms/ppo/)
(1M steps, training-stream return). There is no published DDPG number under
this protocol, so SAC is shown as a reference point only. The cheetah-run row
repeats the 1M results above.

TD-MPC2 matches or beats the paper on every task. DreamerV3 does on five of six;
on hopper-hop two of three seeds never leave the ground (1.4, 1.4, 83.7).
PPO lands on cleanRL's numbers, which are simply low on DMC; its
finger-turn_hard 200 is a degenerate policy scoring 1000 in the 2 of 10
episodes where the target spawns reachable. DDPG beats the SAC reference on
six of seven tasks (all but reacher-hard).

Per-seed eval curves are in [`results/dmc/`](../results/dmc/) in the TD-MPC2
repo's `step,reward,seed` format (`step` = agent steps), with
`results/dmc/summary.csv` holding every run's final score and wall time.
Measured wall time per run on one 2080 Ti: TD-MPC2 ~5.5 h (500k), DreamerV3
~10.5 h (500k, eager fp32 — max-autotune and bf16 do not work well on Turing),
PPO ~3 h (1M), DDPG ~7 h on CPU (1M).
