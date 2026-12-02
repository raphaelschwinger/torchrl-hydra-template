# AR-002 James Bond parity protocol

Run BBF and DreamerV3 for 100,000 agent steps on James Bond with the published
baseline, Combined (fp32), and Combined + bf16. Use seeds 1–15 for every
condition and run all six rows on the same code revision and GPU model. The
trainer seeds the training environment from the run seed, and each variant
uses its baseline's evaluation protocol and evaluation seed schedule.
Collect fresh baselines alongside the variants. The five-seed draft results
motivated this test and are excluded from the analysis.

The endpoint is each completed run's W&B `eval/final_return_mean`. Archive
the 90 run IDs, per-seed scores, and configurations. Retry infrastructure
failures with the original seed and configuration. An incomplete pair leaves
that comparison unresolved until the pair has completed.

## Decision rule

For each algorithm, index the 15 paired scores by seed. Let B be the baseline
score and F the fast-setting score. The margin is 10% of the paired baseline
mean return. Test non-inferiority with a one-sided paired t-test at zero on
the seedwise contrasts F − 0.90 B. This accounts for the estimated baseline
mean in the margin. Apply Holm correction at familywise alpha 0.05 across
both fast settings for both algorithms.

Report the estimate and 95% two-sided paired t interval for F − B in raw
return units alongside the observed negative margin. Also report the
one-sided 95% lower bound for F − 0.90 B and the four Holm-adjusted p-values.
Claim parity for an algorithm and configuration on James Bond only when its
Holm-adjusted p-value is below 0.05. Treat unresolved comparisons accordingly
when scoping the Atari recommendation in the paper.

## Launch and analysis

Use `scripts/run_measured_sweep.sh --sweep scripts/sweeps/atari_ar002_parity.yaml`
with `--seeds` to shard the runs. Give each shard its own output directory.
Use the W&B tag `ar002-atari-parity` to collect the six rows. Export completed
runs to a CSV with columns `condition,seed,score`, where `condition` is the
sweep row name and `score` is the endpoint above. Run
`uv run --no-project --with scipy python scripts/analyze_atari_ar002.py scores.csv`.
