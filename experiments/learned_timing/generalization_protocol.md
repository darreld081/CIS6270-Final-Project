# Prospective generalization check

Earlier experiments showed a consistent hit-rate gain for Qwen value-only over the original sampler. Its gain over fixed 1.15× guidance was smaller, and the existing `chr1` reference and all three checkpoint results have been inspected. The next comparison holds checkpoint 2 out of the new policy fit and uses fresh generation seeds. The biological reference remains the established K562 benchmark.

## Candidate and controls

Fit one three-phase value policy using paired replay cohorts from checkpoints 0 and 1. At each phase it may keep the original value policy, use 1.35× guidance, change the letter coupling, or combine the two. It selects an action only when the mean paired gain minus one standard error is positive on both fitting checkpoints. The standard error uses cohort means, with an entire generation seed kept together. All policies use independent reveal timing. An even/odd split of entire replay cohorts provides a diagnostic without changing the model design.

Replays measure selected even-numbered steps. The policy uses a single decision throughout each fitted phase, including the adjacent steps in that phase. End-to-end screening measures that extrapolation on complete trajectories.

The comparison includes the original sampler, fixed 1.15× guidance, a fixed early 1.35× schedule, the frozen Qwen value policy, and the regularized candidate. Checkpoints 0 and 1 have a separate end-to-end screen using `chr2`. The candidate, controls and analysis are locked before that screen and the final evaluation. Checkpoint 2 is evaluated once on the canonical setup, a shifted placement of the same motif, and a shorter spacer. Evaluation seeds are unique across checkpoint and context groups.

## Qualification

For promotion, require the lower limit of the canonical 95% paired generation-seed interval to exceed zero against both Qwen and fixed 1.15×. Require quality limits to pass in all contexts and no more than a one-percentage-point observed hit-rate loss against Qwen in either transfer context. The quality limits relative to the original sampler are FBD increase at most 0.025, spanning 4-mer divergence increase at most 0.006, outside divergence increase at most 0.0003, and diversity drop at most 0.003. Report all metrics, including the fixed early control, regardless of qualification. The study uses one locked evaluation and does not feed the holdout outcomes back to fitting.

## Locked candidate

Both of the first two phases use the 1.35× guidance action with the common-uniform letter coupling. The last phase uses the original joint value mixture. The fitted action is available when at least two target positions are masked and an exact match remains feasible. [Fitted policy and cohort diagnostic](results/generalization_v1/policy.json) · [Prospective lock](results/generalization_v1/lock.json)

## Validation screen

The fit used 684 captured states and 21,888 paired-replay branches, including the control branches. The end-to-end screen used three fresh generation seeds per fitting checkpoint. The fitted policy was already locked during screening.

| Denoiser | Qwen value hit rate | Three-phase hit rate | Paired difference | Quality limits |
| --- | ---: | ---: | ---: | --- |
| Checkpoint 0 | 59.24% | 61.98% | +2.73 pp | Pass |
| Checkpoint 1 | 56.12% | 59.24% | +3.13 pp | Spanning divergence exceeds the limit |

The screen uses a small number of independent seed blocks. Its paired 95% intervals span zero on both checkpoints. [Grouped screen report](results/generalization_v1/screen_report.json)

## Locked holdout results

Checkpoint 2 was excluded from the new fit. Five policies each generated 5,120 sequences across 20 fresh seeds. The same seeds paired the five methods within a context. The intervals resample complete seed blocks.

| Context | Fixed 1.15× hit rate | Qwen value hit rate | Three-phase hit rate | Gap vs. Qwen (95% interval) | Three-phase spanning divergence increase vs. control |
| --- | ---: | ---: | ---: | ---: | ---: |
| Canonical | 55.57% | 56.93% | 61.18% | +4.25 pp (+2.98 to +5.52) | +0.01103 |
| Shifted | 58.79% | 58.79% | 61.33% | +2.54 pp (+0.98 to +4.23) | +0.00740 |
| Shorter spacer | 55.79% | 56.90% | 60.48% | +3.58 pp (+2.08 to +5.53) | +0.01212 |

The three-phase policy cleared the canonical hit-rate criteria against both anchors and improved observed hits in the two transfer contexts. It exceeded the +0.006 spanning-divergence allowance in every context, so it did not qualify for promotion. Its FBD, outside divergence, and diversity passed in all three. Qwen value passed on the canonical and shifted contexts and exceeded the spanning limit for the shorter spacer. Fixed 1.15× was the only tested guided policy that passed in all three contexts. [Complete grouped report](results/generalization_v1/report.json)

## Resume and verify

Run from this folder with the repository's Python environment. Set `DENOISER_DIR` to the directory containing `base_seed0/best.ckpt`, `base_seed1/best.ckpt`, and `base_seed2/best.ckpt`. The locked evaluation skips completed sampling seeds and checks the hashes before resuming. Use `--device mps` for the recorded Apple Silicon run.

```bash
export PYTHONDONTWRITEBYTECODE=1
for slot in 0 1; do
  python regularized_study.py screen --checkpoint "$DENOISER_DIR/base_seed${slot}/best.ckpt" \
    --slot "$slot" --device mps
done
python regularized_study.py holdout --checkpoint "$DENOISER_DIR/base_seed2/best.ckpt" \
  --slot 2 --device mps
python generalization_report.py --lock results/generalization_v1/lock.json \
  --runs results/generalization_v1/screen_seed{0,1}.json results/generalization_v1/holdout_seed2.json \
  --out results/generalization_v1/report.json
```
