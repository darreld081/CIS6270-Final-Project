# Advanced timing and value study

## Questions and controls

1. Can a learned policy choose reveal timing more effectively when it can use independent, shared, or stratified reveals? The stratified draw preserves the expected reveal probability at each masked position and reduces the variance of the number revealed in a step.
2. Can a learned policy improve joint letter choice by changing how the letters are coupled? The common-uniform coupling uses the same per-position target probability as the original joint mixture. A separate set of controls increases the target-choice weight so any gain from stronger guidance can be distinguished from a gain from the coupling.
3. Do gains survive when the independently learned decisions are used together? The baseline uses the original joint mixture and independent timing. The previous Qwen policy remains a comparison.

All arms use the same frozen 200-base K562 denoiser, fixed benchmark motif, and 16-step budget. Paired replays branch from identical states, share compatible random draws, change one decision, and continue with the control policy. Training and replay validation use distinct seed groups. Direct sequence evaluation scores seed groups separately from those used for fitting.

The expanded study added two refinements. A second timing head replayed states from the common-uniform value sampler and chose among the original timing modes and a modest earlier or later reveal schedule. The latter two choices deliberately change the motif reveal marginal while preserving the rest of the sequence's schedule. A warm-started Qwen adapter separately learned multi-action timing and value choices from the original paired replay set. Its targets were smoothed empirical rollout scores for each action, and the exported policy makes one table lookup per decision.

The main screening criterion is exact motif hit rate. For a quality-matched selection, allow at most a 0.025 increase in FBD, a 0.006 increase in motif-spanning 4-mer divergence, a 0.0003 increase outside the motif, and a 0.003 drop in diversity, relative to the control on the same samples and reference split. The allowances are study choices to keep modest quality differences separate from large trade-offs. Report the metric values alongside the hit rate, including candidates that exceed these allowances. Evaluate selected candidates with fresh seeds after screening.

## Verification completed before the screen

- Identical seeded control samples from the original and advanced implementations.
- Stratified draws preserve the per-position reveal probability and draw only one of the two integers around the expected number of reveals.
- The common-uniform draw preserves target marginals and realizes the expected joint target rate in a two-position numerical check.
- Reported paired differences match the difference between the recorded branch hit counts.
- Mixed per-sequence schedules agree with separate fixed schedules on the corresponding rows under identical random draws.

## Fitting and selection record

The two replay suites contain 1,425 captured states and 74,000 branch rollouts, including each control branch. The original-value suite supplied 5,680 fitted and 2,820 validation replay replicates per intervention arm. The coupled-value suite supplied 3,072 fitted and 1,528 validation replicates per arm. [Original-value training replays](results/advanced/paired_train.json) · [Coupled-value training replays](results/advanced/conditional_train.json)

- The numerical timing head estimated a +0.21 percentage-point gain on its replay validation set, where it switched on 3.55% of recorded states. The separate timing head fitted after switching the letter coupling selected no timing interventions. [Numerical policy](results/advanced/numeric_policy.json) · [Conditional timing policy](results/advanced/conditional_policy.json)
- The expanded Qwen adapter trained 90,112 parameters from the original timing adapter. It reduced validation soft-action loss from 1.831 to 1.242. Its timing head selected four state groups for intervention and its value head selected 79 groups. [Qwen training report](results/advanced/qwen/training_report.json)
- The validation screen compared 29 configurations. The capped numerical value head reached 61.28% hits versus 56.25% for the control and passed the quality limits. The corresponding head with learned timing had the same hit rate and higher FBD. Increasing the guidance twofold gave 71.70% with common-uniform coupling and exceeded the allowed increase in motif-spanning divergence. [Validation screen](results/advanced/validation_summary.json)

The eight finalists and policy digests were recorded before evaluating fresh generation seeds on the three denoisers. [Locked finalists](results/advanced/locked_finalists.json)

## Locked end-to-end comparison

Each policy generated 2,304 sequences across the three denoisers. The table shows means across checkpoint and generation-seed groups. The quality column uses the validation allowances above. Confidence intervals resample paired hit differences within those groups and describe variability on these checkpoints.

| Policy | Hit rate | Change (percentage points) | Paired 95% interval | FBD ↓ | Spanning 4-mer divergence ↓ | Passes quality limits |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Original joint mixture and independent timing | 55.03% | 0.00 | — | 0.3751 | 0.04560 | Yes |
| Fixed common-uniform coupling | 56.34% | +1.30 | −0.35 to +2.95 | 0.3889 | 0.04576 | Yes |
| Fixed 1.15× guidance | 58.16% | +3.13 | +2.43 to +3.86 | 0.3845 | 0.04934 | Yes |
| Capped numerical value head | 60.29% | +5.25 | +4.08 to +6.47 | 0.3879 | 0.05184 | No |
| Capped numerical value head with learned timing | 59.94% | +4.90 | +3.52 to +6.34 | 0.3989 | 0.05146 | Yes |
| Expanded Qwen timing only | 54.60% | −0.43 | −0.83 to −0.04 | 0.3712 | 0.04528 | Yes |
| Expanded Qwen value only | 59.24% | +4.21 | +3.39 to +5.08 | 0.3825 | 0.05013 | Yes |
| Expanded Qwen value and timing | 58.85% | +3.82 | +2.95 to +4.69 | 0.3764 | 0.04968 | Yes |

The capped numerical joint policy has the highest hit rate among the qualifying finalists. Qwen value-only has a larger quality margin and improves hits on every denoiser. Adding timing reduced the measured hit rate for both learner families at the same value settings. For Qwen, adding timing also reduced FBD and spanning divergence slightly. The pure common-uniform coupling changes joint letter choices while preserving each position's probability and its interval includes zero. [Held-out metric summary](results/advanced/heldout_summary.json)

## Reveal-count-matched follow-up

The first timing comparisons provided little evidence that grouping proposals or shifting the full motif schedule improved exact hits. A separate follow-up holds the original independent timing draw's reveal count fixed at every step and considers revealing the more confident positions earlier. This changes which masked positions get revealed, while the independent draw still determines how many are revealed.

The follow-up preserves the frozen capped numerical value policy in both replay branches and their continuations. New training and replay-validation seed groups fit a small timing head that chooses independent, moderately ranked, or strongly ranked reveals. Fresh end-to-end validation compares both fixed ranked controls and the fitted policy with the same capped value policy and independent timing. A finalist qualifies for further testing if it improves on the matched value-only baseline while passing the original quality allowances against the control. The earlier held-out set is not used to fit or choose the new timing policy.

The fitted policy used 513 captured states and 12,312 branch rollouts across training and validation. On fresh end-to-end validation it added one hit in 768 sequences and decreased FBD by 0.043 relative to the matched value-only policy. The strong fixed ranking tied on hits and decreased FBD by 0.083. Both passed the quality limits and were locked for the additional holdout as a learned candidate and its fixed comparator. [Matched validation results](results/advanced/priority_validation_matched.json) · [Follow-up finalists](results/advanced/priority_finalists.json)

## Ranked timing on a fresh holdout

The follow-up generated 2,304 sequences per condition across all three denoisers. This fresh seed group has a different baseline hit rate from the first experiment, so the table compares methods within this batch.

| Policy | Hit rate | FBD ↓ | Spanning 4-mer divergence ↓ | Passes quality limits |
| --- | ---: | ---: | ---: | --- |
| Original joint mixture and independent timing | 49.74% | 0.3131 | 0.03964 | Yes |
| Capped numerical value head and independent timing | 54.08% | 0.2965 | 0.04439 | Yes |
| Expanded Qwen value only | 54.69% | 0.2957 | 0.04512 | Yes |
| Capped value head with strong fixed ranking | 55.47% | 0.2961 | 0.04753 | No |
| Capped value head with learned ranking | 54.99% | 0.2887 | 0.04660 | No |

Against the matched capped value head, strong fixed ranking added 1.39 percentage points (paired 95% interval −0.26 to +2.95). Learned ranking added 0.91 points (−0.26 to +2.08) and lowered average FBD by 0.0078. Both ranked variants exceeded the spanning-divergence allowance. The learned Qwen value-only policy passed the quality limits in both locked comparisons and improved hits by 4.21 and 4.95 percentage points, respectively. It is the recommended setting under the study's quality limits. [Ranked holdout and matched comparisons](results/advanced/priority_heldout_summary.json)

## Reproduce the final comparison

Run from this folder with the project Python environment. Set `DENOISER_DIR` to the directory containing the three downloaded checkpoint folders. On Apple Silicon use `--device mps`; the same script can run on `--device cpu`. The recorded runs used Metal. The intermediate JSON files retain each replay and evaluation configuration.

```bash
export PYTHONDONTWRITEBYTECODE=1
python verify_advanced.py "$DENOISER_DIR/base_seed0/best.ckpt"
for i in 0 1 2; do
  python advanced_study.py evaluate --checkpoint "$DENOISER_DIR/base_seed$i/best.ckpt" \
    --device mps --reference test --samples 384 --seeds 1401 1402 \
    --policy results/advanced/numeric_policy.json --qwen results/advanced/qwen/policy.json \
    --methods control coupled slight learned_value_mild learned_both_mild qwen_timing qwen_value qwen_both \
    --out "results/advanced/heldout_seed${i}.json"
done
python advanced_report.py --runs results/advanced/heldout_seed{0,1,2}.json \
  --out results/advanced/heldout_summary.json

for i in 0 1 2; do
  python advanced_study.py evaluate --checkpoint "$DENOISER_DIR/base_seed$i/best.ckpt" \
    --device mps --reference test --samples 384 --seeds 1601 1602 \
    --policy results/advanced/numeric_policy.json --qwen results/advanced/qwen/policy.json \
    --priority results/advanced/priority_policy.json \
    --methods control learned_value_mild qwen_value priority_strong priority_learned \
    --out "results/advanced/priority_heldout_seed${i}.json"
done
python advanced_report.py --runs results/advanced/priority_heldout_seed{0,1,2}.json \
  --paired-anchor learned_value_mild --out results/advanced/priority_heldout_summary.json
```

## Correction and quality-aware study

This follow-up compares two changes on the same fixed K562 target and the shorter-spacer benchmark. It uses exact motif hit rate as the success metric and three separate quality metrics. FBD measures distance in learned sequence features. Spanning 4-mer divergence measures short-pattern differences around the motif. Mean pairwise Hamming distance measures diversity among generated sequences.

| Experiment | Change | Matched controls |
| --- | --- | --- |
| One correction pass | Reserve one of 16 denoiser calls to revisit one mismatching position in a completed draft. Compare a denoiser-only draw with two bounded target bonuses. | The same 15-call draft and the full 16-call Qwen sampler |
| Quality-aware steering | Fit a two-phase policy from full paired replay branches. Score each action using exact hits and its estimated effect on spanning 4-mer divergence. | The same policy fitted on exact hits alone and the frozen Qwen value-only sampler |

The correction pass samples a letter from the late denoiser context. It attempts at most one position in a failed draft. The two extra variants raise the chance of a target draw by mixing in a 0.15 or 0.30 probability of taking the supplied motif letter. The other draws use the denoiser. Every correction variant uses at most 16 calls per sequence.

The quality fit combines paired hit change with a local approximation to spanning 4-mer divergence. The approximation uses training chromosomes and distributions from the Qwen replay branches. Both training checkpoints must support an action after a one-standard-error penalty. Candidate quality weights are 4, 12, and 24, with the zero-weight policy as the matched hit-only fit. The final evaluation calculates actual divergence, FBD, and diversity.

Both candidate families are selected on fresh validation seeds on fitting checkpoints 0 and 1. Pick the highest validation hit rate among candidates that pass quality limits on both checkpoints. If none qualify, carry the highest-hit candidate forward as exploratory. When the quality fit produces a policy identical to the hit-only fit, count it as the control and select a distinct policy if available. Lock the selected variants before evaluating checkpoint 2 on fresh seeds in the canonical and shorter-spacer settings, using the established `chr1` reference. The quality limits relative to the original sampler are +0.025 FBD, +0.006 spanning 4-mer divergence, and at most a 0.003 decrease in diversity. Promotion also requires a positive lower 95% paired hit-gain interval on the canonical setup against Qwen, and a hit-rate loss of at most one percentage point against Qwen on the shorter spacer.

### Midpoint check for the correction pass

Only two of the first 332 failed validation drafts contained exactly one mismatch, so a one-letter retry at the end has little room to recover exact hits. A separate comparison gives a single correction call at the midpoint to states with one or two already-written mismatches. The sampler finishes with the frozen Qwen rule. The midpoint check compares a denoiser-only correction and a 0.25 target bonus. Both use the same 15 forward steps plus at most one correction call. It has separate validation seeds and the same quality and selection rules. The midpoint and original study locks are both written before any final generation on checkpoint 2.

### Validation and locked choices

The fit used 12,000 rollout branches from 300 partially masked states. The hit-only fit and the weight-4 quality fit kept the Qwen rule throughout. The weight-12 and weight-24 fits both used the original guidance in the two eligible early phases and Qwen later. Validation selected the weight-12 fit. It passed all three quality limits on both fitting checkpoints and averaged 52.02% exact hits, against 56.51% for the hit-only fit. [Fit record](results/repair_quality_v1/fitted_policies.json)

The late correction with a 0.15 target bonus added one hit over the 15-call draft in 1,536 validation samples. The denoiser-only midpoint retry added 2.21 and 2.47 percentage points over Qwen on checkpoints 0 and 1, respectively, and passed the quality limits on checkpoint 0. No correction variant passed the quality limits on both validation checkpoints. The late 0.15 and midpoint 0.25 variants continued to the holdout as exploratory comparisons. [Late correction and quality-fit validation](results/repair_quality_v1/validation_summary.json) · [Midpoint validation](results/repair_quality_v1/mid_validation_summary.json)

### Correction and quality holdout results

The locked comparison uses frozen denoiser checkpoint 2, which was reserved from fitting this study. Each method generated 1,536 sequences for the standard layout and 1,024 for the shorter spacer. Each generation seed contributed 256 sequences. The reported metrics are means across generation seeds. Hit-rate intervals use a paired bootstrap of those seeds. The hit-only fit generated the same samples as Qwen with independent reveal timing.

| Standard layout | Exact motif hits | FBD ↓ | Spanning 4-mer divergence ↓ | Diversity | Quality limits |
| --- | ---: | ---: | ---: | ---: | --- |
| Original guided sampler | 55.08% | 0.3764 | 0.04744 | 0.74169 | Pass |
| Qwen letter choice | 59.18% | 0.4033 | 0.05206 | 0.74043 | Fail |
| Qwen 15-call draft | 59.11% | 0.3661 | 0.05174 | 0.74041 | Pass |
| Late correction | 59.18% | 0.3761 | 0.05203 | 0.73959 | Pass |
| Midpoint correction | 63.41% | 0.3606 | 0.05720 | 0.73888 | Fail |
| Quality-aware steering | 55.53% | 0.3762 | 0.04800 | 0.74159 | Pass |

| Shorter spacer | Exact motif hits | FBD ↓ | Spanning 4-mer divergence ↓ | Diversity | Quality limits |
| --- | ---: | ---: | ---: | ---: | --- |
| Original guided sampler | 53.12% | 0.3373 | 0.05905 | 0.74223 | Pass |
| Qwen letter choice | 57.91% | 0.3050 | 0.06697 | 0.74084 | Fail |
| Qwen 15-call draft | 57.81% | 0.3303 | 0.06781 | 0.74078 | Fail |
| Late correction | 57.91% | 0.3336 | 0.06894 | 0.73985 | Fail |
| Midpoint correction | 62.40% | 0.3103 | 0.07438 | 0.73911 | Fail |
| Quality-aware steering | 53.52% | 0.3362 | 0.05938 | 0.74214 | Pass |

Across both layouts, only four of 1,060 failed drafts had exactly one wrong motif letter. Late correction recovered two exact hits over the matched draft and tied full Qwen on each layout. On the standard layout it lowered FBD by 0.0272 versus full Qwen. The matched 15-call draft's FBD was 0.0100 lower than the late correction's.

Midpoint correction gained 4.23 percentage points over full Qwen on the standard layout (paired 95% interval +3.26 to +5.21) and 4.49 points on the shorter spacer (+3.32 to +5.27). It exceeded the allowed increase in local 4-mer divergence on both layouts and the allowed diversity decrease on the shorter spacer.

Quality-aware steering met all three quality limits on both layouts. It lowered spanning divergence relative to Qwen by 0.00406 and 0.00759 on the standard and shorter-spacer layouts, respectively. It lost 3.65 and 4.39 percentage points in exact hits. None of the new variants passed the full promotion criteria. [Locked late correction and quality-aware results](results/repair_quality_v1/report.json) · [Locked midpoint results](results/repair_quality_v1/mid_report.json)

To recheck the summaries against their locked inputs, run these commands from this folder in the project Python environment.

```bash
export PYTHONDONTWRITEBYTECODE=1
python repair_quality_study.py report
python midpoint_repair_study.py report
```
