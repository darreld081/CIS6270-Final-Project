# Learned adaptive repair on the K562 motif benchmark

The sampler gets one repair opportunity while one or two written motif letters disagree with the supplied target and other motif positions are still masked. Decisions can occur at steps 4 through 12. Qwen sees the phase, the wrong motif positions, the number still masked, and a bin for the smallest target probability recorded when those wrong letters were written. The denoiser is frozen for all comparisons.

| Action | Effect on the current path |
| --- | --- |
| Wait | Continue the ordinary draw and keep the repair opportunity. |
| Denoiser redraw | Remask the wrong letters for one reserved denoiser call and redraw those letters. Skip the penultimate ordinary call. |
| Guided redraw | Use the same denoiser redraw with the fixed midpoint rule’s 25% chance per wrong letter of using the supplied target. Skip the penultimate ordinary call. |
| Reopen | Remask the wrong letters and let the ordinary sampler fill them during the rest of the trajectory. Use the full ordinary 16-call schedule. |

The usual Qwen sampler, the adaptive rules, and the fixed midpoint retry all have a 16-call maximum. The fixed midpoint retry uses the earlier 15-call schedule plus a correction for eligible sequences. The numerical model and Qwen receive the same state information and action choices. A simple rule that reopens the mismatches at the first eligible step tests how much the learned timing decision contributes.

## Training and selection

1. On fitting checkpoints 0 and 1, capture partial sequences and replay all four actions with shared randomness. A branch that waits keeps its repair opportunity and can repair later under the continuation policy. In the first round that policy starts guided redraws at the midpoint.
2. Use 12 paired continuations per action and 12 additional continuations for close decisions where the actions produced different hits. Train both selectors on exact-hit change minus eight times the local divergence proxy from training-chromosome patterns. Calibrate each selector using distinct replay seeds. The first-round selector with the strongest calibrated utility among those that act generates the second round of feedback paths.
3. Fit the second round on both replay collections. Compare the numerical and Qwen selectors, first-round Qwen, an agreement rule, first-eligible denoiser redraw, and first-eligible reopening. Validation uses new seeds on checkpoints 0 and 1 for the standard layout and the shorter spacer.
4. Lock the candidate with the greatest hit gain among those passing the most validation quality groups. Evaluate the lock on checkpoint 2 using 1,792 standard-layout and 1,280 shorter-spacer sequences per method with new generation seeds.

The first-round replays showed that reopening could gain many hits while shifting local sequence patterns. Before end-to-end validation, add a matched lower-coverage comparison. Each ranker can reopen one mismatch in at most three or six sequences per 256-sequence batch. At an eligible step the policy spends the remaining allowance on its highest-scoring supported states. Qwen ranks by the probability difference between reopening and waiting. The numerical ranker uses predicted hit gain with the same local quality penalty. Both use the same eligibility and allowance at each of the two coverage settings.

The quality limits relative to the original guided sampler are at most +0.025 FBD, +0.006 local motif-spanning 4-mer divergence, and a 0.003 drop in diversity. Promotion requires all validation quality groups to pass, a positive lower 95% paired hit-gain interval over Qwen on the standard holdout, quality on both holdout layouts, and no shorter-spacer hit loss greater than one percentage point. The report also compares paired hits with the previous midpoint retry and between the numerical and Qwen selectors.

## Training results

The two rounds covered 839 partial sequences and 50,496 complete replay branches. Close decisions received the second set of repeats in 213 states. The second fit used 593 training states and 144 calibration states. Each fit updated 90,112 parameters in the Qwen2.5-0.5B-Instruct adapter.

In the first fitting replays, reopening raised the conditional hit rate from about 14% for waiting to about 67% on these already-mismatched states. The same action produced the largest increase in the local divergence proxy. Both unrestricted Qwen fits chose to continue on the calibration examples. The first numerical fit exported a small set of redraw decisions and supplied the policy for the second replay round. The lower-coverage comparisons use the learned rankings with an explicit repair allowance. [First-round training](results/adaptive_repair_v1/round1/training_report.json) · [Second-round training](results/adaptive_repair_v1/round2/training_report.json)

## Adaptive repair holdout

Validation selected the three-repair Qwen ranking, with a mean hit gain of 0.63 percentage points and three of four quality groups passing. Its remaining failure was local divergence on the shorter-spacer layout. The holdout used a distinct checkpoint and 1,792 standard-layout and 1,280 shorter-spacer sequences per method. The unrestricted Qwen repair selector took the usual sampler’s actions on every holdout sequence.

| Standard layout | Exact motif hits | FBD ↓ | Local 4-mer divergence ↓ | Diversity | Quality limits |
| --- | ---: | ---: | ---: | ---: | --- |
| Original guided sampler | 53.01% | 0.4266 | 0.04616 | 0.74203 | Pass |
| Usual Qwen | 57.37% | 0.4161 | 0.05127 | 0.74078 | Pass |
| Fixed midpoint retry | 62.39% | 0.3433 | 0.05833 | 0.73907 | Fail |
| First eligible reopening | 83.82% | 0.4917 | 0.08637 | 0.73098 | Fail |
| Unrestricted numerical selector | 57.42% | 0.4158 | 0.05138 | 0.74076 | Pass |
| Qwen ranks three repairs | 58.20% | 0.4168 | 0.05215 | 0.74053 | Pass |
| Numerical ranker, three repairs | 58.09% | 0.4132 | 0.05224 | 0.74054 | Fail |
| Qwen ranks six repairs | 58.76% | 0.4140 | 0.05279 | 0.74033 | Fail |
| Numerical ranker, six repairs | 58.98% | 0.4157 | 0.05324 | 0.74027 | Fail |

| Shorter spacer | Exact motif hits | FBD ↓ | Local 4-mer divergence ↓ | Diversity | Quality limits |
| --- | ---: | ---: | ---: | ---: | --- |
| Original guided sampler | 52.34% | 0.4877 | 0.05903 | 0.74226 | Pass |
| Usual Qwen | 56.56% | 0.4851 | 0.06567 | 0.74111 | Fail |
| Fixed midpoint retry | 61.17% | 0.3501 | 0.07471 | 0.73934 | Fail |
| First eligible reopening | 82.03% | 0.3918 | 0.11211 | 0.73169 | Fail |
| Unrestricted numerical selector | 56.56% | 0.4854 | 0.06554 | 0.74111 | Fail |
| Qwen ranks three repairs | 57.34% | 0.4811 | 0.06671 | 0.74088 | Fail |
| Numerical ranker, three repairs | 57.42% | 0.4867 | 0.06659 | 0.74082 | Fail |
| Qwen ranks six repairs | 58.20% | 0.4677 | 0.06811 | 0.74061 | Fail |
| Numerical ranker, six repairs | 58.20% | 0.4875 | 0.06780 | 0.74059 | Fail |

Three Qwen-ranked repairs per batch gained 0.84 percentage points over the usual Qwen sampler on the standard holdout (paired 95% interval +0.67 to +1.00) and 0.78 points on the shorter spacer (+0.55 to +1.02). The usual Qwen sampler already exceeded the shorter-spacer local divergence limit. The three-repair rule passed all three quality limits on the standard layout. The paired differences between Qwen and the equally capped numerical ranker included zero on both layouts. [Validation summary](results/adaptive_repair_v1/validation_summary.json) · [Locked results and repair counts](results/adaptive_repair_v1/report.json)

## Lighter guidance comparison

The usual Qwen policy was already near or above the local divergence limit in some validation groups. The follow-up combines the learned repair rankings with the earlier fixed 1.15× letter guidance. The controls include fixed 1.15× guidance on its own, the usual Qwen sampler, the original guide, and the fixed midpoint retry. Compare Qwen and numerical repairs with allowances of four, eight, and twelve per 256-sequence batch on fresh validation seeds on checkpoints 0 and 1.

Use the same selection and quality limits as above. After locking one allowance, test both rankers at that allowance on the repository checkpoint, whose weights differ from checkpoints 0, 1, and 2. The fresh holdout uses eight standard-layout cohorts and six shorter-spacer cohorts. Compare paired gains against the usual Qwen sampler and against the matched 1.15× control. The latter comparison measures the effect of adding ranked repair to the lighter guidance.

| Lighter guidance with ranked repair | Mean validation hit change vs usual Qwen | Groups within quality limits |
| --- | ---: | ---: |
| Qwen ranks four | +0.34 pp | 2/4 |
| Qwen ranks eight | +1.14 pp | 2/4 |
| Qwen ranks twelve | +1.87 pp | 2/4 |
| Numerical ranker, four | +0.55 pp | 3/4 |
| Numerical ranker, eight | +1.48 pp | 2/4 |
| Numerical ranker, twelve | +2.23 pp | 1/4 |

The four-repair numerical ranker was selected for the most quality groups passed. Both four-repair rankers were locked for the fourth-checkpoint comparison. [Lighter-guidance validation](results/mild_repair_v1/validation_summary.json) · [Fourth-checkpoint lock](results/mild_repair_v1/lock.json)

## Lighter guidance holdout

The fourth checkpoint generated 2,048 standard-layout and 1,536 shorter-spacer sequences per method. Both learned rankers used four repairs per batch, with 16 denoiser calls per sequence.

| Standard layout | Exact motif hits | FBD ↓ | Local 4-mer divergence ↓ | Diversity | Quality limits |
| --- | ---: | ---: | ---: | ---: | --- |
| Original guided sampler | 51.66% | 0.3468 | 0.04405 | 0.74242 | Pass |
| Usual Qwen | 56.40% | 0.3572 | 0.04882 | 0.74113 | Pass |
| Fixed 1.15× guidance | 55.37% | 0.3633 | 0.04781 | 0.74140 | Pass |
| Fixed midpoint retry | 60.79% | 0.3501 | 0.05445 | 0.73948 | Fail |
| Fixed 1.15× with four Qwen-ranked repairs | 56.49% | 0.3845 | 0.04923 | 0.74106 | Fail |
| Fixed 1.15× with four numerical-ranked repairs | 56.69% | 0.3683 | 0.04923 | 0.74104 | Pass |

| Shorter spacer | Exact motif hits | FBD ↓ | Local 4-mer divergence ↓ | Diversity | Quality limits |
| --- | ---: | ---: | ---: | ---: | --- |
| Original guided sampler | 49.02% | 0.4378 | 0.05320 | 0.74369 | Pass |
| Usual Qwen | 52.99% | 0.3963 | 0.05878 | 0.74260 | Pass |
| Fixed 1.15× guidance | 53.78% | 0.4038 | 0.06003 | 0.74240 | Fail |
| Fixed midpoint retry | 57.81% | 0.4065 | 0.06691 | 0.74093 | Fail |
| Fixed 1.15× with four Qwen-ranked repairs | 54.75% | 0.3980 | 0.06121 | 0.74212 | Fail |
| Fixed 1.15× with four numerical-ranked repairs | 54.82% | 0.4004 | 0.06153 | 0.74209 | Fail |

The four-repair numerical ranker improved over the matched 1.15× sampler by 1.32 percentage points on the standard layout (paired 95% interval +1.12 to +1.51) and 1.04 points on the shorter spacer (+0.78 to +1.17). It passed all three quality checks on the standard layout. Its standard-layout gain over the usual Qwen sampler was 0.29 points with an interval of −0.59 to +1.22. The Qwen-ranked version gained 1.12 points over 1.15× alone on the standard layout and exceeded the FBD allowance.

Both learned rankings raised exact hits with small repair allowances. The standard layout supported a Qwen-ranked improvement over the usual Qwen sampler and a numerical-ranked improvement over the matched 1.15× sampler. The shorter spacer exceeded the local divergence limit in both experiments. Neither locked candidate met every promotion criterion, and the matched ranker comparisons gave no clear hit-rate advantage to Qwen. [Fourth-checkpoint results](results/mild_repair_v1/report.json)

Recheck the locked reports from this folder in the project Python environment.

```bash
export PYTHONDONTWRITEBYTECODE=1
python adaptive_repair_study.py report
python mild_repair_study.py report
```

The sampler checks verified control parity, repair eligibility, and the denoiser-call budget. The 62 project tests passed. The result files retain all validation and holdout cohorts and the frozen inputs.
