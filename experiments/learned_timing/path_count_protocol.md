# Learned reveal counts across the sampling path

The midpoint retry used one of the 16 denoiser calls to revisit previously written letters. This study changes how many still-masked motif letters are written at each step. At each of the first 15 steps the count policy can use the original independent draw, wait, or choose a group of one, two, or three positions. It receives the step, the numbers of masks in the two motif halves, and a binned denoiser confidence. The last step fills all remaining positions. A sequence still uses 16 denoiser calls.

When the policy chooses a count, it picks a uniformly random subset conditional on the original reveal draw. If the two counts agree, the step writes exactly the same positions and letters as the original draw. Larger groups retain the original positions and add uniformly sampled masked positions. Smaller groups keep a uniformly sampled subset of the original. All positions in the chosen group use the existing Qwen-guided joint letter proposal from the current denoiser state. The count change leaves the other positions and already written letters untouched at that step. Later denoiser predictions can respond to the changed context.

## Rollouts and training

- The first replay round collects partially masked states at all 15 decision steps on checkpoints 0 and 1. At each captured state, parallel branches try each available count action with paired draws. All branches finish under the original Qwen value-only policy.
- The second replay round uses fresh seeds. The first trained count policy generates the prefixes and finishes the branches after the paired intervention. The second fit combines new and original fitting replays.
- Both rounds score actions on final exact motif hits, with a fixed penalty of four times the estimated change in local 4-mer divergence. The local approximation uses training-chromosome patterns and earlier training-only Qwen rollouts. Final evaluation measures actual divergence.
- A Qwen2.5-0.5B-Instruct adapter learns five action scores from these replay outcomes. The first fit starts from the existing timing and value adapter. The second starts from the first count adapter. Epoch and action-margin calibration use separate replay seeds. The exported decisions cover the supported steps and remaining counts. Inference uses a lookup so the denoiser budget stays comparable.
- The pooled comparison uses replay outcomes grouped by step and total remaining count. It uses the same joint letter policy and reward as the Qwen count variants.

## Prospective evaluation

Compare the original guided sampler, fixed 1.15× guidance, the existing Qwen value-only policy, both Qwen count rounds, and the pooled count policy. Validation uses separate generation seeds on checkpoints 0 and 1. The primary challenger is the highest-hit count variant that meets all three quality limits on both validation checkpoints. If none pass, the highest-hit variant continues as exploratory. The comparison set and that choice are locked before checkpoint 2 is tested on fresh standard and shorter-spacer generation seeds.

The previously locked midpoint retry is a fixed comparison on those same holdout seeds. Its configuration comes from the earlier study's lock.

The quality limits against the original guided sampler are an increase of at most 0.025 FBD, an increase of at most 0.006 in motif-spanning 4-mer Jensen–Shannon divergence, and a diversity decrease of at most 0.003. Promotion requires quality in both layouts, a positive lower 95% paired hit-gain interval against Qwen on the standard layout, and a shorter-spacer hit-rate loss of at most one percentage point. The report records how often the policy changed the actual reveal count at each step, including the average number left for the final step.

The sampler checks compare the independent-count path with the original seeded sampler, preserve the original random streams, and verify that exact-count actions write the requested number of masks. They also verify that the final step fills every remaining mask.

## Validation results

The replay collection covered all 15 decision steps on both fitting checkpoints. It recorded 798 states in the first round and 684 in the second, with six repetitions of each candidate at every state. Each fit updated 90,112 Qwen adapter parameters. The first calibration selected the original draw in every state. As a result the second round added fresh rollouts from the original path. The second Qwen fit did select explicit counts and most of its decisions chose one position.

| Method | Exact hits on fresh validation seeds | Meets quality limits on both checkpoints |
| --- | ---: | --- |
| Original guided sampler | 51.82% | Yes |
| Fixed 1.15× guidance | 55.47% | Yes |
| Qwen letter choice | 56.25% | Yes |
| First Qwen count fit | 56.25% | Yes |
| Second Qwen count fit | 56.84% | Yes |
| Pooled count fit | 54.04% | Yes |

The second Qwen count fit added nine hits in the 1,536-sequence validation comparison and was selected before testing checkpoint 2. [First-round training](results/path_count_v1/round1/training_report.json) · [Second-round training](results/path_count_v1/round2/training_report.json) · [Validation summary](results/path_count_v1/validation_summary.json) · [Locked selection](results/path_count_v1/lock.json)

## Per-step count holdout

Each method generated 1,536 sequences on the standard layout and 1,024 on the shorter spacer with frozen checkpoint 2. Each generation seed supplied 256 sequences. Metrics are means across seeds, and hit-rate intervals use paired bootstrap resampling of whole seed groups. The first Qwen count fit takes the same actions as the Qwen letter-choice control.

| Standard layout | Exact motif hits | FBD ↓ | Spanning 4-mer divergence ↓ | Diversity | Quality limits |
| --- | ---: | ---: | ---: | ---: | --- |
| Original guided sampler | 56.12% | 0.3859 | 0.05034 | 0.74166 | Pass |
| Fixed 1.15× guidance | 59.18% | 0.3906 | 0.05373 | 0.74065 | Pass |
| Qwen letter choice | 59.57% | 0.4027 | 0.05475 | 0.74061 | Pass |
| Qwen per-step count | 59.05% | 0.4070 | 0.05364 | 0.74073 | Pass |
| Pooled per-step count | 55.01% | 0.4444 | 0.04649 | 0.74176 | Fail |

| Shorter spacer | Exact motif hits | FBD ↓ | Spanning 4-mer divergence ↓ | Diversity | Quality limits |
| --- | ---: | ---: | ---: | ---: | --- |
| Original guided sampler | 51.37% | 0.4419 | 0.05761 | 0.74285 | Pass |
| Fixed 1.15× guidance | 54.59% | 0.4304 | 0.06176 | 0.74190 | Pass |
| Qwen letter choice | 56.05% | 0.4018 | 0.06438 | 0.74153 | Fail |
| Qwen per-step count | 56.15% | 0.3715 | 0.06527 | 0.74147 | Fail |
| Pooled per-step count | 57.52% | 0.4103 | 0.06826 | 0.74069 | Fail |

The Qwen count policy changed 1,556 reveal counts on the standard layout. These changes took place across steps 7 to 15, with the most changes at step 10. The average number of motif letters left for the final step fell from 0.451 to 0.257. Its exact hit rate dropped by 0.52 percentage points relative to Qwen on the standard layout (paired 95% interval −1.04 to −0.07). The local pattern metric improved on that layout. On the shorter spacer the count policy added one hit and exceeded the local divergence limit.

The pooled policy changed 1,447 of 1,536 group sizes at the first step alone on the standard layout and selected larger groups during several early steps. It lost 4.56 percentage points on that layout and had higher FBD. On the shorter spacer it gained 1.46 points (paired 95% interval −1.17 to +4.10) and exceeded the local divergence limit. The final comparison supports keeping the original Qwen reveal counts on the standard layout. [Locked holdout metrics and trajectories](results/path_count_v1/report.json)

## Matched midpoint comparison

The earlier midpoint policy reused its locked 0.25 target-letter bonus and the same 16-call budget. The Qwen letter-choice and original guided controls reproduced their hit rates on every matched seed.

| Layout | Midpoint exact motif hits | FBD ↓ | Spanning 4-mer divergence ↓ | Diversity | Quality limits |
| --- | ---: | ---: | ---: | ---: | --- |
| Standard | 62.70% | 0.3881 | 0.05918 | 0.73928 | Fail |
| Shorter spacer | 59.96% | 0.4159 | 0.06919 | 0.73997 | Fail |

Midpoint correction added 3.13 and 3.91 percentage points over Qwen letter choice on the standard and shorter-spacer layouts, respectively. Its spanning divergence increased by 0.00883 and 0.01158 relative to the original sampler, above the 0.006 allowance on both. The Qwen count policy had lower spanning divergence than midpoint correction and recorded 3.65 and 3.81 percentage points fewer exact hits. The fixed 1.15× guidance control passed all three quality limits on both layouts. [Same-seed midpoint metrics and contrasts](results/path_count_v1/matched_midpoint.json)

Run these commands from this folder to verify the locked count summary and reproduce the matched midpoint comparison. Use the existing checkpoint 2 path for `DENOISER_CHECKPOINT`.

```bash
export PYTHONDONTWRITEBYTECODE=1
python path_count_study.py report
python path_count_midpoint_match.py --checkpoint "$DENOISER_CHECKPOINT" --device mps
```
