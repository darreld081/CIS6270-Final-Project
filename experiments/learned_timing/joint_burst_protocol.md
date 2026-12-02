# Occasional joint reveals of three or four letters

At each step before the final fill, a joint group is eligible if the motif still matches the letters written so far and at least the chosen group size remains masked. Draw one independent coin per eligible sequence and step. A heads result fills exactly three or four motif positions with the existing joint letter proposal. A tails result follows the usual reveal draw. Groups use the same conditional subset selection as the earlier learned count study. The sampler uses the frozen checkpoint and a 16-call budget.

The usual expected reveal count at a step is $md$, where $m$ is the number of remaining motif masks and $d$ is the usual per-position reveal probability. A fixed group of size $g$ with coin probability $p$ changes the expected count to $(1-p)md+pg$. At the first step with seven masks, the expected count rises from 0.4375 to 0.69375 for groups of three at $p=0.10$, or to 0.79375 for groups of four. This can advance the reveal schedule as well as group decisions.

## Validation and holdout

Compare groups of three and four at $p=0.05, 0.10, 0.20$ with the original guided and Qwen letter-choice controls. Also test groups of three at $p=0.10$ starting at step 3, because the first two steps had weaker early grouping outcomes in the paired count replays. The mean-preserving comparison uses a group of three with $p_t=\min(0.10,md/3)$ and lowers the tails-branch per-position probability to $(md-3p_t)/(m(1-p_t))$. This keeps the expected count at $md$ conditional on each eligible state.

Validation covers the standard layout and the shorter spacer on checkpoints 0 and 1. Select the rule with the highest average paired hit gain across checkpoints and layouts among those that meet the quality limits in every validation group. If none meet the limits, carry the highest-hit rule forward as exploratory. Both requested $p=0.10$ settings and the mean-preserving comparison also go into the locked holdout. Use checkpoint 2 with new generation seeds and compare 1,536 standard-layout and 1,024 shorter-spacer sequences per method.

The three quality measures are FBD, local motif-spanning 4-mer divergence, and mean pairwise Hamming distance. The limits relative to the original guided sampler are +0.025 FBD, +0.006 local divergence, and a 0.003 diversity decrease. Promotion requires a positive lower 95% paired hit-gain interval versus Qwen on the standard layout, quality on both layouts, and a shorter-spacer hit-rate loss of at most one percentage point. Resample paired seed groups for the interval. Record the probability of any joint group per sequence and the average number of motif letters written by step 8.

## Validation results

The hit change averages the paired differences versus Qwen over the four checkpoint and layout groups. Each rate was screened on 2,560 sequences. All eight settings exceeded the local divergence limit on at least one validation group.

| Joint-group rule | Change in exact hits | Groups within all quality limits |
| --- | ---: | ---: |
| Three, $p=0.05$ | −0.02 pp | 2/4 |
| Three, $p=0.10$ | +0.39 pp | 2/4 |
| Three, $p=0.20$ | +0.60 pp | 1/4 |
| Four, $p=0.05$ | −0.03 pp | 3/4 |
| Four, $p=0.10$ | +0.37 pp | 2/4 |
| Four, $p=0.20$ | +0.33 pp | 1/4 |
| Three, $p=0.10$ from step 3 | +0.81 pp | 2/4 |
| Three, mean-preserving | +0.68 pp | 1/4 |

The rule that starts at step 3 had the highest validation hit gain. It proceeded to the locked holdout as an exploratory candidate. [Validation metrics](results/joint_burst_v1/validation_summary.json) · [Locked comparison](results/joint_burst_v1/lock.json)

## Locked holdout results

| Standard layout | Exact motif hits | FBD ↓ | Local 4-mer divergence ↓ | Diversity | Quality limits |
| --- | ---: | ---: | ---: | ---: | --- |
| Original guided sampler | 54.49% | 0.2687 | 0.04631 | 0.74185 | Pass |
| Qwen letter choice | 58.20% | 0.2722 | 0.05041 | 0.74077 | Pass |
| Three, $p=0.10$ | 58.46% | 0.2930 | 0.05131 | 0.74050 | Pass |
| Four, $p=0.10$ | 58.33% | 0.3085 | 0.05089 | 0.74050 | Fail |
| Three, mean-preserving | 59.11% | 0.2816 | 0.05265 | 0.74034 | Fail |
| Three, $p=0.10$ from step 3 | 58.85% | 0.2903 | 0.05127 | 0.74049 | Pass |

| Shorter spacer | Exact motif hits | FBD ↓ | Local 4-mer divergence ↓ | Diversity | Quality limits |
| --- | ---: | ---: | ---: | ---: | --- |
| Original guided sampler | 55.47% | 0.3153 | 0.06626 | 0.74127 | Pass |
| Qwen letter choice | 58.98% | 0.3082 | 0.07139 | 0.74023 | Pass |
| Three, $p=0.10$ | 57.91% | 0.2866 | 0.07033 | 0.74052 | Pass |
| Four, $p=0.10$ | 57.91% | 0.2859 | 0.06977 | 0.74056 | Pass |
| Three, mean-preserving | 57.62% | 0.2864 | 0.06858 | 0.74070 | Pass |
| Three, $p=0.10$ from step 3 | 59.96% | 0.2942 | 0.07155 | 0.73993 | Pass |

The plain 10% rule produced at least one joint group in 48.76% of standard-layout sequences for groups of three and 43.49% for groups of four. By step 8 these variants had written an average of 4.30 and 4.39 motif letters, respectively, versus 3.48 with the usual Qwen reveal counts. Their standard-layout hit changes were +0.26 and +0.13 percentage points. Both lost 1.07 points on the shorter spacer. Groups of four also exceeded the FBD limit on the standard layout.

Starting groups of three at step 3 produced at least one group in 38.02% of standard-layout sequences. It gained 0.65 percentage points over Qwen on the standard layout (paired 95% interval −0.26 to +1.56) and 0.98 points on the shorter spacer (−0.20 to +2.15). It passed the quality limits on both holdout layouts. This gain is inconclusive on both layouts, and the rule exceeded the local divergence limit on the shorter spacer during validation.

The mean-preserving variant averaged 3.39 letters by step 8 on the standard layout. Its standard-layout hit gain was 0.91 points with a paired 95% interval of −1.30 to +3.19. It exceeded the local divergence limit on that layout and lost 1.37 points on the shorter spacer.

The comparison supports the usual Qwen reveal counts as the default. [Holdout metrics, paired intervals, and group usage](results/joint_burst_v1/report.json)

Run `python joint_burst_study.py report` in this folder to recheck the summary against the saved lock and evaluation. The checkpoint, source, validation, and sampling-cohort checks passed. All 62 project tests passed.
