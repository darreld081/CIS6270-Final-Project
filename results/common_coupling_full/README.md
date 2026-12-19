# Full non-LLM common-coupling results

All planned stages completed. Primary held-out results use 1,024 sequences per sampling seed, three seeds, and three independently trained denoisers.

| Budget | Value coupling / timing | Hit (%) | Change vs joint (pp) | FBD | Span JS | Out JS | Diversity |
|---|---|---:|---:|---:|---:|---:|---:|
| 16 | joint / independent | 53.46 | +0.00 | 0.2160 | 0.03838 | 0.00188 | 0.7421 |
| 16 | common / independent | 55.44 | +1.97 | 0.2218 | 0.04080 | 0.00175 | 0.7417 |
| 16 | joint / shared | 49.85 | +0.00 | 0.2479 | 0.03708 | 0.00192 | 0.7431 |
| 16 | common / shared | 56.47 | +6.62 | 0.2360 | 0.04587 | 0.00179 | 0.7434 |
| 32 | joint / independent | 53.43 | +0.00 | 0.2389 | 0.03770 | 0.00130 | 0.7422 |
| 32 | common / independent | 54.22 | +0.79 | 0.2501 | 0.03820 | 0.00129 | 0.7422 |
| 32 | joint / shared | 48.48 | +0.00 | 0.2530 | 0.03469 | 0.00133 | 0.7434 |
| 32 | common / shared | 56.89 | +8.41 | 0.2879 | 0.04689 | 0.00134 | 0.7435 |

These are observed differences; shared seed labels do not establish paired outcomes. No statistical superiority is claimed.

See [the full tables](summary.md), [seed-level metrics](per_seed_metrics.csv), and [the comparison figure](primary_comparison.png).

Checkpoint, classifier, source, sample-count and runtime provenance are in [manifest.json](manifest.json). Policy selection was frozen on chr2 before chr1 evaluation; see [the selection](frozen_policy_selection.json) and [holdout lock](holdout_lock.json).

The live run directory retains generated sequences and per-task recovery records; these are not duplicated in this report directory.
