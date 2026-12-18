# Full non-LLM common-coupling suite

Run `scripts/run_common_coupling_suite.py` on the `feature/common-coupling`
branch. It uses the main sampler for the primary comparisons and the existing
Appendix A.9 kernel for supplementary fixed timing/schedule controls. It does
not load or call an LLM, including when evaluating policies.

## Frozen protocol

| Stage | Configurations | Checkpoints | Sampling budget |
|---|---|---|---|
| Validation ablation | Unguided, exact paired overwrite, hard clamp, and 2 timing x 3 value cells | 0 | K=16,32; 512 sequences x 3 seeds |
| Guidance controls | Independent, joint, common values with independent timing; gamma = 0,10,50,200,1000,5000,20000,50000,100000,250000; unguided anchor | 0 | K=16,32,128; 512 x 3 |
| Equal-budget policy selection | 8 constant, 8 hand-written, 8 searched timing expressions for each of joint and common values | 0 | K=32; 512 x 3 |
| Appendix fixed controls | Joint/common x independent timing at 1,1.15,1.4,2 guidance; joint/common x shared,stratified,earlier,later timing at original guidance | 0 | K=16; 512 x 3 |
| Canonical held-out evaluation | Nine ablation/control configurations and all six validation-selected family/value winners | 0,1,2 | K=16,32; 1024 x 3 per checkpoint |
| Layout transfer | Same fifteen frozen configurations at starts 40 and 144, and spacers 6 and 12 | 0 | K=32; 1024 x 3 per layout |
| Appendix held-out evaluation | All sixteen fixed appendix configurations, without selecting on held-out outcomes | 0,1,2 | K=16; 384 x 2 per checkpoint |

Validation uses chr2 and generation seeds 0,1,2. Main held-out evaluations
use chr1 and generation seeds 1501,1502,1503. Appendix held-out evaluations
use chr1 and seeds 1401,1402, matching its two-seed design. The checkpoint
files are the three published `base_seed{0,1,2}/best.ckpt` denoisers.

The original gamma=20000 is fixed before running. Gamma sweeps are descriptive
ablations and do not retune it on the test split. Policy winners use the
repository's original validation selection rule: maximize exact hits subject
to outside 4-mer JS increase <=0.005 and diversity drop <=0.02 relative to
unguided, with lower FBD then spanning JS breaking ties. The existing selector
falls back to the best infeasible candidate if none qualify; this is recorded
explicitly in `frozen_policy_selection.json`. Each value mode has the same
candidate budget. The holdout protocol and winners are saved before evaluation.

The supplementary kernel uses fully shared timing, whereas the primary shared
cells use `rho=1 if both motif halves have masks else 0.25`. Earlier/later
controls change motif time to `t**0.85` / `t**1.2`; they do not preserve the
original reveal schedule. Report them separately from marginal-preserving
coupling. The supplementary table extends the paper's fourteen fixed
configurations with shared/common and earlier/common to complete both value
choices under every fixed timing rule.

Training new denoisers, fitting new learned replay policies, correction/repair
experiments, and peptide experiments are separate studies. This suite evaluates
the DNA common-coupling mechanism, fixed appendix controls, and the primary
paper's three non-LLM timing-policy families.

## Reproduce and resume

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python3 -u scripts/run_common_coupling_suite.py \
    --checkpoints runs/downloaded_checkpoints/base_seed0/best.ckpt \
                  runs/downloaded_checkpoints/base_seed1/best.ckpt \
                  runs/downloaded_checkpoints/base_seed2/best.ckpt \
    --device cuda --batch-size 64 --out runs/common_coupling_full
```

No autocast or TF32 is used. Every arm uses float32 denoiser predictions and
float64 coupling calculations. Metrics include FBD, K562 classifier scores,
full/outside/spanning 3-,4-,6-mer JS, diversity, uniqueness, memorization, GC,
and runtime. The primary sampler also records trajectory diagnostics.

`manifest.json` records code and checkpoint SHA-256 hashes, classifier hash,
runtime versions, seeds, counts, and configuration. Each completed seed writes
its metrics atomically under `tasks/` and generated sequences under `sequences/`.
Rerunning exactly the same command reuses completed tasks. Different code,
checkpoints, or protocol settings require a separate output directory.

`progress.json` reports the latest completed task and completion state.
`summary.md` and per-group JSON/Markdown tables are updated after each group.
Across-checkpoint summaries aggregate the nine main or six appendix
checkpoint/seed groups equally. The reported standard deviations are across
these groups, not a confidence interval or a between-denoiser standard deviation.

The report compares every arm to joint values with independent timing using
the appendix quality limits: FBD increase <=0.025, spanning JS <=0.006,
outside JS <=0.0003, diversity decrease <=0.003. These are descriptive checks,
not a new held-out selection procedure. Main value modes consume different
random draws: the suite does not claim paired-outcome confidence intervals
from matching seed labels.
