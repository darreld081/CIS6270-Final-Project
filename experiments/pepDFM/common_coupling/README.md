# PepDFM common coupling

The DNA suite completed before any peptide GPU run. The native peptide study completed all 954 runs and exported its results.
The five-property study is running after verified property downloads and
real-model parity/preflight checks. `followup_status.json` records actual orchestration
status. Approved access and dataset downloads replaced the earlier access block.

## Native residue/motif study

`run_native_benchmark.py` uses the checksum-verified published checkpoint and
all three official splits (13,983/1,748/1,748 records; no exact split overlaps).
The canonical four-residue target is selected from training records at fixed
positions in a 20-residue peptide. It preserves the native uniform source,
quadratic schedule, 24-token predictions and revisable updates. Native BOS/EOS
positions are updated like the upstream solver; invalid boundaries and special
residue tokens are measured rather than silently corrected.

The 954 seed/configuration runs comprise:

- Validation guidance sweeps over eight gamma values for independent, joint,
  and common values, at K=16,32,100, with 512 samples x three seeds.
- Per-budget gamma selection using joint values on validation, maximizing hit
  rate subject to outside 2-mer JS increase <=0.01 and diversity drop <=0.02
  relative to unguided. All value modes then share this selected gamma. These
  tolerances are study choices, not biological guarantees.
- Unguided, exactly reused overwrite and persistent clamp controls, plus three
  timing strategies crossed with three value strategies.
- Eight constant, hand-written and searched timing rules per family and value
  mode (joint/common), selected on validation at K=32. Policy inputs count
  current motif mismatches, since PepDFM has no irreversible mask state.
- Canonical held-out comparisons at all three budgets, then adjacent/separated
  pairs, shifted motifs, and lengths 10/30 at K=32. Each uses 1,024 samples x
  three fresh generation seeds. One frozen peptide checkpoint is used.

Metrics include exact motif completion, per-site matches, validity, diversity,
uniqueness, exact training memorization, nearest-training normalized Hamming,
entropy and all/outside/target-overlapping 1-,2-,3-mer JS. Unlike the DNA study,
no classifier-based FBD is claimed. No paired-outcome confidence intervals are
inferred merely from matching seed labels. Source/data hashes, every completed
seed and generated sequences are retained for resumption.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python3 -u experiments/pepDFM/common_coupling/run_native_benchmark.py \
  --device cuda --out runs/peptide_common_native
```

## Five-property study

`run_property_benchmark.py` uses the original upstream demonstration protein
sequence, the five original property checkpoints and the original importance
vector `[1,1,1,0.5,0.2]`. This is a defined sampler comparison on that target;
it is not a reproduction of the paper's ten-target docking/structure study.
All five values are model predictions, without experimental validation.

The original method changes one position per sequence and step. That is the
control; common coupling has a nontrivial effect only for multi-position
updates. Matched two- and four-position blocks share the same candidate scoring
and hypercone logic. Common coupling changes only the dependence of their
stay/update choices, preserving each position's original update probability.
These are property-selected Bernoulli events, rather than fixed motif labels.

The 83 configurations each generate 100 samples (four seed blocks x 25):

- The original one-site control, independent/common blocks of two/four, and
  native unguided samples at lengths 8/12/16 with 100 denoiser calls.
- The five guided methods at K=16/32 for length 12.
- All five guided methods with each objective omitted and with each objective
  alone, at K=100 and length 12.
- A corresponding five-method no-hypercone ablation.

The original guided solver's final no-op call, omission of dt in the jump
probability, and candidate-index masking are retained and recorded. The only
upstream guidance-function adaptation is an optional explicit position list
for the block extension. The original one-site algorithm remains a control.
Denoiser evaluations, scored positions, logical property evaluations and actual
ESM evaluations are recorded separately. Multi-position comparisons use equal
blocks; their scorer budgets differ from the one-site control.

The ESM token-embedding backbones in the two neural property checkpoints are
shared only if all encoder/embedding tensors are identical. Differences in the
unused `pooler.dense` weights are recorded and allowed: both original heads
consume only `last_hidden_state`, which does not depend on that separate pooler
output. Original head class bodies are used unchanged;
cached and uncached neural scores must agree within 1e-4 before generation.
The tree scorers use the same frozen ESM mean embeddings and original score
orientations. Identical sequence scores are cached across arms, so elapsed time
is the cached execution time; use the recorded evaluation counts for algorithmic
cost comparisons rather than treating it as a cold-cache speed benchmark.

```bash
USE_TF=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python3 -u experiments/pepDFM/common_coupling/run_property_benchmark.py \
  --device cuda --out runs/peptide_common_properties
```

## Monitoring and output

- Native: `runs/peptide_common_native/{progress.json,summary.md,run.log}`.
- Downloads: `runs/pep_assets/property_download.log`,
  `runs/pep_assets/affinity_download.log`.
- Property study: `runs/peptide_common_properties/{progress.json,summary.md,run.log}`.
- Exported reports: `results/peptide_common_coupling/{native,properties}/`.
- The orchestrator `continue_suite.py` exports native results, waits for the
  property assets, and then starts/exports the property study. It records a
  failure explicitly and never labels partial runs complete.

Legacy-checkpoint compatibility preserves the unused absolute-position table
under the rotary ESM configuration and permits differences only in the unused
pooler. Real cached/uncached neural-head parity passed with a maximum absolute
difference of 1.43e-6 (tolerance 1e-4).

The exact source/data/configuration manifest must match when resuming a run.
Use a new output directory if the protocol or implementation changes.
