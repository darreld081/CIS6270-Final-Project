# Requested peptide follow-up

This document preserves the original study-design notes. The access block is
resolved, the DNA suite completed, and native peptide runs are active. The
property suite is queued behind native completion and verified downloads.
See `README.md` for the implemented protocol and `followup_status.json` for
current execution status.

The user requested both residue/motif completion and the original PepDFM
property-guided benchmark, starting after the DNA tests finish. Keep all work
on `feature/common-coupling`. Require DNA `progress.json` to say `complete`
and its exporter to report success before starting peptide GPU work.

## Assets and access

- Official code: https://github.com/ynuozhang/MOG-DFM at revision
  `f96a8046e3694fba8a6036625b070d9ac640578b`.
- Dataset and property models: https://huggingface.co/ChatterjeeLab/MOG-DFM.
  The user completed the access form, and the current login has approved
  repository access. Dataset split hashes match the prior reference reports.
- Public checkpoint mirror: https://huggingface.co/ChatterjeeLab/moPPIt.
  The downloaded PepDFM checkpoint SHA-256 is
  `0b7040a7f28bc7a96fa99a809b001236d5215ec520aa42d8a5a704adcd9aa442`,
  exactly matching the existing repository reference report.
- Expected split hashes are already recorded in
  `../tests/reference_pair_report.json`. Verify downloaded train/val/test bytes
  against these hashes; do not substitute a different peptide dataset.
- The verified upstream model source and solver code are staged under
  `runs/pep_assets/MOG-DFM/`. Dependency installation must be isolated from the
  running DNA environment. Do not download or load large ESM property models
  onto the GPU until the DNA suite completes.

## Residue and motif completion

Use the frozen 24-token PepDFM CNN, uniform residue source as in its native
sampling script, quadratic path `alpha(t)=t^2`, endpoint `1-1e-3`, and native
final endpoint projection. This is a revisable process: do not introduce DNA
mask tokens or disable guidance after a currently wrong residue.

Compare native unguided sampling, exact reused-sample overwrite, persistent
clamp, independent guided values, original joint-mixture values, and common
coupling under matched independent/shared update attempts. Include stratified
attempts as a separate fixed control. Preserve all 24-token marginal
probabilities in the main comparison and explicitly report generated special
symbols and invalid sequences. A residue-only support restriction, if studied,
is a separate ablation applied to every comparison arm.

Select target residue pairs/short motifs and canonical lengths using training
records only; choose guidance strength and non-LLM policy settings on validation
only. Keep adjacent-pair, separated-pair, short-motif, shifted-position, and
length-transfer comparisons separate. Use K=16,32 and the native 100-call
budget. Retain the DNA design's full-size validation and held-out counts
(512 and 1024 per seed, three seeds), with disjoint selection/evaluation seeds.
Only one published PepDFM denoiser is available: do not claim three independently
trained peptide checkpoints.

Measure exact completion, per-site marginals, validity, uniqueness, normalized
Hamming diversity, nearest-reference novelty, exact training memorization,
amino-acid composition and short-pattern divergence, runtime, and denoiser
calls. If using denoiser-feature Frechet distance, label it accordingly; it is
not the DNA classifier FBD or a biological assay. Also reproduce native
held-out denoising diagnostics to distinguish frozen-predictor limitations from
sampling changes. Audit split overlap and equal-length near duplicates.

## Original multi-objective benchmark

Retain all five original property scorers and original score directions:
anti-hemolysis, non-fouling, solubility, log10 half-life, and affinity for a
specified protein. Use the upstream published demonstration target unless the
user supplies another, and record its complete sequence in the frozen protocol.
The upstream importance vector is `[1,1,1,0.5,0.2]`.

The original MOG-DFM implementation chooses one site and one property-ranked
candidate per sequence per step. Common coupling is distributionally trivial
with only one selected site. Therefore:

1. Reproduce the original single-position sampler as a control.
2. Introduce fixed multi-position blocks with matched independent and common
   stay/update decisions. At site i, the candidate comes from the original
   ranking/hypercone filter and its original update probability is retained.
3. `coupled_property_updates` shares one uniform across these Bernoulli events,
   giving each selected site's property-preferred candidate its original
   marginal update probability. A rejected candidate must remain a no-op.
4. Count property-model calls and scored candidate sequences as well as denoiser
   calls. Compare the two block samplers at equal block size and budgets;
   distinguish them from the original one-site baseline's smaller scorer budget.
5. Include objective-removal controls, property-score distributions and Pareto
   trade-offs alongside validity, diversity, novelty and runtime. Preserve
   upstream quirks in the reproduction baseline and explicitly label any
   corrected implementation as an additional control.

The original scorer classes instantiate multiple ESM-650M models. Inspect
memory use and share identical frozen backbones or score sequentially without
changing predictions, before committing to a full run on the 8 GB RTX 4060.
Check numerical equivalence if sharing/caching embeddings. Freeze sample
counts, seeds, lengths, guidance settings, objective ablations, scorer hashes,
and target before any final evaluation. Match published property-benchmark
sample counts after checking the paper's exact protocol; do not invent them.

## Completed preparation

`kernel.py` implements the alphabet-independent common target draw, the native
quadratic attempt probability, and common property-selected stay/update events.
Five CPU checks pass: all 20/24 categorical marginals, the all-target minimum
bound, zero/one target probabilities, seeded reproducibility, the native path
formula, and property-update marginals. No real-data or generation-performance
conclusion follows from these kernel checks.

The run harnesses, dependency-gated controller, and result export are now
implemented. The property controller verifies shared backbone equality, cached
head parity, and a real-model preflight before the full property run. Consult
`README.md` and the recorded execution status for completion claims.
