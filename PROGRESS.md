# Common-coupling implementation and experiment progress

Updated: 2026-12-20. Branch: `feature/common-coupling`.

All paths in this document are relative to the Git repository root, the directory containing this file. The supplied paper is outside that root at `../cis6270_fall_2026_project_2_latex_final.pdf`. This is a record of the work completed in this chat, not a claim that pre-existing experiments were rerun.

## Current status

All three configured non-LLM suites are complete and exported. Their live and exported `progress.json` files report `complete`; `experiments/pepDFM/common_coupling/followup_status.json` also reports `complete`.

| Suite | Completed seed/configuration runs | Scope | Exported report |
|---|---:|---|---|
| DNA common coupling | 1,065 | Three denoisers; baselines, coupling/timing, gamma, policies, appendix controls, layout transfer | [DNA summary](results/common_coupling_full/summary.md) |
| Native PepDFM completion | 954 | One denoiser; residue/motif completion, gamma, coupling/timing, policies, layout/length transfer | [Native peptide summary](results/peptide_common_coupling/native/summary.md) |
| Five-property peptide guidance | 332 | 83 configurations, four seed blocks each, 25 peptides per block: 8,300 peptides | [Property summary](results/peptide_common_coupling/properties/summary.md) |
| **Total** | **2,351** | All configured studies finished | |

Common coupling improves completion in some settings, especially DNA with shared timing. Peptide completion gains are smaller and disappear at the highest canonical budget. Property-guided generation shows useful predicted-score improvements in some matched comparisons, accompanied by lower diversity. None of these results establishes universal or statistically significant superiority.

## Work completed in this chat

1. Read the supplied final paper and implemented the Appendix A.9 common-coupling construction in the DNA sampler, preserving its guided categorical marginals and existing timing behavior.
2. Added exact-kernel and stochastic verification, opt-in experiment support, a resumable full non-LLM suite, and report/figure export.
3. Downloaded and checksum-verified all three published DNA denoisers and ran the full configured suite on the available NVIDIA RTX 4060 GPU. The early assumption that the machine was CPU-only was superseded by the GPU run.
4. Investigated the original choice of gamma = 20,000, its manual notebook selection, and the distinction between fixed gamma and the dynamically computed guidance weight.
5. Discussed Doob's h-transform. No new Doob transform, exact conditional sampler, or Doob ablation was implemented or run.
6. Prepared the requested peptide follow-up for both native residue/motif completion and the original five-property guidance setting. DNA completion was a prerequisite before peptide GPU work.
7. Downloaded and verified the PepDFM checkpoint. The gated official dataset/property-model download initially failed because the current account lacked approved access. After the user submitted the access form, access with the existing login succeeded; the official assets were downloaded and verified. That access block is resolved.
8. Adapted coupling to the native revisable peptide process, completed its validation and held-out suite, and exported the results.
9. Reproduced the original one-site property-guided method as a control and added matched independent/common two- and four-site block extensions. Completed all 83 property configurations and their objective/budget/length/hypercone ablations.
10. Resolved checkpoint/runtime compatibility issues, checked real-model scorer parity, resumed completed work safely, retained per-seed records and generated sequences, and exported the final property study.
11. Created this consolidated progress record and its exact companion file inventory.

No denoisers were retrained, and no new LLM policies were generated, fitted, or evaluated as part of these suites. The searched policies are non-LLM expression searches. Routine status checks monitored and continued the authorized runs rather than starting new studies.

## Implementation and mathematical interpretation

### DNA sampler

The new `value="common"` mode is implemented in `src/dfm/guided_sampler.py`. For a feasible partial motif, the sampler computes

```text
r = product of current target probabilities at masked motif sites
w = gamma * r / (1 + gamma * r)
Q_i(a) = (1 - w) * p_i(a) + w * 1[a = target_i]
u_i = Q_i(target_i)
```

One uniform random variable is shared across the remaining motif positions of each sequence. A position chooses its target if the uniform is below `u_i`; otherwise it draws a non-target symbol from the conditional residual distribution. This preserves each `Q_i` while coordinating target choices. It adds no denoiser evaluations and does not alter the reveal schedule. Existing defaults remain unchanged, and the experiment CLI exposes `--include-common-coupling`.

At a fixed feasible state, the probability that every position in a selected subset proposes its target is the minimum of its target marginals. This fixed-state property does not guarantee improved final completion: later contexts and reveal decisions affect the trajectory.

The implementation retains the DNA sampler's independent native fallback when `r == 0`, including irreversible mismatches and zero-probability targets. It handles deterministic targets and singleton states. At gamma = 0, common coupling still introduces dependence between feasible target choices, so it is not an unguided joint-distribution control even though its per-position marginals equal the denoiser's.

Details: [construction and invariants](docs/common_coupling.md), [suite protocol](docs/common_coupling_suite.md).

### Why gamma was 20,000, and whether w is dynamic

The pre-existing gamma sweeps are `results/val_gamma_sweep/gamma_sweep.md` and `results/val_gamma_sweep_high/gamma_sweep.md`, with their corresponding JSON files. They show the completion/quality/diversity trade-off. The sweep reports metrics; it does not automatically choose 20,000. `reproduce_experiments.ipynb` explicitly sets `CHOSEN_GAMMA = 20000`; `colab_experiments.ipynb` also contains manual gamma choices from earlier exploratory stages.

Gamma is fixed within a configured run, while `w` changes with the current sequence, time, predictions, and remaining constraints through `r`. For seven uniformly predicted DNA bases, `r = 4^-7 = 1/16384`; gamma = 20,000 gives `w` about 0.55. This explains why a numerically large gamma need not mean near-deterministic guidance.

`w` is the effective mixture weight in this guided sampler. It should not be identified with a universal guidance parameter in every DFM implementation. Common coupling changes the dependence between position choices while retaining this sampler's guided marginals. The main DNA comparison kept gamma = 20,000 to isolate that change; it was not established as optimal for common coupling or every budget. Peptide gamma was selected independently on validation.

### Doob's h-transform discussion

No additional Doob's h-transform was applied. An exact conditional-process construction would require the appropriate remaining-success function for the evolving process; it would be a different conditioning study. The current experiments isolate coupling at fixed guided marginals. Applying another guidance transformation would change that comparison and would need separate validation rather than being described as part of the completed coupling experiment.

### Native peptide adaptation

`experiments/pepDFM/common_coupling/kernel.py` supplies alphabet-independent common draws and property-selected update coupling. `native.py` preserves PepDFM's native uniform source, quadratic path `alpha(t)=t^2`, revisable updates, 24-token predictions, and final projection. It does not import DNA's irreversible-mask assumptions. Native boundary/special-token failures are measured rather than silently corrected.

The official split sizes are 13,983 training, 1,748 validation, and 1,748 test records; the recorded audit found no exact duplicates or cross-split overlaps. The canonical length is 20, with zero-based constrained positions `[5, 6, 13, 14]` and token targets `[7, 15, 5, 13]`, selected using training records only. Only one published peptide denoiser was used.

### Property-guided adaptation

The original property method updates one site per sequence per step. Common coupling is distributionally trivial at one site. The extension therefore compares matched two- and four-site blocks, sharing a uniform across property-selected stay/update events while preserving each site's update probability. The original one-site method remains a control.

The study retains the original five scorer directions and importance vector `[1, 1, 1, 0.5, 0.2]`: anti-hemolysis, nonfouling, solubility, log10 half-life, and affinity. It uses the official demonstration protein, recorded completely in `results/peptide_common_coupling/properties/manifest.json`, not ten separate targets. The original final no-op call, jump-probability convention, and candidate-index masking are retained and documented.

Block methods score more candidate positions than the original one-site control. Common coupling's effect must therefore be assessed against the independent method at the same block size. Denoiser calls, scored positions, logical property evaluations, and actual ESM evaluations are tracked separately. Score caching means elapsed time is not a cold-cache performance benchmark.

## Completed experimental results

Here `K` is the configured denoiser-call/step budget. Percentage-point changes use unrounded underlying rates where available. FBD is the DNA classifier-feature distance; JS denotes Jensen-Shannon divergence. Lower FBD/JS and higher completion/diversity are preferred, subject to the task trade-offs.

### DNA: canonical held-out comparison

Each main method/budget used three denoisers x three generation seeds x 1,024 sequences = 9,216 samples. Selection used chr2; held-out evaluation used chr1. Gamma was fixed at 20,000.

| K | Timing | Joint hit | Common hit | Common minus joint | Joint FBD | Common FBD | Joint motif-span JS | Common motif-span JS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 16 | Independent | 53.46% | 55.44% | +1.97 pp | 0.2160 | 0.2218 | 0.03838 | 0.04080 |
| 32 | Independent | 53.43% | 54.22% | +0.79 pp | 0.2389 | 0.2501 | 0.03770 | 0.03820 |
| 16 | Shared | 49.85% | 56.47% | +6.62 pp | 0.2479 | 0.2360 | 0.03708 | 0.04587 |
| 32 | Shared | 48.48% | 56.89% | +8.41 pp | 0.2530 | 0.2879 | 0.03469 | 0.04689 |

The reported quality limits, relative to the independent-timing/joint-value baseline for the same condition, were increases of at most 0.025 FBD, 0.006 motif-span JS, and 0.0003 outside JS, with diversity falling by at most 0.003. Independent/common passed these limits in the averaged canonical results at both budgets. Checkpoint 2 at K=16 failed the FBD limit, so the average does not establish checkpoint-wide robustness. Shared/common exceeded the motif-span JS limit at both budgets and the FBD limit at K=32.

All DNA runs reported valid outputs, 100% within-run uniqueness, and zero exact training memorization. Guided diversity was approximately 0.742-0.743. Overwrite/clamp achieved 100% motif hits but had motif-span JS around 0.111-0.115 and diversity around 0.720-0.723; clamp also had much worse FBD.

Sources: `results/common_coupling_full/test_across_checkpoints_K16.json`, `results/common_coupling_full/test_across_checkpoints_K32.json`, and their Markdown companions.

### DNA: completed ablations and transfer

| Experiment | Completed scope | Main observation |
|---|---|---|
| Timing x value | Independent/shared timing x independent/joint/common values, with unguided/overwrite/clamp controls | Common values particularly helped shared timing; independent per-site values under shared timing were weak. |
| Gamma | Ten strengths from 0 to 250,000 at K=16/32/128 | Stronger guidance raised completion but worsened local-pattern fidelity/diversity. In these fresh sweeps, common's lowest mean FBD occurred at 20,000 and joint's at 50,000; this did not retune the primary test. |
| Non-LLM policies | Eight constant, eight handwritten, eight searched expressions for each of joint/common values: 48 candidates | Selected common policies had identical held-out performance, consistent with effectively shared timing; no demonstrated benefit from more elaborate rules. |
| Appendix controls | Joint/common at 1x/1.15x/1.4x/2x guidance, plus shared/stratified/earlier/later controls; 16 fixed configurations | Moderate extra guidance could help within averaged quality limits; larger increases usually failed them. Schedule-changing controls are separate from marginal-preserving coupling. |
| Layout transfer | Starts 40/144 and spacers 6/12, K=32, checkpoint 0 | Independent/common changes were 0 to +1.53 pp; three of four layouts passed quality limits. Shared/common's larger completion gains often failed motif-span quality limits. |

On the separate appendix holdout (three denoisers x two seeds x 384 samples per configuration), the independent/joint baseline reached 55.03%. Independent/common at original guidance reached 56.34%. Common at 1.15x guidance reached **60.07%**, versus 58.16% for joint at the same multiplier. It was the highest-hit fixed configuration passing the averaged quality limits, but its FBD increase was close to the 0.025 threshold. At 1.4x and 2x, completion rose further while quality limits failed. The stronger-common setting has not been evaluated across the transfer layouts.

Full sources: `results/common_coupling_full/summary.md`, `results/common_coupling_full/test_appendix_across_checkpoints.json`, and the per-group files enumerated below.

### Peptides: canonical residue/motif completion

Each held-out method/budget used three seeds x 1,024 = 3,072 samples. Validation selected gamma = **10,000 at all three budgets**, using joint values and the frozen outside-2-mer/diversity criterion; all value methods shared that selection.

| K | Joint hit, independent timing | Common hit, independent timing | Change | Joint hit, shared timing | Common hit, shared timing |
|---|---:|---:|---:|---:|---:|
| 16 | 10.42% | 12.76% | +2.34 pp | 7.88% | 10.35% |
| 32 | 11.46% | 12.08% | +0.62 pp | 7.29% | 11.17% |
| 100 | 11.88% | 11.62% | -0.26 pp | 7.71% | 11.20% |

The independent-timing benefit was strongest at K=16 and absent at K=100. Common helped relative to joint under shared timing, but the shared methods remained weaker than the main independent-timing comparison. At K=100, stratified/joint reached 12.92%, versus 11.43% for stratified/common.

Independent-timing diversity remained around 0.936-0.938. Validity was effectively 100%, except one invalid sample among 3,072 for independent/common at K=16. Overwrite/clamp achieved 100% completion but reduced diversity to approximately 0.751 and increased target-overlapping 2-mer JS to approximately 0.614, versus about 0.037-0.050 for the canonical guided methods.

Sources: `results/peptide_common_coupling/native/test_canonical_K16.json`, `results/peptide_common_coupling/native/test_canonical_K32.json`, `results/peptide_common_coupling/native/test_canonical_K100.json`.

### Peptides: completed completion ablations and transfer

- Gamma: eight strengths from 0 to 10,000,000, crossed with three value modes at K=16/32/100. Very strong guidance produced roughly 90-98% validation completion, with substantial diversity loss and local-pattern distortion.
- Timing/value: independent/shared/stratified timing x independent/joint/common values, plus unguided, reused-sample overwrite, and persistent clamp controls.
- Policies: 48 validation candidates, as in the DNA family structure. The selected constant rule was rho = 0 for both joint/common; handwritten/searched policies gave no consistent held-out improvement.
- Six transfers: adjacent pair, separated pair, left/right motif shifts, and lengths 10/30. For independent timing, common's completion changes were approximately +0.03, 0.00, -0.16, -0.03, +0.91, and +0.20 pp, respectively. Pair completion was about 95% for both methods, but two constraints at the same gamma are easier than the canonical four-site motif and should not be interpreted as improved performance on that task.

Full source: `results/peptide_common_coupling/native/summary.md` and its per-group JSON files.

### Peptides: five-property benchmark and ablations

All entries below are scorer predictions for the official demonstration target, not measured biological outcomes. Higher values are preferred in all five score columns. Half-life is summarized in hours after converting capped log10 predictions; the cap corresponds to 100 hours.

At length 12 and K=100, with all five objectives:

| Method | Anti-hemolysis | Nonfouling | Solubility | Predicted half-life (h) | Affinity score | Diversity |
|---|---:|---:|---:|---:|---:|---:|
| Native unguided | 0.8774 | 0.3629 | 0.3405 | 2.162 | 5.2284 | 0.9390 |
| Original one-site | 0.9399 | 0.8512 | 0.8414 | 28.922 | 5.9929 | 0.8972 |
| Two-site independent | 0.9482 | 0.8892 | 0.8863 | 48.431 | 6.0550 | 0.8699 |
| Two-site common | 0.9489 | 0.8835 | 0.8818 | 50.952 | 6.1062 | 0.8678 |
| Four-site independent | 0.9472 | 0.8691 | 0.8743 | 56.560 | 6.1632 | 0.8690 |
| Four-site common | 0.9500 | 0.8824 | 0.8941 | 57.147 | 6.2282 | 0.8418 |

Four-site common improved all five mean scores against its matched independent control at this setting, with diversity lower by 0.0272. That pattern was not universal:

- At length 8, four-site common improved anti-hemolysis, half-life, and affinity, but reduced nonfouling and solubility; diversity fell from 0.8510 to 0.8180.
- At length 16, four-site common improved anti-hemolysis, nonfouling, and solubility, but reduced half-life and affinity; diversity fell from 0.8872 to 0.8773.
- Common reduced diversity in all six matched two-/four-site full-objective comparisons at K=100 across lengths 8/12/16.
- At length 12, K=16, four-site common worsened four of the five scores relative to four-site independent; predicted half-life fell from 15.110 to 12.514 hours. At K=32 the results were mixed, including half-life falling from 32.180 to 28.268 hours.

All 83 configurations completed:

| Group | Configurations | Definition |
|---|---:|---|
| Length/full-objective | 18 | Lengths 8/12/16 x original one-site, two-/four-site independent/common, and native unguided; K=100 |
| Coarse budgets | 10 | Five guided methods at K=16/32, length 12 |
| Objective removal / single objective | 50 | Five omitted-objective and five single-objective settings x five guided methods, length 12, K=100 |
| No hypercone | 5 | Five guided methods without hypercone aggregation, length 12, K=100 |

Representative four-site-common ablations at length 12, K=100 show objective conflicts:

| Setting | Observation |
|---|---|
| All five objectives | Affinity 6.2282; solubility 0.8941; predicted half-life 57.147 h |
| Affinity only | Affinity 8.6640, but solubility 0.1642 and predicted half-life 4.088 h |
| Half-life only | Mean predicted half-life reached the 100 h cap; the other objectives were not jointly optimized |
| Without half-life | Predicted half-life 0.935 h, while nonfouling/solubility rose to 0.9358/0.9403 |
| No hypercone | Predicted half-life 11.206 h, versus 57.147 h with the full aggregation |

All property configurations reported valid peptides and zero exact training memorization. This does not establish functional novelty. Property score distributions and within-cohort Pareto fractions are saved in `results/peptide_common_coupling/properties/results.json` and `results/peptide_common_coupling/properties/pareto_fractions.json`. Pareto comparisons must retain the same objectives, length, and budget; they do not establish biological dominance.

## Verification, compatibility fixes, and provenance

- DNA verification covers exact-kernel normalization, categorical/reveal marginals, first-order behavior, target-intersection probabilities, live/exact transition agreement, mask survival, deterministic/impossible targets, singleton/mismatch states, reproducibility, and checkpoint integration.
- Peptide verification covers 20-/24-symbol common marginals, native attempt probabilities, revisable sampling, property-update marginals, one-site coupling identity, and matched denoiser budgets.
- The last recorded combined test run passed **110 tests**, with two existing Lightning warnings. This documentation update does not rerun the GPU suites or claim a new test result.
- The safe checkpoint loader was made compatible with legacy NumPy metadata.
- Property backbone sharing requires identical encoder/embedding tensors. A difference in unused `pooler.dense.weight` is recorded and permitted because the original heads consume `last_hidden_state`.
- The legacy unused absolute-position table is retained under rotary ESM configuration. Cached/uncached neural-head parity passed: maximum absolute difference **1.43e-6**, below the **1e-4** tolerance.
- Real-model preflight passed before full property sampling, including one-site coupling identity and matched denoiser counts.
- An integer-dtype fix for empty target indices unblocked unguided peptide controls. Twenty previously completed property seed runs were retained; nine nonempty-target sampler checks were bitwise unchanged. The migration audit is exported.
- Manifests record code/model/data hashes, seeds, counts, selections, target, scorer directions, and runtime versions. Completed tasks are atomic and resumable. Matching seed labels across methods do not imply paired sample trajectories because methods consume randomness differently.
- The DNA suite took approximately 100 minutes; native peptide completion approximately 27 minutes. Property progress reports approximately 15.8 hours since its final resume, not a complete cold-start end-to-end timing. Caching and resumed tasks limit cross-method wall-time interpretation.

## Files changed or added for the implementation

The implementation history starts at commit `60eba7e` after baseline `c86bb06`, on `feature/common-coupling`. The latest implementation commit at this snapshot is `b3c81f9`. Exported artifacts and this documentation can exist as uncommitted files; completion does not imply everything has been committed or merged.

| Repo-relative file | Purpose |
|---|---|
| `README.md` | Repository entry-point documentation and links |
| `src/dfm/guided_sampler.py` | DNA common values and exact transition oracle |
| `src/dfm/experiment.py` | Opt-in common coupling in experiment evaluation |
| `scripts/run_baselines_and_ablation.py` | CLI support for common-value ablations |
| `scripts/run_common_coupling_suite.py` | Resumable full DNA suite, selections, held-out/transfer evaluation |
| `scripts/summarize_common_coupling_suite.py` | DNA export, per-seed metrics, comparison plots |
| `tests/test_guided_sampler.py` | DNA kernel, sampler, and integration checks |
| `tests/test_peptide_common_coupling.py` | Alphabet-independent/common-property kernel checks |
| `tests/test_peptide_native_sampler.py` | Native PepDFM sampler and compatibility checks |
| `tests/test_peptide_property_sampler.py` | Property block sampler, cost, and scorer checks |
| `docs/common_coupling.md` | Mathematical construction, invariants, fallback, usage |
| `docs/common_coupling_suite.md` | Frozen DNA protocol and reproduction |
| `experiments/pepDFM/common_coupling/README.md` | Implemented peptide protocol and run instructions |
| `experiments/pepDFM/common_coupling/PROTOCOL.md` | Original peptide follow-up design and preparation history |
| `experiments/pepDFM/common_coupling/kernel.py` | General common draw, native timing, property update coupling |
| `experiments/pepDFM/common_coupling/native.py` | PepDFM model/data adapters, native sampling, metrics, checkpoint compatibility |
| `experiments/pepDFM/common_coupling/properties.py` | Original property scorer integration, caching/parity, block sampler |
| `experiments/pepDFM/common_coupling/run_native_benchmark.py` | Native peptide validation, canonical evaluation, transfer |
| `experiments/pepDFM/common_coupling/run_property_benchmark.py` | 83 property configurations, scorer preflight, provenance, results |
| `experiments/pepDFM/common_coupling/download_assets.py` | Verified official dataset/property asset downloads |
| `experiments/pepDFM/common_coupling/continue_suite.py` | Dependency-gated sequential execution and export |
| `experiments/pepDFM/common_coupling/export_results.py` | Peptide result export and native comparison figures |
| `experiments/pepDFM/common_coupling/assets_manifest.json` | Upstream source/checkpoint provenance |
| `experiments/pepDFM/common_coupling/dataset_manifest.json` | Approved official dataset revision and checksums |
| `experiments/pepDFM/common_coupling/property_assets_manifest.json` | Completed scorer downloads and checksums |
| `experiments/pepDFM/common_coupling/followup_status.json` | Final orchestration status |
| `PROGRESS.md` | This consolidated record |
| `PROGRESS_FILES.tsv` | Exact inventory of study files, including every per-seed task and sequence-bank filename |

Pre-existing files consulted for gamma/provenance include `reproduce_experiments.ipynb`, `colab_experiments.ipynb`, `results/val_gamma_sweep/gamma_sweep.md`, `results/val_gamma_sweep/gamma_sweep.json`, `results/val_gamma_sweep_high/gamma_sweep.md`, `results/val_gamma_sweep_high/gamma_sweep.json`, and `experiments/pepDFM/tests/reference_pair_report.json`. These were reference material, not new experiments in this chat.

## Downloaded assets and raw run locations

The following are local artifacts; large assets, generated sequence banks, and raw run directories are not necessarily tracked by Git. Exact filenames are listed in [the inventory](PROGRESS_FILES.tsv).

| Location / file | Contents or role |
|---|---|
| `runs/downloaded_checkpoints/base_seed0/best.ckpt` | Published DNA denoiser 0 |
| `runs/downloaded_checkpoints/base_seed1/best.ckpt` | Published DNA denoiser 1 |
| `runs/downloaded_checkpoints/base_seed2/best.ckpt` | Published DNA denoiser 2 |
| `runs/common_coupling_full/` | DNA task JSONs, sequence banks, log, progress, manifest, frozen selections, all group tables, export status |
| `runs/peptide_common_native/` | Native peptide task JSONs, sequence banks, log, manifest, holdout lock, all group tables |
| `runs/peptide_common_properties/` | Property task JSONs, sequence banks, log, all scores, Pareto fractions, scorer parity/preflight, migration audits |
| `runs/pep_assets/MOG-DFM/` | Verified staged upstream source, official dataset, PepDFM checkpoint, property checkpoints |
| `runs/pep_assets/dataset_download_manifest.json` | Official split download provenance |
| `runs/pep_assets/property_download_manifest.json` | Final property asset hashes and paths |
| `runs/pep_assets/property_download_progress.json` | Asset download completion record |
| `runs/pep_assets/property_download.log` | Property download log |
| `runs/pep_assets/affinity_download.log` | Affinity checkpoint download log |

The staged upstream tree includes `ckpt/peptide/cnn_epoch200_lr0.0001_embed512_hidden256_loss3.1051.ckpt`, `models/peptide_models.py`, `models/peptide_classifiers.py`, `PepDFM_unconditional_sample.py`, `flow_matching/solver/discrete_solver.py`, and `flow_matching/utils/multi_guidance.py`, all under `runs/pep_assets/MOG-DFM/`. The five scorer files under its `classifier_ckpt/` are `best_model_hemolysis.json`, `best_model_nonfouling.json`, `best_model_solubility.json`, `best_model_half_life.pth`, and `binding_affinity_unpooled.pt`. The local half-life filename maps to the verified upstream `best_model_half_life_old.pth`, as recorded in the asset manifest.

Raw tasks and sequence banks are separate files: DNA has 1,065 of each, native peptides 954 of each, and property peptides 332 of each. The exported reports do not duplicate these sequence banks. Dependency environments, package caches, `.git`, and bytecode are excluded from the study inventory; runtime/model/configuration provenance is retained in the manifests. The inventory lists filenames and sizes, not credentials or checkpoint contents.

## TODO and follow-up work

The requested configured non-LLM benchmark/ablation runs are finished. The unchecked items below are future reporting/research work, not currently running jobs or missing runs from those completed suites.

- [x] Implement and verify DNA common coupling on a new branch.
- [x] Download all three DNA denoisers and run/export the full configured non-LLM suite.
- [x] Investigate gamma = 20,000 and explain dynamic `w`.
- [x] Resolve official peptide dataset/model access with the approved existing account.
- [x] Complete/export native peptide completion and transfer experiments.
- [x] Complete/export the 83-configuration property study, including objective and hypercone ablations.
- [x] Record results, provenance, relevant filenames, limitations, and remaining work here.
- [ ] Review and commit the final property exports, final status update, regenerated native PDF, and this progress/inventory documentation on `feature/common-coupling`; no merge or publication has been performed by this documentation task.
- [ ] Reconcile historical status prose in `experiments/pepDFM/common_coupling/README.md` and `experiments/pepDFM/common_coupling/PROTOCOL.md`, which still describe earlier running/queued stages. The final JSON completion records and this dated snapshot take precedence for current status.
- [ ] Prepare publication-ready property trade-off/diversity figures and a consolidated paper results section. Native peptide and DNA comparison figures already exist.
- [ ] Quantify uncertainty with a justified independent-seed/checkpoint analysis before claiming significance; matching random-seed labels alone is insufficient for paired-outcome inference.
- [ ] Assess stronger-common DNA guidance on transfer layouts and across denoisers with validation-frozen settings, since the promising 1.15x appendix result was not tested for transfer.
- [ ] If extending policy research, use equal search/validation budgets and require improvements over the simple constant baselines. No LLM-policy follow-up is currently included.
- [ ] Audit whether additional native held-out denoising and equal-length near-duplicate diagnostics proposed in the original peptide design warrant separate reports; the completed manifest proves exact split overlap/duplicate checks, not every proposed diagnostic.
- [ ] If broader peptide property claims are desired, extend beyond the demonstration protein to the paper's target panel and structural/docking evaluation under a separately frozen protocol. This is outside the completed 83 configurations.
- [ ] Treat assay confirmation as separate work: the saved property scores do not establish measured affinity, half-life, or other biological properties.
- [ ] Consider a separately specified Doob-transform/conditional-process study only if the research question changes; no such implementation or ablation is required for the present marginal-preserving coupling comparison.

## Exact exported report filenames

The appendix below enumerates every exported report file present at this snapshot. The companion `PROGRESS_FILES.tsv` additionally names every raw per-seed task, sequence-bank artifact, relevant staged asset, and changed implementation file.


### `results/common_coupling_full`

- [`results/common_coupling_full/README.md`](results/common_coupling_full/README.md)
- [`results/common_coupling_full/data_manifest.json`](results/common_coupling_full/data_manifest.json)
- [`results/common_coupling_full/download_manifest.json`](results/common_coupling_full/download_manifest.json)
- [`results/common_coupling_full/frozen_policy_selection.json`](results/common_coupling_full/frozen_policy_selection.json)
- [`results/common_coupling_full/hardware.json`](results/common_coupling_full/hardware.json)
- [`results/common_coupling_full/holdout_lock.json`](results/common_coupling_full/holdout_lock.json)
- [`results/common_coupling_full/manifest.json`](results/common_coupling_full/manifest.json)
- [`results/common_coupling_full/per_seed_metrics.csv`](results/common_coupling_full/per_seed_metrics.csv)
- [`results/common_coupling_full/primary_comparison.pdf`](results/common_coupling_full/primary_comparison.pdf)
- [`results/common_coupling_full/primary_comparison.png`](results/common_coupling_full/primary_comparison.png)
- [`results/common_coupling_full/progress.json`](results/common_coupling_full/progress.json)
- [`results/common_coupling_full/run.log`](results/common_coupling_full/run.log)
- [`results/common_coupling_full/summary.md`](results/common_coupling_full/summary.md)
- [`results/common_coupling_full/test_across_checkpoints_K16.json`](results/common_coupling_full/test_across_checkpoints_K16.json)
- [`results/common_coupling_full/test_across_checkpoints_K16.md`](results/common_coupling_full/test_across_checkpoints_K16.md)
- [`results/common_coupling_full/test_across_checkpoints_K32.json`](results/common_coupling_full/test_across_checkpoints_K32.json)
- [`results/common_coupling_full/test_across_checkpoints_K32.md`](results/common_coupling_full/test_across_checkpoints_K32.md)
- [`results/common_coupling_full/test_appendix_across_checkpoints.json`](results/common_coupling_full/test_appendix_across_checkpoints.json)
- [`results/common_coupling_full/test_appendix_across_checkpoints.md`](results/common_coupling_full/test_appendix_across_checkpoints.md)
- [`results/common_coupling_full/test_appendix_checkpoint0.json`](results/common_coupling_full/test_appendix_checkpoint0.json)
- [`results/common_coupling_full/test_appendix_checkpoint0.md`](results/common_coupling_full/test_appendix_checkpoint0.md)
- [`results/common_coupling_full/test_appendix_checkpoint1.json`](results/common_coupling_full/test_appendix_checkpoint1.json)
- [`results/common_coupling_full/test_appendix_checkpoint1.md`](results/common_coupling_full/test_appendix_checkpoint1.md)
- [`results/common_coupling_full/test_appendix_checkpoint2.json`](results/common_coupling_full/test_appendix_checkpoint2.json)
- [`results/common_coupling_full/test_appendix_checkpoint2.md`](results/common_coupling_full/test_appendix_checkpoint2.md)
- [`results/common_coupling_full/test_checkpoint0_K16.json`](results/common_coupling_full/test_checkpoint0_K16.json)
- [`results/common_coupling_full/test_checkpoint0_K16.md`](results/common_coupling_full/test_checkpoint0_K16.md)
- [`results/common_coupling_full/test_checkpoint0_K32.json`](results/common_coupling_full/test_checkpoint0_K32.json)
- [`results/common_coupling_full/test_checkpoint0_K32.md`](results/common_coupling_full/test_checkpoint0_K32.md)
- [`results/common_coupling_full/test_checkpoint1_K16.json`](results/common_coupling_full/test_checkpoint1_K16.json)
- [`results/common_coupling_full/test_checkpoint1_K16.md`](results/common_coupling_full/test_checkpoint1_K16.md)
- [`results/common_coupling_full/test_checkpoint1_K32.json`](results/common_coupling_full/test_checkpoint1_K32.json)
- [`results/common_coupling_full/test_checkpoint1_K32.md`](results/common_coupling_full/test_checkpoint1_K32.md)
- [`results/common_coupling_full/test_checkpoint2_K16.json`](results/common_coupling_full/test_checkpoint2_K16.json)
- [`results/common_coupling_full/test_checkpoint2_K16.md`](results/common_coupling_full/test_checkpoint2_K16.md)
- [`results/common_coupling_full/test_checkpoint2_K32.json`](results/common_coupling_full/test_checkpoint2_K32.json)
- [`results/common_coupling_full/test_checkpoint2_K32.md`](results/common_coupling_full/test_checkpoint2_K32.md)
- [`results/common_coupling_full/transfer_CTG_12_GATA@90_K32.json`](results/common_coupling_full/transfer_CTG_12_GATA@90_K32.json)
- [`results/common_coupling_full/transfer_CTG_12_GATA@90_K32.md`](results/common_coupling_full/transfer_CTG_12_GATA@90_K32.md)
- [`results/common_coupling_full/transfer_CTG_6_GATA@93_K32.json`](results/common_coupling_full/transfer_CTG_6_GATA@93_K32.json)
- [`results/common_coupling_full/transfer_CTG_6_GATA@93_K32.md`](results/common_coupling_full/transfer_CTG_6_GATA@93_K32.md)
- [`results/common_coupling_full/transfer_CTG_9_GATA@144_K32.json`](results/common_coupling_full/transfer_CTG_9_GATA@144_K32.json)
- [`results/common_coupling_full/transfer_CTG_9_GATA@144_K32.md`](results/common_coupling_full/transfer_CTG_9_GATA@144_K32.md)
- [`results/common_coupling_full/transfer_CTG_9_GATA@40_K32.json`](results/common_coupling_full/transfer_CTG_9_GATA@40_K32.json)
- [`results/common_coupling_full/transfer_CTG_9_GATA@40_K32.md`](results/common_coupling_full/transfer_CTG_9_GATA@40_K32.md)
- [`results/common_coupling_full/validation_ablation_K16.json`](results/common_coupling_full/validation_ablation_K16.json)
- [`results/common_coupling_full/validation_ablation_K16.md`](results/common_coupling_full/validation_ablation_K16.md)
- [`results/common_coupling_full/validation_ablation_K32.json`](results/common_coupling_full/validation_ablation_K32.json)
- [`results/common_coupling_full/validation_ablation_K32.md`](results/common_coupling_full/validation_ablation_K32.md)
- [`results/common_coupling_full/validation_appendix_fixed.json`](results/common_coupling_full/validation_appendix_fixed.json)
- [`results/common_coupling_full/validation_appendix_fixed.md`](results/common_coupling_full/validation_appendix_fixed.md)
- [`results/common_coupling_full/validation_guidance_K128.json`](results/common_coupling_full/validation_guidance_K128.json)
- [`results/common_coupling_full/validation_guidance_K128.md`](results/common_coupling_full/validation_guidance_K128.md)
- [`results/common_coupling_full/validation_guidance_K16.json`](results/common_coupling_full/validation_guidance_K16.json)
- [`results/common_coupling_full/validation_guidance_K16.md`](results/common_coupling_full/validation_guidance_K16.md)
- [`results/common_coupling_full/validation_guidance_K32.json`](results/common_coupling_full/validation_guidance_K32.json)
- [`results/common_coupling_full/validation_guidance_K32.md`](results/common_coupling_full/validation_guidance_K32.md)
- [`results/common_coupling_full/validation_policy_common_constant.json`](results/common_coupling_full/validation_policy_common_constant.json)
- [`results/common_coupling_full/validation_policy_common_constant.md`](results/common_coupling_full/validation_policy_common_constant.md)
- [`results/common_coupling_full/validation_policy_common_hand_written.json`](results/common_coupling_full/validation_policy_common_hand_written.json)
- [`results/common_coupling_full/validation_policy_common_hand_written.md`](results/common_coupling_full/validation_policy_common_hand_written.md)
- [`results/common_coupling_full/validation_policy_common_searched.json`](results/common_coupling_full/validation_policy_common_searched.json)
- [`results/common_coupling_full/validation_policy_common_searched.md`](results/common_coupling_full/validation_policy_common_searched.md)
- [`results/common_coupling_full/validation_policy_joint_constant.json`](results/common_coupling_full/validation_policy_joint_constant.json)
- [`results/common_coupling_full/validation_policy_joint_constant.md`](results/common_coupling_full/validation_policy_joint_constant.md)
- [`results/common_coupling_full/validation_policy_joint_hand_written.json`](results/common_coupling_full/validation_policy_joint_hand_written.json)
- [`results/common_coupling_full/validation_policy_joint_hand_written.md`](results/common_coupling_full/validation_policy_joint_hand_written.md)
- [`results/common_coupling_full/validation_policy_joint_searched.json`](results/common_coupling_full/validation_policy_joint_searched.json)
- [`results/common_coupling_full/validation_policy_joint_searched.md`](results/common_coupling_full/validation_policy_joint_searched.md)
- [`results/common_coupling_full/validation_policy_unguided.json`](results/common_coupling_full/validation_policy_unguided.json)
- [`results/common_coupling_full/validation_policy_unguided.md`](results/common_coupling_full/validation_policy_unguided.md)

### `results/peptide_common_coupling/native`

- [`results/peptide_common_coupling/native/holdout_lock.json`](results/peptide_common_coupling/native/holdout_lock.json)
- [`results/peptide_common_coupling/native/manifest.json`](results/peptide_common_coupling/native/manifest.json)
- [`results/peptide_common_coupling/native/native_comparison.pdf`](results/peptide_common_coupling/native/native_comparison.pdf)
- [`results/peptide_common_coupling/native/native_comparison.png`](results/peptide_common_coupling/native/native_comparison.png)
- [`results/peptide_common_coupling/native/progress.json`](results/peptide_common_coupling/native/progress.json)
- [`results/peptide_common_coupling/native/run.log`](results/peptide_common_coupling/native/run.log)
- [`results/peptide_common_coupling/native/summary.md`](results/peptide_common_coupling/native/summary.md)
- [`results/peptide_common_coupling/native/test_canonical_K100.json`](results/peptide_common_coupling/native/test_canonical_K100.json)
- [`results/peptide_common_coupling/native/test_canonical_K16.json`](results/peptide_common_coupling/native/test_canonical_K16.json)
- [`results/peptide_common_coupling/native/test_canonical_K32.json`](results/peptide_common_coupling/native/test_canonical_K32.json)
- [`results/peptide_common_coupling/native/test_transfer_adjacent_pair.json`](results/peptide_common_coupling/native/test_transfer_adjacent_pair.json)
- [`results/peptide_common_coupling/native/test_transfer_length10.json`](results/peptide_common_coupling/native/test_transfer_length10.json)
- [`results/peptide_common_coupling/native/test_transfer_length30.json`](results/peptide_common_coupling/native/test_transfer_length30.json)
- [`results/peptide_common_coupling/native/test_transfer_separated_pair.json`](results/peptide_common_coupling/native/test_transfer_separated_pair.json)
- [`results/peptide_common_coupling/native/test_transfer_shift_left.json`](results/peptide_common_coupling/native/test_transfer_shift_left.json)
- [`results/peptide_common_coupling/native/test_transfer_shift_right.json`](results/peptide_common_coupling/native/test_transfer_shift_right.json)
- [`results/peptide_common_coupling/native/validation_ablation_K100.json`](results/peptide_common_coupling/native/validation_ablation_K100.json)
- [`results/peptide_common_coupling/native/validation_ablation_K16.json`](results/peptide_common_coupling/native/validation_ablation_K16.json)
- [`results/peptide_common_coupling/native/validation_ablation_K32.json`](results/peptide_common_coupling/native/validation_ablation_K32.json)
- [`results/peptide_common_coupling/native/validation_gamma_K100.json`](results/peptide_common_coupling/native/validation_gamma_K100.json)
- [`results/peptide_common_coupling/native/validation_gamma_K16.json`](results/peptide_common_coupling/native/validation_gamma_K16.json)
- [`results/peptide_common_coupling/native/validation_gamma_K32.json`](results/peptide_common_coupling/native/validation_gamma_K32.json)
- [`results/peptide_common_coupling/native/validation_policy_common_constant.json`](results/peptide_common_coupling/native/validation_policy_common_constant.json)
- [`results/peptide_common_coupling/native/validation_policy_common_hand_written.json`](results/peptide_common_coupling/native/validation_policy_common_hand_written.json)
- [`results/peptide_common_coupling/native/validation_policy_common_searched.json`](results/peptide_common_coupling/native/validation_policy_common_searched.json)
- [`results/peptide_common_coupling/native/validation_policy_joint_constant.json`](results/peptide_common_coupling/native/validation_policy_joint_constant.json)
- [`results/peptide_common_coupling/native/validation_policy_joint_hand_written.json`](results/peptide_common_coupling/native/validation_policy_joint_hand_written.json)
- [`results/peptide_common_coupling/native/validation_policy_joint_searched.json`](results/peptide_common_coupling/native/validation_policy_joint_searched.json)
- [`results/peptide_common_coupling/native/validation_unguided_K100.json`](results/peptide_common_coupling/native/validation_unguided_K100.json)
- [`results/peptide_common_coupling/native/validation_unguided_K16.json`](results/peptide_common_coupling/native/validation_unguided_K16.json)
- [`results/peptide_common_coupling/native/validation_unguided_K32.json`](results/peptide_common_coupling/native/validation_unguided_K32.json)

### `results/peptide_common_coupling/properties`

- [`results/peptide_common_coupling/properties/empty_target_fix_migration.json`](results/peptide_common_coupling/properties/empty_target_fix_migration.json)
- [`results/peptide_common_coupling/properties/manifest.json`](results/peptide_common_coupling/properties/manifest.json)
- [`results/peptide_common_coupling/properties/manifest_before_empty_target_fix_1797669785196774388.json`](results/peptide_common_coupling/properties/manifest_before_empty_target_fix_1797669785196774388.json)
- [`results/peptide_common_coupling/properties/pareto_fractions.json`](results/peptide_common_coupling/properties/pareto_fractions.json)
- [`results/peptide_common_coupling/properties/pre_sampling_manifest_1797665727523470998.json`](results/peptide_common_coupling/properties/pre_sampling_manifest_1797665727523470998.json)
- [`results/peptide_common_coupling/properties/pre_sampling_manifest_1797665810334107831.json`](results/peptide_common_coupling/properties/pre_sampling_manifest_1797665810334107831.json)
- [`results/peptide_common_coupling/properties/pre_sampling_manifest_1797665891883855148.json`](results/peptide_common_coupling/properties/pre_sampling_manifest_1797665891883855148.json)
- [`results/peptide_common_coupling/properties/preflight.json`](results/peptide_common_coupling/properties/preflight.json)
- [`results/peptide_common_coupling/properties/progress.json`](results/peptide_common_coupling/properties/progress.json)
- [`results/peptide_common_coupling/properties/results.json`](results/peptide_common_coupling/properties/results.json)
- [`results/peptide_common_coupling/properties/run.log`](results/peptide_common_coupling/properties/run.log)
- [`results/peptide_common_coupling/properties/scorer_parity.json`](results/peptide_common_coupling/properties/scorer_parity.json)
- [`results/peptide_common_coupling/properties/summary.md`](results/peptide_common_coupling/properties/summary.md)
