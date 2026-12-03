# Frozen PepDFM reference-pair evaluation

This benchmark scores pairs from the supplied peptide records with the original frozen checkpoint. In the conditional score, the evaluator supplies the other residue from the same reference record. The experiment compares the model's use of context on observed data. It reports aggregate scores.

## Design

- The training split supplies the residue-frequency baseline. The validation split selects calibration settings. The test peptides are checked for exact overlaps with both earlier splits.
- Sample adjacent pairs and pairs at least four positions apart. Use three noise times and two independent corruption draws on the same test peptides. Corruption uses PepDFM's uniform source and quadratic schedule at the interior positions. The two scored sites receive uniform source tokens.
- Compare uniform and training-frequency baselines with frozen independent scores and scores with the true partner residue supplied. Pair negative log likelihood is in nats and lower is better. Top-1 and top-5 describe residue prediction, and exact-pair top-1 requires both independent predictions to match.
- The follow-up selects the score temperature and the mixture weight with the frequency score on validation records. It evaluates those choices on two fresh corruption draws. Confidence intervals resample peptides and keep every measurement of a peptide together.

The published model was developed as the base generator for a peptide-binder design framework. [PepDFM paper](https://arxiv.org/abs/2505.07086)

## Results

The validation and test splits each contained 1,748 eligible peptides after the exact-duplicate checks. The first test scored 20,976 observed pairs across the six conditions and two corruption draws. The columns below show scores for the same pairs.

| Reference scoring method | Pair NLL ↓ | Residue top-1 |
| --- | ---: | ---: |
| Uniform over 20 residues | 5.9915 | 5.00% |
| Training residue frequencies | 5.8158 | 9.62% |
| Frozen PepDFM, both sites corrupted | 6.4881 | 7.74% |
| Frozen PepDFM, true partner supplied | 6.4858 | 7.86% |

With both sites corrupted, PepDFM reached 39.29% residue top-5 and 0.71% exact-pair top-1. The true-partner score reduced average pair NLL by 0.0023 nats, with a peptide-level paired 95% interval of 0.0012 to 0.0035. The mean reduction was 0.0055 for adjacent pairs. Separated pairs averaged a 0.0009 increase. [First test and panel results](reference_pair_report.json)

The validation-fitted score calibration was tested on fresh corruption draws of the same held-out peptides.

| Reference scoring method | Pair NLL ↓ |
| --- | ---: |
| Training residue frequencies | 5.8187 |
| Calibrated independent score with frequency baseline | 5.7912 |
| Calibrated conditional score with frequency baseline | 5.7904 |

The calibrated conditional score improved over the frequency baseline by 0.0283 nats per pair (paired 95% interval 0.0240 to 0.0328). Its gain over the calibrated independent score was 0.0008 nats. These measurements concern scores for observed residues. The partner-shown accuracy uses known reference context. [Validation settings and fresh test results](reference_calibration_report.json)

## Stronger reference baseline

The follow-up estimates residue frequencies by peptide length and pair frequencies by length and residue spacing. Counts come from training records, with one contribution per training peptide in each spacing category. Validation selects smoothing and the mixture with the frozen checkpoint scores. All methods below score the same 1,748 held-out peptides under two new corruption draws.

| Reference scoring method | Pair NLL ↓ |
| --- | ---: |
| Global training residue frequencies | 5.8161 |
| Length-aware training residue frequencies | 5.8009 |
| Previous calibrated score | 5.7881 |
| Length- and spacing-aware pair frequencies | 5.7778 |
| Calibrated PepDFM score with the stronger pair baseline | 5.7637 |

The combined score reduced NLL by 0.0244 nats per pair versus the previous calibrated score. The paired 95% interval was 0.0199 to 0.0289. Both corruption draws improved. The pair-frequency baseline also improved over the previous calibrated score on its own. [Matched reference results and validation settings](reference_background_report.json)

## Matched scorer and context comparison

The test challenges the scorer with the same two corrupted target sites in every arm. Two other sites start with changed tokens. Each arm restores one true residue from the reference. The nearby arm restores a residue adjacent to a target, and the distant arm restores a residue at least four positions from both targets. All other inputs and the denoiser time are shared.

The control uses a validation-calibrated score with a global residue-frequency baseline and distant context. Option 1 replaces the global baseline with a length- and spacing-aware pair baseline. Option 2 gives the control scorer nearby context. A fourth arm combines both changes. The same calibration settings apply to nearby and distant context within each scoring method. Counts come from training records. Validation chooses smoothing, temperature, and mixture weights.

The evaluation starts from the bundled training, validation, and test splits. The new panels use peptides of at least nine residues and exclude records within one substitution of an equal-length record in an earlier split. The test panels use fresh matched corruption draws of the already bundled test records. Pair NLL is the primary measure. Marginal residue top-1 and top-5 are secondary measures.

Validation used 1,549 peptides. The test panel had 1,535 peptides and 18,420 matched comparisons across the two corruption draws. The filtering removed 64 equal-length near duplicates from the test split.

| Held-out method | Pair NLL ↓ | Residue top-1 | Residue top-5 |
| --- | ---: | ---: | ---: |
| Control with distant context | 5.819472 | 9.88% | 37.24% |
| Option 1 with the stronger score and distant context | 5.793607 | 9.93% | 37.52% |
| Option 2 with the control score and nearby context | 5.819216 | 9.88% | 37.25% |
| Both changes | 5.793391 | 9.93% | 37.56% |

Option 1 reduced NLL by 0.02586 nats per pair versus the control (paired 95% interval 0.02035 to 0.03152). Option 2 reduced it by 0.00026. Adding nearby context to Option 1 reduced it by another 0.00022. The reference baseline and calibration account for nearly all the gain. Validation assigned zero weight to the frozen checkpoint score at noise times 0.60 and 0.85 for this forced-corruption task. [Matched results, calibration, and uncertainty](matched_reference_report.json)

The bundled evaluator references undefined variables at `epochs` and `epsilon` and selects `cuda:1`. The test harness loads the checkpoint with explicit times and supports CPU and Metal. The CPU smoke check verified equal observed context, forced target corruption, and one-substitution filtering. [Bundled evaluator](../MOG-DFM/PepDFM_test.py)

## Lowering Pair NLL on the matched reference records

The benchmark supplies a changed token at each of the two target positions. Given this rule, the replacement token and special tokens are outside the set of possible reference labels. Reproduce the old score on the same records and corruption draws, then condition that score on the allowed labels. This shows how much the score changes from using the benchmark's existing information.

The statistical comparison adds training-split position frequencies and the composition of the observed context. It also evaluates likelihood against a fixed bank of existing, equal-length training records, scored using the observed context. If the bank has no eligible record, the scorer uses its calibrated background. Validation chooses all mixtures and temperatures before the paired holdout comparison and two additional corruption draws on the same held-out peptides. Only aggregate reference scores are saved.

The neighbor-count comparison estimates how much the deliberately revealed residue changes the joint frequency of the observed target pair. Counts use the training split, with smoothing across lengths and across the side of the pair where the revealed residue appears. A separate comparison adds the fixed-record score only when the noisy context has a sufficiently large likelihood ratio against the independent background. Each comparison fits on validation seed 8860 and must gain at least 0.01 nats per pair with a positive paired interval on validation draws 8867 and 8868 before scoring the holdout.

The holdout audit repeats the comparison on peptides that differ from every equal-length training record at four or more positions. The audit uses the full benchmark's validation settings.

### Pair NLL results

Both columns use the same 1,535 held-out peptides. Each column reports 18,420 pair scores from two corruption draws across three noise times and two target distances. All scoring settings were chosen on validation.

| Reference scorer | Original corruptions | Fresh corruptions |
| --- | ---: | ---: |
| Previous matched score | 5.793391 | 5.794722 |
| Previous score conditioned on the allowed labels | 5.703007 | 5.703620 |
| Allowed labels, position and composition counts, and calibrated checkpoint score | 5.621847 | 5.615779 |
| Position and composition counts with the known neighbor | **5.607116** | **5.596108** |
| Known-neighbor score with the gated training-record comparison | 5.589194 | 5.578743 |

Conditioning on allowed labels accounts for 0.090384 of the reduction on the original draws. Position and composition statistics and the recalibrated checkpoint mix reduce the score by a further 0.081160 nats per pair (paired 95% interval 0.070780 to 0.091827). Validation selected zero weight for a constant training-record mixture at all three noise times. [Support and calibration report](reference_score_ceiling_report.json)

Using the known neighbor reduced the loss of the statistical scorer by 0.020890 nats per pair (paired 95% interval 0.015708 to 0.026176). The reduction was 0.018673 (0.013859 to 0.023777) among 1,509 peptides at least four substitutions away from every equal-length training record. [Neighbor report](reference_neighbor_counts_report.json), [similarity audit](reference_bank_gate_report.json)

The gated training-record comparison reduced loss by another 0.017922 on the full holdout (0.007800 to 0.028896). Its reduction on the stricter subset was 0.000342 (−0.005045 to 0.007474). The known-neighbor score reached 5.607996 on that subset, making it the stronger result for peptides farther from the training records. [Gated comparison and similarity audit](reference_bank_gate_report.json)

## Synthetic sampling A/B

The benchmark enumerates all 64 six-bit outcomes. It uses independent bits, correlated pairs, and three-bit interactions. A frozen conditional table supplies the same predictions to all arms. In the two correlated families, the predicted distribution perturbs the target's field and interaction strengths. The target probabilities are used to score the final generated frequencies by total variation distance.

Qwen2.5-0.5B-Instruct picked one policy per family from six alternatives using validation results. Each list of alternatives was shown in both orders to reduce label bias. The validation-score selector picked the lowest observed error from the same options. Both selectors were locked before scoring 36 held-out distributions. Every arm used eight reveal steps and 1,179,648 draws over four seed blocks. The table includes Qwen's model loading and six policy-selection calls in its time. The shared validation and prediction-table setup are outside the sampling timers.

| Sampler | Mean TV ↓ | Valid completion | Mean distinct valid per 8,192 draws | Sampling and policy setup (s) |
| --- | ---: | ---: | ---: | ---: |
| Independent timing and values | 0.08263 | 100% | 63.81 | 0.675 |
| Shared timing only | 0.13461 | 100% | 64.00 | 0.729 |
| Always use joint values | **0.06846** | 100% | 62.17 | 0.914 |
| Pick the best validation score | 0.06888 | 100% | 63.24 | 0.776 |
| Let Qwen pick from validation | 0.06947 | 100% | 62.92 | 4.411 |

Fixed joint values reduced TV versus independent sampling by 0.01418 (paired 95% interval 0.00146 to 0.02604). Qwen reduced TV versus independent sampling by 0.01317 (0.00207 to 0.02287). The TV reduction from fixed joint values to Qwen was −0.00101 (−0.00531 to 0.00352). The table supplies joint probabilities directly, and the result applies to the six-bit benchmark. [Synthetic A/B report](symbol_sampling_ab_report.json)

The existing PepDFM reports score reference pairs. The local checkout contained reference datasets and checkpoints, with zero saved generated PepDFM batches for a completion, diversity, or timing comparison.

## Native PepDFM denoising

This test runs the original checkpoint on the official held-out split with its stored padded input widths. It calls the bundled uniform-source probability path with the quadratic scheduler and scores residue positions. Two seeded draws cover the training-time distribution and three fixed times. The report includes raw top-1, top-5, residue NLL, and the bundled generalized KL objective on the reference residues.

The copy-only control uses the noisy input token as its prediction. The probabilistic control combines the training-split residue frequencies with the known observation channel. The report also checks accuracy and NLL when both the checkpoint and the frequency control are told that the observed token changed. In this check, both scores exclude that observed token from the set of possible answers. The stricter holdout audit excludes same-length records within one substitution of the training or validation split.

| Time setting | PepDFM top-1 on all residues | Copy-only top-1 | PepDFM top-1 on changed residues | PepDFM top-5 on changed residues |
| --- | ---: | ---: | ---: | ---: |
| Drawn as in training | 38.63% | 36.41% | 6.79% | 36.55% |
| 0.35 | 17.73% | 15.86% | 6.55% | 36.29% |
| 0.60 | 40.19% | 38.60% | 3.87% | 36.08% |
| 0.85 | 73.99% | 73.32% | 2.98% | 37.24% |

The two draws score 99,306 residue positions per time setting on 1,748 held-out peptides. With times drawn as in training, the raw checkpoint assigns a residue NLL of 2.2077 overall and 3.0804 on changed residues. When the observed token is known to be wrong, PepDFM reaches 11.83% top-1 and 2.8117 NLL. The frequency baseline reaches 10.04% and 2.8668. The loss reduction is 0.0550 nats per residue (paired 95% interval 0.0512 to 0.0588). It remains 0.0557 among the 1,661 peptides in the stricter subset.

The four-thread CPU run takes 24.24 to 27.14 seconds of model forward time per setting for 3,496 reference passes. These numbers describe reference denoising under the bundled corruption path. [Native denoising results and paired intervals](native_denoising_report.json)

## Online Qwen learning on six-bit strings

The experiment updates Qwen2.5-0.5B-Instruct's two action logits through a rank-two LoRA adapter with 1,796 trainable parameters. The fixed prompts describe the reveal step, block size, predicted dependence, and whether the block completes the string. The base model and synthetic distribution table stay frozen. Each round supplies feedback from new synthetic distributions using the current policy's state probabilities. Both reveal actions use the same state, reveal timing, and continuation. Validation selects the checkpoint before holdout evaluation.

The first experiment favors the action whose final outcomes have lower conditional total variation from the target. The follow-up weights each action by its effect on the end-to-end total variation of the whole sampler. Its training and evaluation distributions use fresh seeds. The columns below each track their own fixed holdout.

| Qwen checkpoint | Local feedback TV, 54 test distributions | Local decision regret | End-to-end feedback TV, 72 test distributions |
| --- | ---: | ---: | ---: |
| Before training | 0.053872 | 0.019289 | 0.054494 |
| Round 1 | 0.059858 | 0.000319 | 0.054700 |
| Round 2 | 0.059890 | 0.000275 | 0.054347 |
| Round 3 | 0.059921 | 0.000256 | 0.054166 |
| Round 4 | 0.059948 | 0.000225 | 0.054502 |

Local decision regret measures the extra conditional error from the chosen action relative to the better of the two paired actions, averaged over held-out decisions. Local training raised the mean joint-action probability across the 32 descriptions from 59.2% to 97.3%. The end-to-end error increased by 0.006076 from round zero to round four (paired 95% interval 0.001581 to 0.010322). An actual-draw replay showed the same direction, from 0.062386 to 0.068629 TV. Validation selected the starting adapter. [Local feedback report and checkpoints](symbol_online_learning_report.json)

With feedback on the whole sampler, validation selected Qwen round two. Its exact TV gain over starting Qwen was 0.000147 (paired 95% interval −0.000112 to 0.000400). Sampled TV moved from 0.064140 to 0.064105. The table learned from end-to-end feedback had the lowest validated-method score on that holdout, 0.052933 exact and 0.062598 sampled TV. The fixed joint rule scored 0.057534, and the validation-selected constant mixture scored 0.055039. [End-to-end feedback report and checkpoints](symbol_online_end_to_end_report.json)

### Longer training with rescaled Qwen features

Both Qwen arms resume the same validation-selected adapter from the end-to-end experiment. They receive 160 additional updates on 3,840 fresh synthetic distributions using the same exact distribution feedback. One arm continues the rank-two adapter directly. The second centers and rescales the frozen hidden features of the 32 state descriptions, then learns a correction to Qwen's two action logits. The correction folds back into the output projection and starts at the same predictions as the resumed adapter. A lookup table also continues its training on the same batches.

Selectors use an independent validation set. Two new holdouts each contain 108 distributions and use the same eight reveal steps for every policy. Exact TV is the primary metric. Sampled TV uses two seeded draws of 8,192 sequences per distribution.

| Validation-selected method | Exact TV ↓ | Sampled TV ↓ |
| --- | ---: | ---: |
| Fixed joint sampling | 0.059780 | 0.069068 |
| Frozen Qwen | 0.055587 | 0.065157 |
| Previous Qwen adapter | 0.055526 | 0.064981 |
| Continue the original adapter, round 7 | 0.054363 | 0.063854 |
| Rescale Qwen features and continue training, round 10 | **0.053758** | 0.063439 |
| Continue the learned lookup table, round 4 | 0.053772 | **0.063421** |

Rescaling reduced the mean absolute cosine similarity between feature rows from 0.992 to 0.196. The raw and rescaled readouts used learning rates of 0.004 and 0.025 respectively. The rescaled readout cut exact TV versus the previous Qwen adapter by 0.001768 (paired 95% interval 0.001130 to 0.002396), with a reduction in both holdouts. Sampled TV fell by 0.001542 (0.000870 to 0.002202). It also reduced exact TV versus the longer raw-adapter run by 0.000605 (0.000212 to 0.000992). The exact TV difference between the rescaled Qwen readout and the continued lookup table was 0.000015 in Qwen's favor (−0.000172 to 0.000200). [Longer training results and saved checkpoints](symbol_normalized_training_report.json)

## Joint calibration and two-step sampling

The six-bit benchmark provides a complete predicted probability table and a separate target table. Comparing to both measures how closely the sampler follows its predictor and how close the resulting samples come to their target. This follows the distinction between prediction and transition errors in recent sampler-centric evaluation. [Tang et al., 2026](https://arxiv.org/abs/2602.19619)

### Calibrating the joint probabilities

The correction learns how to adjust the strength of the predicted interactions in the fixed table. The candidates include a temperature, separate scales by interaction order, magnitude-dependent scales, and averages over plausible tables. The best correction trained on 512 sampled outcomes for each of 2,304 toy distributions. All candidate and mixture selections used 384 separate validation distributions. The matched holdout contains two independently seeded panels of 192 cases. Each stress panel contains 144 cases.

| Holdout | Trained Qwen TV ↓ | Trained lookup TV ↓ | Calibrated joint TV ↓ | Reduction vs. lookup |
| --- | ---: | ---: | ---: | ---: |
| Matched | 0.052350 | 0.052232 | **0.045858** | 12.2% |
| Overlapping dependencies | 0.098845 | 0.099011 | **0.081006** | 18.2% |
| Shifted interaction strengths | 0.071059 | 0.070810 | **0.054316** | 23.3% |

The matched improvement over the lookup was 0.006374 TV (paired 95% interval 0.004798 to 0.007942). Sampled TV on 192 matched cases fell from 0.060817 with Qwen to 0.054823 with calibrated joint draws (paired gain 0.005994, interval 0.003827 to 0.008211). Forward KL also fell from 0.016457 to 0.012798, and average pair-marginal TV fell from 0.017192 to 0.016083. The best correction trained on exact training probabilities scored 0.045917, within 0.000060 of the sample-trained correction. [Calibration report](symbol_joint_calibration_report.json)

The old Qwen rule applied to the calibrated table scored 0.051470 on the matched holdout. A separate run retrained the Qwen and lookup rules on calibrated tables under the whole-sampler objective. On its fresh 384-case holdout, always drawing jointly scored 0.044264, retrained Qwen 0.044278, and the retrained lookup 0.044265. The paired intervals for both learned rules included zero gain, and validation selected the always-joint rule. [Retrained gate report and checkpoint](symbol_calibrated_gate_report.json)

### What fits in two, four, or eight updates

The reveal-order comparison uses Bernoulli masks, fixed-size random masks, and dependency-based masks. Planning can minimize the immediate conditional KL or forecast the next update's cost as well. An optional final Gibbs refresh replaces one reveal step. These are six-bit tests of dependency-aware ordering and revision. [Ringel, Ali, and Romano, 2026](https://arxiv.org/abs/2604.02560) · [Wang et al., 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d877ea0dd78bdbe54830670618c1de09-Abstract-Conference.html)

| Updates | Bernoulli masks, independent values TV ↓ | Best validation-selected plan excluding full joint draws at every step | Plan TV ↓ |
| ---: | ---: | --- | ---: |
| 2 | 0.210004 | One reveal and one three-bit refresh | 0.077016 |
| 4 | 0.120686 | Greedy dependency order with independent draws | 0.045858 |
| 8 | 0.072623 | Fixed-size random order with independent draws | 0.045858 |

Four dependency-aware updates with independent values recovered the calibrated predictor on the matched cases. On overlapping cases the four-update lookahead plan scored 0.092127 versus 0.081006 for full joint values. [Reveal budget report](symbol_reveal_budget_report.json)

For a two-step approximation, draw disjoint pairs that maximize conditional mutual information and draw the remaining bits independently. The validation-selected pair schedule matched the calibrated joint distribution on both matched panels and on 192 fresh confirmation cases. On overlapping structures, its shortcut raised TV from 0.081006 to 0.159987. This tests a limited pair factorization in the spirit of approximate joint sampling. The experiment has access to full 64-outcome tables for planning. [Bansal and Sanghavi, 2026](https://arxiv.org/abs/2509.22738) · [Pair-block report](symbol_pair_blocks_report.json)

### Selective three-bit draws

The final two-step plan forecasts whether independent pairs would distort a block and uses its full conditional when needed. The plan minimizes the expected number of three-bit draws. On three new 192-case panels, it reproduced the calibrated predictor to numerical precision. Each step commits three bits, with either independent groups of up to two bits or one full three-bit draw.

| Fresh holdout | Pairs only TV ↓ | Pairs with selective triples TV ↓ | Mean full three-bit draws per sample |
| --- | ---: | ---: | ---: |
| Matched | 0.043397 | 0.043397 | 0 |
| Overlapping dependencies | 0.168708 | **0.086398** | 1 |
| Shifted interaction strengths | 0.052794 | 0.052794 | 0 |

Using full joint values at both steps requires two three-bit draws and gives the same exact TV as the selective plan. On the fresh overlap cases, the selective plan reduced TV by 0.082310 versus pairs alone (paired 95% interval 0.074643 to 0.090330). Actual sampled TV fell from 0.165055 to 0.089373 on the 64 replayed overlap cases, with one observed three-bit draw per word. A looser allowed local TV of 0.02 used 0.7865 three-bit draws on average and scored 0.086579. These counts measure the toy update structure. [Selective-width report](symbol_adaptive_width_report.json)

### MOG-DFM solver comparison on the same TV metric

The comparison uses the same 576 six-bit cases as the selective-width report. The bundled discrete Euler solver uses a uniform binary source, the quadratic scheduler, and the original endpoint of 0.999. Its 100-update run reproduces the original script's step size. The shorter runs use the same discretization rule. Both methods use the same toy predictor. The calibrated curve gives the Euler solver the same correction as the adaptive sampler. The plot reports exact TV from the target by propagating each sampler's probabilities over the 64 possible outputs. Nine seeded runs of the bundled solver check the enumerated results against sampled outputs.

| Holdout | MOG-DFM raw, 100 updates | MOG-DFM calibrated, 2 updates | MOG-DFM calibrated, 100 updates | Adaptive calibrated, 2 updates |
| --- | ---: | ---: | ---: | ---: |
| Matched | 0.053847 | 0.332311 | 0.051447 | **0.043397** |
| Overlapping dependencies | 0.109251 | 0.545245 | 0.093303 | **0.086398** |
| Shifted interaction strengths | 0.071701 | 0.331855 | 0.060298 | **0.052794** |

The figure's budget counts sampling updates. The Euler solver queries one-bit marginals and the adaptive sampler uses joint block probabilities from the six-bit table. [Common-metric plot](mogdfm_toy_comparison.png) · [Scores and paired intervals](mogdfm_toy_comparison_report.json)

#### Fréchet-style feature distance

The toy comparison applies the same Gaussian mean-and-covariance distance used by the project's FBD implementation. Its feature map contains 41 fixed signed products for individual bits, pairs, and triples, scaled so every feature vector has unit norm. The moments are calculated from the same enumerated six-bit probabilities used for TV. [Project FBD definition](../../../src/dfm/fbd.py) · [Fréchet comparison plot](mogdfm_toy_frechet_comparison.png)

| Holdout | MOG-DFM raw, 100 updates | MOG-DFM calibrated, 100 updates | Adaptive calibrated, 2 updates |
| --- | ---: | ---: | ---: |
| Matched | 0.007118 | 0.006378 | **0.004962** |
| Overlapping dependencies | 0.022009 | 0.016190 | **0.013703** |
| Shifted interaction strengths | 0.012506 | 0.008631 | **0.007207** |

All three paired intervals for the squared Fréchet improvement over the calibrated MOG-DFM control exclude zero. On the matched cases, Hamming-kernel MMD squared fell from 0.000601 to 0.000559 and forward KL fell from 0.014267 to 0.011413. The same comparison runner computes all of these metrics. [Scores and paired intervals](mogdfm_toy_comparison_report.json)

## Run

The tested environment uses the project's PyTorch interpreter with the Arrow reader and the original CNN module's import dependencies installed locally. From the project root, use the following commands. All evaluation commands also support `--device cpu`.

```bash
pep_tests="$PWD/experiments/pepDFM/tests"
mkdir -p "$pep_tests/.tmp"
export TMPDIR="$pep_tests/.tmp"
export PYTHONDONTWRITEBYTECODE=1
python -m pip install --no-cache-dir --no-compile --only-binary=:all: --target "$pep_tests/.deps" \
  'pyarrow==26.0.1' 'transformers==5.25.0' 'fair-esm==2.0.0'
export PYTHONPATH="$pep_tests/.deps"
export HF_HUB_OFFLINE=1
export HF_HOME="$pep_tests/.tmp/hf"
python "$pep_tests/evaluate_reference_pairs.py" --device mps
python "$pep_tests/check_reference_calibration.py" --device mps
python "$pep_tests/check_reference_background.py" --device mps
python "$pep_tests/matched_reference_context.py" --device mps
python "$pep_tests/check_reference_score_ceiling.py" --device mps
python "$pep_tests/check_reference_neighbor_counts.py"
python "$pep_tests/check_reference_bank_gate.py"
python "$pep_tests/evaluate_native_denoising.py" --device cpu
```

Each report records the source, checkpoint, and dataset digests. The runner verifies those digests after scoring.

With the same offline CPU environment and `QWEN_MODEL_DIR` set to the local Qwen snapshot, replay the six-bit test with this command.

```bash
python "$pep_tests/compare_symbol_sampling.py" --model-dir "$QWEN_MODEL_DIR"
python "$pep_tests/train_symbol_sampler_online.py" --model-dir "$QWEN_MODEL_DIR"
python "$pep_tests/train_symbol_sampler_end_to_end.py" --model-dir "$QWEN_MODEL_DIR"
python "$pep_tests/train_symbol_sampler_normalized.py" --model-dir "$QWEN_MODEL_DIR"
```

The joint-calibration tests use NumPy, SciPy, and PyTorch. Run them after the longer training report is available. The budget, pair, and selective-width runs read the frozen fitted correction from the calibration report.

```bash
python "$pep_tests/calibrate_symbol_joint.py"
python "$pep_tests/evaluate_symbol_reveal_budgets.py"
python "$pep_tests/train_calibrated_symbol_gate.py" --model-dir "$QWEN_MODEL_DIR"
python "$pep_tests/evaluate_symbol_pair_blocks.py"
python "$pep_tests/evaluate_symbol_adaptive_width.py"
python "$pep_tests/evaluate_mogdfm_toy_comparison.py"
```
