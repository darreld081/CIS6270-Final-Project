# CIS 6270 Final Project — LLM-Programmed Joint Jumps for Discrete DNA Generation

Inference-time joint-jump sampling for masked Discrete Flow Matching (DFM) on 200-bp K562 regulatory DNA sequences.

## Repository Structure

```text
├── checkpoints/                 # Frozen Stage 1 base denoiser and FBD embedder
├── data/raw/                    # DNA-Diffusion DHS table (dhs.txt)
├── papers/                      # Project outline PDF
├── results/                     # Saved JSON logs, LLM prompts/rules, tables.tex, figures/
├── scripts/
│   ├── train_base.py                    # Validation-selected base DFM training
│   ├── run_baselines_and_ablation.py    # Pilot gamma sweep, baselines, 2x2 ablation
│   ├── run_policy_and_eval.py           # Equal-budget policy selection & final test eval
│   └── make_figures_and_tables.py       # Regenerate all paper figures & LaTeX tables
├── src/dfm/
│   ├── alphabet.py              # A/C/G/T/M vocabulary, revcomp, canonical keys
│   ├── data.py                  # K562 filtering, leak-free splits, manifest
│   ├── path.py                  # Linear mask path, masked CE loss, reveal schedule
│   ├── model.py                 # Dilated residual CNN denoiser (5 in, 4 out)
│   ├── module.py                # MaskedDFM PyTorch Lightning module
│   ├── sampler.py               # Unguided Euler DFM sampler
│   ├── motif.py                 # MotifSpec, hit rates, outside & spanning k-mer JSD
│   ├── guided_sampler.py        # Overwrite, clamp, 2x2 joint-jump sampler, exact kernels
│   ├── policies.py              # Sandboxed AST policies, constant/hand/searched/LLM loaders
│   ├── experiment.py            # Multi-seed runner, aggregation, bootstrap CIs
│   ├── metrics.py               # GC content, k-mer JSD, diversity, memorization
│   └── fbd.py                   # 4-cell-line CNN embedder, FBD, K562 probability
├── tests/                       # Stage 1 + Stage 2 unit, kernel, and policy tests
├── reproduce_experiments.ipynb  # Clean, token-free end-to-end reproduction notebook
├── colab_experiments.ipynb      # Executed Colab L4 experiment log
└── masked_dfm_unguided.ipynb    # Stage 1 exploratory notebook
```

## Setup

Python 3.11+ is required:

```bash
pip install -e ".[dev]"
```

## Running Tests

```bash
pytest -v
```

Covers vocabulary round-trips, leak-free canonical data splits, mask-path probabilities and masked cross-entropy, CNN shapes and logit centering, empirical mask survival ($\Pr(X_{k,i}=\mathtt{M}) = 1 - t_k$), exact 2-site and 3-site transition-kernel enumeration (Appendix A.2), $|B|=1$ rate preservation ($\rho=0$ fallback), irreversible mismatch fallback ($r=w=0$), overwrite invariance, sandboxed policy AST validation, and checkpoint smoke tests.

## Reproducing Experiments

### 1. Train Validation-Selected Base Denoisers (Multi-Seed)

Selects `best.ckpt` by validation masked cross-entropy on `chr2` (`val_loss`), keeping `chr1` strictly held out:

```bash
python scripts/train_base.py --seed 0 --epochs 200 --out-dir runs/base_seed0
python scripts/train_base.py --seed 1 --epochs 200 --out-dir runs/base_seed1
python scripts/train_base.py --seed 2 --epochs 200 --out-dir runs/base_seed2
```

### 2. Pilot $\gamma$ Sweep, Baselines, and 2×2 Timing-by-Value Ablation (Validation `chr2`)

```bash
# Sweep guidance strength gamma on chr2 (val)
python scripts/run_baselines_and_ablation.py --mode gamma_sweep \
    --checkpoint runs/base_seed0/best.ckpt --out-dir runs/val_gamma_sweep

# Establish baselines (unguided, overwrite, clamp, ind. guidance) + full 2x2 ablation on chr2
python scripts/run_baselines_and_ablation.py --mode baselines_and_ablation \
    --checkpoint runs/base_seed0/best.ckpt --gamma 5000 --num-samples 512 \
    --seeds 0 1 2 --out-dir runs/val_ablation
```

This also writes `llm_prompt_with_excerpts.txt` and `llm_prompt_no_excerpts.txt` for offline LLM candidate generation.

### 3. Equal-Budget Policy Selection (Validation `chr2`)

Compares constant, hand-written, simple searched, and offline LLM-proposed rules under equal validation budgets (`--budget 8`) and freezes `selected_policies.json`:

```bash
python scripts/run_policy_and_eval.py --mode select_policies \
    --checkpoint runs/base_seed0/best.ckpt --gamma 5000 --steps 128 \
    --num-samples 512 --seeds 0 1 2 --budget 8 \
    --llm-with-excerpts results/llm_policies/llm_with_excerpts.json \
    --llm-no-excerpts results/llm_policies/llm_no_excerpts.json \
    --out-dir runs/val_policy_selection
```

### 4. Frozen Final Evaluation (Test `chr1`, Second Budget $K$, Held-Out Motifs, Multi-Seed Denoisers)

The three validation-selected base denoiser checkpoints (`base_seed0/1/2/best.ckpt`) are hosted publicly on Hugging Face at [imperorrp/cis6270-dfm-checkpoints](https://huggingface.co/imperorrp/cis6270-dfm-checkpoints) (no token required for download; see `reproduce_experiments.ipynb`).

```bash
python scripts/run_policy_and_eval.py --mode evaluate_final \
    --checkpoints runs/base_seed0/best.ckpt runs/base_seed1/best.ckpt runs/base_seed2/best.ckpt \
    --selected-policies runs/val_policy_selection/selected_policies.json \
    --gamma 20000 --steps 32 --second-steps 16 --held-out-motifs \
    --num-samples 1024 --seeds 0 1 2 --out-dir runs/final_test_eval
```

### 5. Regenerate All Figures and LaTeX Tables (CPU, ~2 seconds)

```bash
python scripts/make_figures_and_tables.py --results-dir results
```

Writes `results/figures/fig{1..4}_*.{pdf,png}` and `results/tables.tex` directly from the saved JSON logs in `results/`.

## Feedback-Based LLM Policy Search

`scripts/search_llm_policies.py` adds an opt-in experiment while preserving the
default historical reproduction protocol. It supports rho-only policies and a
separate adaptive rho/gamma variant. It tests **one fixed rule** for
noninferiority on every contracted metric and improvement on one predeclared
metric, against every named comparator. Failure returns **no qualifying policy**;
it never substitutes an infeasible winner.

Start by copying and reviewing `configs/policy_contract.strict.json`. This strict
example includes all ten comparators and all 21 performance metrics, allows zero
degradation, and requires lower spanning 4-mer JSD. It may have no solution:
overwrite/clamp already achieve 100% hits, and unguided sampling has different
quality/diversity tradeoffs. Choose any scientifically justified noninferiority
margins and comparator scope **before** collecting new search results. Margins
are absolute metric units (e.g. a hit-rate margin of `0.01` is one percentage
point), and the allowed directions cannot be reversed. A partial metric contract
must explicitly set `require_all_metrics: false` and cannot support an all-metric
claim. The registry includes motif/half-motif hits; full, outside, and spanning
3/4/6-mer JSD; FBD; K562 probability; diversity; uniqueness; memorization;
validity; GC mean/spread errors relative to reference; and inference time.
Trajectory diagnostics and raw reference statistics are not additional quality
objectives.

```bash
mkdir -p runs
cp configs/policy_contract.strict.json runs/policy_contract.json
# Review runs/policy_contract.json before running the experiment.

python scripts/search_llm_policies.py --mode baselines \
    --contract runs/policy_contract.json --out-dir runs/llm_feedback \
    --checkpoints runs/pretrained/base_seed0/best.ckpt \
                  runs/pretrained/base_seed1/best.ckpt \
                  runs/pretrained/base_seed2/best.ckpt \
    --gamma 20000 --steps 32 --num-samples 512 --seeds 0 1 2 \
    --budget 8 --timing-repeats 3 --device cuda
```

This evaluates the fixed baselines/ablations and eight candidates per non-LLM
policy family on validation `chr2`, freezes the protocol, and exports
`round1/prompt.txt` plus `round1/request.json`. The prompt includes all comparator
metrics, definitions/ranges of `t,m1,m2,r`, gamma, step budget, the metric contract,
and a request for mostly-zero rules with selective weak coupling. Biological
context is labeled as a paraphrase and hypothesis, not a source quotation or
evidence that synchronization helps.

Provide the prompt to the actual LLM outside the script and save its JSON
response. Include the actual model identifier, `round`, `include_excerpts`, and
the exact `prompt_sha256` from `request.json`. The default budget requests **four
rules per round**. The script makes no API calls and does not fabricate model
responses. Each submitted invalid or duplicate expression still consumes a slot.
Names must be unique across rounds. Original response bytes, prompt/response
hashes, input/checkpoint hashes, rejected submissions, and measurements are saved.

```bash
python scripts/search_llm_policies.py --mode evaluate \
    --out-dir runs/llm_feedback --round 1 --response runs/llm_round1.json
# Send round2/prompt.txt and its request metadata to the LLM, then save revisions.
python scripts/search_llm_policies.py --mode evaluate \
    --out-dir runs/llm_feedback --round 2 --response runs/llm_round2.json
```

Round 1 evaluation exports round 2's prompt with expressions, all measured
metrics, signed differences from each comparator, and failed constraints. Round 2
selects from the full eight-submission budget and writes `selection.json` and
`selected_policies.json`. Empty `winners` means no rule qualified. These are
validation point-estimate screens, not statistical equivalence results.

For the no-excerpts condition, reuse the identical frozen baselines in a separate
directory; both conditions receive the same evaluation resources:

```bash
python scripts/search_llm_policies.py --mode prepare \
    --baseline-results runs/llm_feedback/baseline_results.json \
    --out-dir runs/llm_feedback_no_excerpts --no-include-excerpts
```

Every method saves per-seed sequences in compressed `.npz` archives. Runtime is
the median of repeated inference-only timings after one warmup, with GPU
synchronization; metric calculation, diagnostics, and file writes are excluded.
The default uses one metric-generation run plus one warmup and three timing runs
per seed, equally for every approach. Overwrite timings include generating its
starting sequences. Non-LLM family comparators are selected using the historical
hit-rate objective under the same eight-candidate budget; the fixed `ind_qb`
comparator always retains joint values with independent reveal timing.

If a policy qualifies, confirm it using new seeds and the frozen comparator
rules, without further selection:

```bash
python scripts/search_llm_policies.py --mode confirm \
    --out-dir runs/llm_feedback --confirmation-seeds 101 102 103 \
    --confirmation-steps 32 16 --confirmation-samples 1024 \
    --bootstrap-resamples 100000
```

Confirmation uses paired checkpoint/seed blocks and a crossed-factor bootstrap
over denoisers and shared seed IDs, preserving dependence from common sampling
seeds across methods and denoisers. It uses one-sided lower bounds with
Bonferroni adjustment across metrics, comparators,
and step budgets. At least two distinct denoisers and two sampling seeds are
needed for a qualifying report; more are preferable. Insufficient bootstrap tail
resolution also prevents a qualifying result. These are approximate bounds with
limited precision when few denoisers are used. Sequence rows from different
samplers are not treated as paired observations.

The existing `chr1` test has already been inspected, so its report is explicitly
exploratory and cannot set `fresh_confirmation_claim_supported`. To use new
reference data, add `--fresh-reference path/to/reference.npz`, containing an
integer `sequences` array of shape `(N, 200)` with IDs `0..3`. The script rejects
canonical duplicates and overlap with any existing K562 split. Establishing the
external data's provenance and that it was not used in development remains the
experimenter's responsibility. Protocols, responses, and confirmation artifacts
are not overwritten; use a new directory for a new experiment.

### Adaptive Guidance and Coupling

To search both reveal coupling and guidance strength, start a **new** baseline
experiment with `--policy-controls rho_gamma --gamma-max 250000`:

```bash
python scripts/search_llm_policies.py --mode baselines \
    --contract runs/policy_contract.json --out-dir runs/llm_adaptive \
    --checkpoints runs/pretrained/base_seed0/best.ckpt \
                  runs/pretrained/base_seed1/best.ckpt \
                  runs/pretrained/base_seed2/best.ckpt \
    --policy-controls rho_gamma --gamma 20000 --gamma-max 250000 \
    --steps 32 --num-samples 512 --seeds 0 1 2 \
    --budget 8 --timing-repeats 3 --device cuda
```

Each candidate now supplies `expr` for rho in `[0,1]` and `gamma_expr` for the
**actual guidance strength** in `[0,gamma_max]`, not a multiplier. Each expression
has the same 40-node sandbox limit (80 nodes total per two-output candidate).
Both expressions use the same current state:

| Input | Meaning |
|---|---|
| `t` | Current flow time in `[0,1]` |
| `m1`, `m2` | Remaining masked motif sites in each half |
| `r` | Product of target-base probabilities; zero if completion is infeasible |
| `q` | Geometric mean target-base probability over remaining masked motif sites |
| `p_min` | Minimum target-base probability over those sites |
| `entropy` | Mean categorical entropy over those sites, divided by `log(4)` |
| `w` | `nominal_gamma*r/(1+nominal_gamma*r)`, computed using the frozen nominal gamma |

`q`, `p_min`, and `entropy` are zero when `r=0`. The feature `w` deliberately uses
the nominal gamma, so evaluating `gamma_expr` does not create a circular
dependency. The actual value kernel uses
`gamma_expr*r/(1+gamma_expr*r)`. Features come from the existing denoiser output;
controllers add no model calls and cannot access the FBD classifier or reference
sequences during sampling. Eligible-state feature and gamma curves are saved
with diagnostics and included in validation prompts/feedback.

The response must declare `"policy_controls": "rho_gamma"` and include both
expressions for every candidate. An illustrative, **untested** candidate schema is:

```json
{"name": "selective_coupling", "expr": "0.1 if t > 0.7 else 0.0",
 "gamma_expr": "20000 * (0.5 + 1.5 * t)",
 "rationale": "Test whether later guidance preserves completion while changing context fit."}
```

The existing two-round `evaluate` and `confirm` commands are unchanged; the
frozen baseline artifact supplies the mode and cap. Pair fingerprints include
both expressions: equal rho with different gamma is a distinct proposal, while
duplicate pairs still consume proposal slots. Selected-policy files preserve
both expressions, mode, and cap. The original final-evaluation script also loads
these files, requiring `--gamma` to match their frozen nominal gamma; the new
confirmation workflow remains the path for testing the metric contract.

Constant, hand-written, and simple searched families receive the same two
outputs, eight inputs, expression limits, gamma cap, model-call budget, and
candidate count as LLM policies. Their candidate generators include guidance
constants, time schedules, and confidence-gated schedules. The fixed ablations
remain nominal-gamma anchors; they are not relabeled as adaptive competitors.
Changing controls or gamma bounds requires a new experiment directory and new
baseline measurements. Neither rho-only results nor the metric contract are
silently reused under different sampling controls.

State-dependent gamma changes the value kernel. Exact enumeration and
Monte Carlo tests check its normalization, per-site reveal/base marginals,
single-site rho fallback, irreversible-mismatch fallback, and full-trajectory
mask survival. A constant two-expression controller reproduces the fixed-gamma
sampler under the same seed. These checks establish sampler invariants, not a
performance improvement or the original fixed-guidance target distribution.

## Upstream Attributions

- **Denoising CNN architecture (`src/dfm/model.py`):** Adapted from `CNNModel` in [MOG-DFM](https://github.com/ynuozhang/MOG-DFM) (Chen et al., 2025), expanding `token_embedding` from 4 to 5 tokens to include the mask token while keeping 4 nucleotide output logits.
- **Dataset and chromosome splits (`src/dfm/data.py`):** Uses the 200-bp DHS subset and `chr1` (test) / `chr2` (val) split convention from [DNA-Diffusion](https://github.com/pinellolab/DNA-Diffusion) (DaSilva et al., 2026), adding canonical reverse-complement and exact-duplicate grouping to prevent cross-split leakage.
- **Fréchet Biological Distance (`src/dfm/fbd.py`):** Follows the FBD evaluation methodology from Dirichlet Flow Matching (Stark et al., 2024), computed using penultimate embeddings of a 4-cell-line DHS `CellTypeCNN` trained on the same `chr1`/`chr2`-held-out split.
