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
    --llm-with-excerpts runs/llm_with_excerpts.json \
    --llm-no-excerpts runs/llm_no_excerpts.json \
    --out-dir runs/val_policy_selection
```

### 4. Frozen Final Evaluation (Test `chr1`, Second Budget $K$, Held-Out Motifs, Multi-Seed Denoisers)

The three validation-selected base denoiser checkpoints (`base_seed0/1/2/best.ckpt`) are hosted publicly on Hugging Face at [imperorrp/cis6270-dfm-checkpoints](https://huggingface.co/imperorrp/cis6270-dfm-checkpoints) (no token required for download; see `reproduce_experiments.ipynb`).

```bash
python scripts/run_policy_and_eval.py --mode evaluate_final \
    --checkpoints runs/base_seed0/best.ckpt runs/base_seed1/best.ckpt runs/base_seed2/best.ckpt \
    --selected-policies results/val_policy_selection/selected_policies.json \
    --gamma 20000 --steps 32 --second-steps 16 --held-out-motifs \
    --num-samples 1024 --seeds 0 1 2 --out-dir runs/final_test_eval
```

### 5. Regenerate All Figures and LaTeX Tables (CPU, ~2 seconds)

```bash
python scripts/make_figures_and_tables.py --results-dir results
```

Writes `results/figures/fig{1..4}_*.{pdf,png}` and `results/tables.tex` directly from the saved JSON logs in `results/`.

## Upstream Attributions

- **Denoising CNN architecture (`src/dfm/model.py`):** Adapted from `CNNModel` in [MOG-DFM](https://github.com/ynuozhang/MOG-DFM) (Chen et al., 2025), expanding `token_embedding` from 4 to 5 tokens to include the mask token while keeping 4 nucleotide output logits.
- **Dataset and chromosome splits (`src/dfm/data.py`):** Uses the 200-bp DHS subset and `chr1` (test) / `chr2` (val) split convention from [DNA-Diffusion](https://github.com/pinellolab/DNA-Diffusion) (DaSilva et al., 2026), adding canonical reverse-complement and exact-duplicate grouping to prevent cross-split leakage.
- **Fréchet Biological Distance (`src/dfm/fbd.py`):** Follows the FBD evaluation methodology from Dirichlet Flow Matching (Stark et al., 2024), computed using penultimate embeddings of a 4-cell-line DHS `CellTypeCNN` trained on the same `chr1`/`chr2`-held-out split.
