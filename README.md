# CIS 6270 Final Project — LLM-Programmed Joint Jumps for Discrete DNA Generation

Inference-time joint-jump sampling for masked Discrete Flow Matching (DFM) on 200-bp K562 regulatory DNA sequences.

## Repository Structure

```text
├── checkpoints/                 # Frozen Stage 1 base denoiser and FBD embedder
├── data/raw/                    # DNA-Diffusion DHS table (dhs.txt)
├── papers/                      # Project outline PDF
├── scripts/
│   └── train_base.py            # Validation-selected base DFM training script
├── src/dfm/
│   ├── alphabet.py              # A/C/G/T/M vocabulary, revcomp, canonical keys
│   ├── data.py                  # K562 filtering, leak-free splits, manifest
│   ├── path.py                  # Linear mask path, masked CE loss, reveal schedule
│   ├── model.py                 # Dilated residual CNN denoiser (5 in, 4 out)
│   ├── module.py                # MaskedDFM PyTorch Lightning module
│   ├── sampler.py               # Unguided Euler DFM sampler
│   ├── metrics.py               # GC content, k-mer JSD, diversity, memorization
│   └── fbd.py                   # 4-cell-line CNN embedder & Fréchet Biological Distance
├── tests/                       # Stage 1 unit and correctness tests
└── masked_dfm_unguided.ipynb    # Stage 1 exploratory notebook
```

## Setup

Python 3.11+ is required. Using `uv` or `pip`:

```bash
pip install -e ".[dev]"
```

## Running Tests

```bash
pytest -v
```

The test suite verifies vocabulary round-trips, zero canonical reverse-complement leakage across `train`/`val`/`test`, mask-path marginal probabilities and masked cross-entropy, model shapes and logit centering, empirical mask-survival consistency ($\Pr(X_{k,i} = \mathtt{M}) = 1 - t_k$), metrics, and loading of the committed checkpoints.

## Training a Base Denoiser (Validation-Selected)

The training script selects the best checkpoint by validation masked cross-entropy on `chr2` (`val_loss`), keeps `chr1` strictly held out for final test evaluation, and writes `manifest.json` and `run_config.json` alongside `best.ckpt`:

```bash
python scripts/train_base.py --seed 0 --epochs 200 --out-dir runs/base_seed0
```

For multi-seed denoiser confirmation, repeat with `--seed 1`, `--seed 2`, etc.

## Upstream Attributions

- **Denoising CNN architecture (`src/dfm/model.py`):** Adapted from `CNNModel` in [MOG-DFM](https://github.com/ynuozhang/MOG-DFM) (Chen et al., 2025), expanding `token_embedding` from 4 to 5 tokens to include the mask token while keeping 4 nucleotide output logits.
- **Dataset and chromosome splits (`src/dfm/data.py`):** Uses the 200-bp DHS subset and `chr1` (test) / `chr2` (val) split convention from [DNA-Diffusion](https://github.com/pinellolab/DNA-Diffusion) (DaSilva et al., 2026), adding canonical reverse-complement and exact-duplicate grouping to prevent cross-split leakage.
- **Fréchet Biological Distance (`src/dfm/fbd.py`):** Follows the FBD evaluation methodology from Dirichlet Flow Matching (Stark et al., 2024), computed using penultimate embeddings of a 4-cell-line DHS `CellTypeCNN` trained on the same `chr1`/`chr2`-held-out split.
