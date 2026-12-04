# CIS 6270 Final Project — LLM-Programmed Joint Jumps for Discrete DNA Generation

Inference-time joint-jump sampling for masked Discrete Flow Matching (DFM) on 200-bp K562 regulatory DNA sequences. The canonical task asks for two specified motifs separated by nine bases at a fixed location. An exact hit requires both motifs in the same generated sequence. The sampler uses one frozen denoiser call per step. The evaluation also measures 4-mer divergence outside and across the motif span, and diversity by normalized pairwise Hamming distance.

## Main result

The sampler can couple **when** motif positions are revealed and **which bases** are chosen together. On chromosome 2 at 32 denoiser calls, changing the constant timing parameter ρ from 0 to 0.86 moved exact motif hits from **52.7% to 49.7%** and Fréchet Biological Distance (FBD) from **0.331 to 0.215**. Higher hit rate and lower FBD are desirable. FBD measures distance in a cell-type classifier's embedding space. The equal-budget comparison found no consistent advantage for LLM-authored timing rules over constant or searched rules. [Validation candidates and raw metrics](results/val_policy_selection/policy_selection_full.json)

| Question | Evidence |
| --- | --- |
| How do timing and joint base selection contribute? | [32-step ablation](results/val_ablation_K32/baselines_and_ablation.md) and [16-step ablation](results/val_ablation_K16/baselines_and_ablation.md) |
| Do the selected rules transfer to held-out DNA? | [Chromosome 1 results by checkpoint and motif](results/final_test_eval/final_summary.md). Each checkpoint's mean and standard deviation summarize three generation seeds. The canonical task used three independently trained denoisers. Alternate placements and spacers used the first denoiser. |
| What did the follow-ups test? | [Learned timing and base selection](experiments/learned_timing/README.md) and [five exploratory DNA and peptide runs, with limitations](experiments/llm_joint_policy/exploratory/README.md) |
| How does frozen PepDFM use a partner residue on observed peptides? | [Peptide reference-pair benchmark, controls and saved reports](https://github.com/darreld081/CIS6270-Final-Project/tree/188664b5a284f0d9cc0ff78b3873ad71e4410214/experiments/pepDFM/tests). This study scores known residue pairs under corruption. |

## Repository Structure

```text
├── checkpoints/                 # Frozen Stage 1 base denoiser and FBD embedder
├── data/raw/                    # DNA-Diffusion DHS table (dhs.txt)
├── experiments/                 # Learned DNA policies and supplementary peptide studies
├── papers/                      # Project outline PDF
├── results/                     # Saved JSON logs, LLM prompts/rules, tables.tex, figures/
├── scripts/
│   ├── train_base.py                    # Validation-selected base DFM training
│   ├── run_baselines_and_ablation.py    # Pilot gamma sweep, baselines, 2x2 ablation
│   ├── run_policy_and_eval.py           # Equal-budget policy selection & final test eval
│   └── make_figures_and_tables.py       # Regenerate four DNA result figures and LaTeX tables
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

Run the commands from the repository root with Python 3.11 or newer. The shell examples use Bash. The recorded training environment used an NVIDIA L4 with mixed bfloat16 precision. Exact package versions and elapsed training time are in the [seed 0 run configuration](results/base_seed0/run_config.json).

```bash
pip install -e ".[dev]"
```

The repository includes the DNA-Diffusion DHS table at `data/raw/dhs.txt` and the frozen evaluation classifier at `checkpoints/fbd_classifier.pt`. Training and evaluation fetch the DHS table from upstream if the local copy is missing. Filtering for 200-base K562 sequences and grouping reverse complements yields 9,769 training sequences, 878 validation sequences (chr2) and 1,321 test sequences (chr1). The [data manifest](results/base_seed0/manifest.json) records the source URL, SHA-256 and filter counts.

## Running Tests

```bash
pytest -v
```

For a targeted check of the paper's probability path, training loss and joint transition kernel, run:

```bash
python -m pytest -q tests/test_path.py tests/test_guided_sampler.py
```

The [mask-path implementation](src/dfm/path.py) defines corruption, masked cross-entropy and the reveal probability. The [guided sampler](src/dfm/guided_sampler.py) implements the timing and value choices and enumerates the exact one-step kernel on small states. The [kernel tests](tests/test_guided_sampler.py) compare sampled transitions with enumeration, check marginal reveal rates, and exercise a frozen checkpoint. When only one motif position remains masked, the sampler sets ρ to zero to preserve its reveal rate.

## Reproducing Experiments

To inspect the recorded results on CPU, skip to step 5. To sample with the three trained models, run the checkpoint-download cell in the [Colab reproduction notebook](reproduce_experiments.ipynb) or run this command after setup, then start at step 2.

```bash
hf download imperorrp/cis6270-dfm-checkpoints --include 'base_seed*/best.ckpt' --local-dir runs
```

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

The 128-step pilot above supplies one input to the guidance-strength figure. The following commands reproduce the upper sweep and the two main ablations.

```bash
python scripts/run_baselines_and_ablation.py --mode gamma_sweep \
    --checkpoint runs/base_seed0/best.ckpt --gammas 20000 50000 100000 250000 \
    --out-dir runs/val_gamma_sweep_high

for k in 16 32; do
    python scripts/run_baselines_and_ablation.py --mode baselines_and_ablation \
        --checkpoint runs/base_seed0/best.ckpt --gamma 20000 --steps "$k" \
        --num-samples 512 --seeds 0 1 2 --out-dir "runs/val_ablation_K${k}"
done
```

The ablation writes prompts with and without sequence excerpts. The main study used offline GPT-6.2 proposals. The evaluation reads the saved candidates, validates their expressions, and applies each rule during sampling with a frozen denoiser. Replaying the comparison requires no LLM API key. [Saved policy inputs](results/llm_policies)

Pass these prompts into an LLM (for this paper, GPT-6.2 Astra), reasoning High, in a new session with any personalization disabled. Record the LLM output in `llm_with_excerpts.json` and `llm_no_excerpts.json` for the next step.

### 3. Equal-Budget Policy Selection (Validation `chr2`)

Compares constant, hand-written, simple searched, and offline LLM-proposed rules under equal validation budgets (`--budget 8`) and freezes `selected_policies.json`:

```bash
python scripts/run_policy_and_eval.py --mode select_policies \
    --checkpoint runs/base_seed0/best.ckpt --gamma 20000 --steps 32 \
    --num-samples 512 --seeds 0 1 2 --budget 8 \
    --llm-with-excerpts results/llm_policies/llm_with_excerpts.json \
    --llm-no-excerpts results/llm_policies/llm_no_excerpts.json \
    --out-dir runs/val_policy_selection
```

### 4. Frozen Final Evaluation on chr1

The three validation-selected base denoiser checkpoints (`base_seed0/1/2/best.ckpt`) are hosted publicly on Hugging Face at [imperorrp/cis6270-dfm-checkpoints](https://huggingface.co/imperorrp/cis6270-dfm-checkpoints).

```bash
python scripts/run_policy_and_eval.py --mode evaluate_final \
    --checkpoints runs/base_seed0/best.ckpt runs/base_seed1/best.ckpt runs/base_seed2/best.ckpt \
    --selected-policies runs/val_policy_selection/selected_policies.json \
    --gamma 20000 --steps 32 --second-steps 16 --held-out-motifs \
    --num-samples 1024 --seeds 0 1 2 --out-dir runs/final_test_eval
```

### 5. Regenerate the four DNA result figures and LaTeX tables

```bash
python scripts/make_figures_and_tables.py --results-dir results
```

Writes `results/figures/fig{1..4}_*.{pdf,png}` and `results/tables.tex` directly from the saved JSON logs in `results/`. To plot a fresh run after completing steps 2–4, substitute `--results-dir runs`.

## References

- **Denoising CNN architecture (`src/dfm/model.py`):** Adapted from `CNNModel` in [MOG-DFM](https://github.com/ynuozhang/MOG-DFM) (Chen et al., 2025), expanding `token_embedding` from 4 to 5 tokens to include the mask token while keeping 4 nucleotide output logits.
- **Dataset and chromosome splits (`src/dfm/data.py`):** Uses the 200-bp DHS subset and `chr1` (test) / `chr2` (val) split convention from [DNA-Diffusion](https://github.com/pinellolab/DNA-Diffusion) (DaSilva et al., 2026), adding canonical reverse-complement and exact-duplicate grouping to prevent cross-split leakage.
- **Fréchet Biological Distance (`src/dfm/fbd.py`):** Follows the FBD evaluation methodology from Dirichlet Flow Matching (Stark et al., 2024), computed using penultimate embeddings of a 4-cell-line DHS `CellTypeCNN` trained on the same `chr1`/`chr2`-held-out split.
