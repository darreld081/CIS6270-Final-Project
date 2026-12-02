# Learned reveal timing

The [advanced timing and value study](advanced_protocol.md) extends the original Qwen timing experiment below with matched-probability joint letter choices, numerical and Qwen policies learned from replays, and a fixed comparison across all three denoisers.

The [prospective generalization check](generalization_protocol.md) fits one small value policy on two checkpoints and locks it before comparison with the Qwen and fixed-guidance controls on the third checkpoint and alternate placements.

The [correction and quality-aware follow-up](advanced_protocol.md#correction-and-quality-holdout-results) tests a bounded retry and a quality-aware steering fit at the same 16-call budget.

The [learned reveal-count study](path_count_protocol.md) gives the sampler a group-size decision at each step and fits those decisions from complete paired rollouts.

The [occasional joint-group study](joint_burst_protocol.md) tests a per-step coin for revealing three or four motif letters together.

The [adaptive repair study](adaptive_repair_protocol.md) compares learned retries and reopening earlier motif mismatches within the 16-call budget.

This experiment fine-tunes a local [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) adapter using paired decisions from the existing K562 sampler. It uses the validation-selected `base_seed0` checkpoint and the project's original joint letter-choice mode. The timing comparison uses the existing 16-step budget.

## Results at a glance

**Qwen's learned letter choices improved motif hits while meeting the sequence-quality limits on the canonical K562 setup.** The strongest evidence favors using them with independent reveal timing. For a single guided policy that meets the limits across all three tested layouts, use fixed 1.15× guidance.

| What we did | What we learned |
| --- | --- |
| Audited the three denoisers on held-out masked bases | Masked-base top-1 accuracy was about 33% against 25.5% for a baseline using base frequencies at each position. The sampling comparisons used frozen denoisers. |
| Varied reveal timing and letter choice separately | Choosing letters jointly helped under independent timing. Shared timing with independently chosen letters had the lowest hit rate in the 32-step ablation. |
| Fine-tuned Qwen on paired rollouts and tested timing across three denoisers | The first timing policy changed hit rate by −0.39, −0.59, and +0.13 percentage points. All three intervals spanned zero. |
| Expanded Qwen to learn letter choice and timing, then tested confidence-ranked timing | Qwen letter choice improved hit rate. Learned confidence ranking added 0.91 points over its matched value-only policy, with a paired 95% interval of −0.26 to +2.08 points, and exceeded the spanning-divergence limit. |
| Fit a three-phase letter-choice policy on two denoisers and locked it before testing on the third | The hit-rate gain transferred to all three tested layouts. Spanning divergence exceeded the limit in all three. |

### Original validation ablation at 32 steps

Timing determines when a masked position gets filled. Letter choice determines which base is written. Every entry is an absolute exact motif hit rate. [Validation ablation](../../results/val_ablation_K32/baselines_and_ablation.md)

| Letter-choice method | Independent reveal timing | Shared reveal timing |
| --- | ---: | ---: |
| Independent letter choices | 48.0% | **5.7%** |
| Joint letter choices | **52.7%** | 48.2% |

The **5.7%** entry used a fixed shared-timing rule. The LLM results appear in the next table.

### Qwen comparison at 16 steps

All rows use the same held-out comparison over three denoisers, with 2,304 generated sequences per policy. Changes are relative to the original guided sampler in this table. FBD measures global sequence distribution distance. Spanning divergence measures the shift in short sequence patterns around the motif. Lower is better for both. [Full locked comparison](advanced_protocol.md#locked-end-to-end-comparison)

| Policy | Motif hit rate | Change | FBD ↓ | Spanning 4-mer divergence ↓ | Passes quality limits |
| --- | ---: | ---: | ---: | ---: | --- |
| Original guided sampler | 55.03% | — | 0.3751 | 0.04560 | Yes |
| Fixed 1.15× guidance | 58.16% | +3.13 pp | 0.3845 | 0.04934 | Yes |
| Learned Qwen timing only | 54.60% | −0.43 pp | 0.3712 | 0.04528 | Yes |
| Learned Qwen letter choice only | **59.24%** | **+4.21 pp** | 0.3825 | 0.05013 | Yes |
| Learned Qwen letter choice and timing | 58.85% | +3.82 pp | 0.3764 | 0.04968 | Yes |

### Latest locked generalization test at 16 steps

The new three-phase policy was fitted on denoisers 0 and 1, then tested on denoiser 2 using 20 fresh generation seeds and 5,120 sequences per policy across the three layouts. All five policies in this table use independent timing. Each cell shows the exact hit rate and whether the policy passed the quality limits for that layout. [Full generalization report](generalization_protocol.md#locked-holdout-results)

| Letter-choice policy | Canonical | Shifted placement | Shorter spacer |
| --- | ---: | ---: | ---: |
| Original guided sampler | 52.29%, pass | 55.34%, pass | 52.41%, pass |
| Fixed 1.15× guidance | 55.57%, pass | 58.79%, pass | 55.79%, pass |
| Fixed early 1.35× guidance | 58.25%, fail | 60.61%, pass | 57.88%, fail |
| Learned Qwen letter choice | **56.93%, pass** | 58.79%, pass | 56.90%, fail |
| New three-phase policy | **61.18%**, fail | **61.33%**, fail | **60.48%**, fail |

The three-phase policy beat Qwen by 4.25, 2.54, and 3.58 percentage points across the three layouts, respectively. Its canonical paired 95% interval was +2.98 to +5.52 points. Its spanning divergence increased by 0.01103, 0.00740, and 0.01212 relative to the original sampler, each above the allowed 0.006 increase. The quality checks also include FBD, outside-motif divergence, and diversity. [Locked criteria](generalization_protocol.md#qualification)

## How the timing policy learns

1. At five steps, record eligible partially masked states. Replay each state with independent timing and shared timing at that step. Both branches use independent timing for the continuation and share random draws wherever possible. Each replay pair produces two exact-hit outcomes.
2. Train LoRA weights on pairs where only one branch hit. Qwen predicts `A` for independent timing or `B` for shared timing from the step, the remaining positions in each half, and a binned confidence score. Validation chooses the adapter epoch and a decision threshold against the `ρ = 0` baseline.
3. Run the first-round policy on fresh generation seeds. Use a separate set of fresh sampling trajectories to collect feedback states, replay both choices from those states, and continue training from the first-round adapter.
4. Compare the exported policy with independent timing on fresh end-to-end runs. Both methods use the same checkpoint, target, joint letter choice, random seeds, and step budget. Record exact hits, FBD, 4-mer divergence, and diversity.

## Paired results

The experiment ran 12,804 replay pairs from 1,067 partially masked states. There were 4,764 pairs for the initial fitting round, 3,192 additional feedback pairs, 2,352 validation pairs, and 2,496 held-out pairs. Both rounds updated 90,112 LoRA parameters. On the held-out pairs, Qwen's preference loss fell from 0.774 to 0.697, and the calibrated policy finished with three fewer exact hits than always choosing independent timing.

The held-out intervention results below each compare a shared timing choice with an independent timing choice for one step. Steps are zero-indexed. Each block groups the same 2,496 pairs in a different way. Confidence bins are based on the sampler's target-choice weight.

| Group | Value | Pairs | Independent hits | Shared hits |
| --- | --- | ---: | ---: | ---: |
| Step | 2 | 504 | 349 | 357 |
| Step | 5 | 504 | 430 | 421 |
| Step | 8 | 504 | 488 | 492 |
| Step | 11 | 504 | 504 | 502 |
| Step | 14 | 480 | 478 | 479 |
| Remaining positions | 2 | 720 | 718 | 719 |
| Remaining positions | 3–4 | 744 | 738 | 739 |
| Remaining positions | 5–7 | 1,032 | 793 | 793 |
| Target-choice weight | Below 0.6 | 288 | 142 | 142 |
| Target-choice weight | 0.6–0.8 | 84 | 55 | 51 |
| Target-choice weight | 0.8 or above | 2,124 | 2,052 | 2,058 |

## End-to-end results

The final comparison used 1,536 samples per policy across three fresh generation seeds, with `chr1` as the quality reference.

| Policy | Exact motif hits | FBD ↓ | Motif-spanning 4-mer divergence ↓ |
| --- | ---: | ---: | ---: |
| Independent timing (`ρ = 0`) | 826/1,536 (53.78%) | 0.3269 | 0.04015 |
| Round-two Qwen timing | 820/1,536 (53.39%) | 0.3384 | 0.04000 |

The learned policy changed exact hit rate by −0.39 percentage points, with a paired 95% bootstrap interval of −1.04 to +0.26 points. It exercised the shared timing branch 1,415 times, so the result reflects an active learned policy. The comparison supports keeping independent timing as the default on this checkpoint and step budget. [Final evaluation](results/final_evaluation.json)

## Cross-checkpoint comparison

The fixed round-two policy was also tested on denoiser seeds 1 and 2, with 1,536 new samples per policy on each checkpoint. The 16-step budget, target, joint letter-choice mode, and `chr1` quality reference were the same.

| Denoiser | Independent hit rate | Learned hit rate | Difference (percentage points) | Paired 95% interval | Independent FBD | Learned FBD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seed 0 | 53.78% | 53.39% | −0.39 | −1.04 to +0.26 | 0.3269 | 0.3384 |
| Seed 1 | 50.39% | 49.80% | −0.59 | −1.37 to +0.13 | 0.2854 | 0.2743 |
| Seed 2 | 52.60% | 52.73% | +0.13 | −0.59 to +0.85 | 0.3058 | 0.3044 |

All three hit-rate intervals span zero. FBD moved in both directions across checkpoints. These results support joint letter choices with independent reveal timing as the default for this benchmark. [Seed 1 evaluation](results/robustness_seed1.json) · [Seed 2 evaluation](results/robustness_seed2.json)

## Files

- `sampler_experiment.py` collects paired outcomes and runs the end-to-end comparison through the repository's transition kernel and metric functions.
- `train_policy.py` trains and exports Qwen's timing policy with MLX. Its two-token objective uses the number of times each action won within each state group.
- `results/paired_*.json` records state features, paired outcomes, and the denoiser digest. Training, validation, feedback, and test trajectories use disjoint seed groups.
- `results/round*/adapters.safetensors` contains the learned weights. The exported `policy.json` records decisions at the measured steps. `policy_unthresholded.json` uses Qwen's 0.5 decision cutoff for comparison. Other steps use independent timing.

## Reproduce

Set `SAMPLER_PYTHON` to the repository's Python interpreter and `MLX_PYTHON` to a Python interpreter with `mlx-lm==0.32.2`. The recorded run used the [published project checkpoint](https://huggingface.co/imperorrp/cis6270-dfm-checkpoints) and Qwen revision `7ae557604adf67be50417f59c2c2f167def9a775`. Set `DENOISER` to `base_seed0/best.ckpt` and `QWEN` to that model snapshot. Run from this directory.

```bash
for split in train validation test; do
  "$SAMPLER_PYTHON" sampler_experiment.py collect --checkpoint "$DENOISER" --device mps --group "$split" \
    --out "results/paired_${split}.json"
done

"$MLX_PYTHON" train_policy.py --model "$QWEN" --train results/paired_train.json \
  --validation results/paired_validation.json --out results/round1 --epochs 5 --learning-rate 0.00008

"$SAMPLER_PYTHON" sampler_experiment.py evaluate --checkpoint "$DENOISER" --device mps --split val \
  --policy results/round1/policy_unthresholded.json --samples 256 --seeds 601 602 603 --out results/round1_evaluation.json

"$SAMPLER_PYTHON" sampler_experiment.py collect --checkpoint "$DENOISER" --device mps --group feedback \
  --policy results/round1/policy_unthresholded.json --out results/paired_feedback.json

"$MLX_PYTHON" train_policy.py --model "$QWEN" --train results/paired_train.json results/paired_feedback.json \
  --validation results/paired_validation.json --test results/paired_test.json \
  --from-adapter results/round1/adapters.safetensors --out results/round2 --epochs 4 --learning-rate 0.00006

"$SAMPLER_PYTHON" sampler_experiment.py evaluate --checkpoint "$DENOISER" --device mps --split test \
  --policy results/round2/policy.json --samples 512 --seeds 501 502 503 --out results/final_evaluation.json
```

For the cross-checkpoint comparison, set `DENOISER_DIR` to the parent directory of the other two downloaded checkpoint folders and reuse the final policy.

```bash
for seed in 1 2; do
  "$SAMPLER_PYTHON" sampler_experiment.py evaluate --checkpoint "$DENOISER_DIR/base_seed$seed/best.ckpt" \
    --device mps --split test --policy results/round2/policy.json --samples 512 --seeds 511 512 513 \
    --out "results/robustness_seed${seed}.json"
done
```
