# Common coupling at fixed guidance

The final paper's Appendix A.9, Equation (15), defines a value-sampling
alternative that preserves the guided categorical marginals while coordinating
target-base selections. `sample_motif_dfm(..., value="common")` makes this
alternative available in the main sampler and experiment runner. Existing
defaults and the original four ablation cells are unchanged.

## Motivation and construction

The paper studies coordinating motif completion at a fixed denoiser budget
while retaining realistic background and motif-context statistics. Common
coupling isolates dependence between nucleotide choices without increasing
guidance, changing reveal schedules, correcting visible bases, or retraining
the denoiser. It works with independent timing and with any existing shared
timing policy, including frozen offline LLM expressions.

For a feasible partial motif, let `p_i` be the current denoiser distribution,
`r` the product of masked target probabilities, and `w = gamma*r/(1+gamma*r)`.
The guided target probability is `u_i = w + (1-w)*p_i(target_i)`.
At each step, independently for each sequence:

1. Draw one `V ~ Uniform[0,1)` shared across its masked motif positions.
2. Choose the target at position `i` if `V < u_i`.
3. Otherwise draw a non-target base with weights `p_i`, excluding the target.
4. Independently draw reveal decisions using the existing timing mechanism,
   and commit proposals only at masked positions selected for reveal.

The target has marginal probability `u_i`; every non-target `a` has probability
`(1-u_i)*p_i(a)/(1-p_i(target_i)) = (1-w)*p_i(a) = Q_i(a)`.
Deterministic targets have no non-target branch; dummy multinomial weights
avoid division by zero and are discarded. The implementation is linear in
motif size for the fixed four-letter alphabet and adds no denoiser calls.

For any nonempty subset `S` of the remaining masked motif positions, the
all-target proposal probability is `min(u_i for i in S)`. This attains the
largest possible intersection probability given these target marginals. At
the same state it is at least the original joint proposal's
`w + (1-w)*product(p_i(target_i) for i in S)`, which in turn is at least the
independent proposal's `product(u_i for i in S)`.

This bound concerns a proposal at a fixed state. It does **not** establish an
improvement in final motif hit rate or sequence quality: partial reveals change
subsequent denoiser contexts. Quality must still be measured on trajectories.

## Invariants and fallback

- Timing is unchanged: each masked position reveals with probability `d_k`.
  Thus the original per-position mask survival `1-t_k` still holds. Value and
  reveal random draws are separate.
- Non-motif proposals use the original denoiser, and visible bases are never
  overwritten. Background distributions may change through later contexts.
- Following the primary sampler's infeasibility rule, `r == 0` disables both
  common value coupling and shared timing. Remaining sites then use independent
  denoiser proposals. This includes irreversible mismatches and zero-probability
  targets. Coupling also has no effect when only one motif site remains masked.
- At `gamma == 0`, common coupling still correlates feasible target selections,
  although each categorical marginal equals `p_i`. It is not an unguided joint
  distribution control.
- The final step reveals all remaining masks. Sampling with the same seed and
  configuration is reproducible; different value modes consume different random
  draws, so shared seed labels alone do not justify paired-outcome inference.

## Running a controlled comparison

From the repository root, run the six timing/value cells together with the
existing unguided, overwrite, and clamp controls:

```bash
python scripts/run_baselines_and_ablation.py --mode baselines_and_ablation \
    --include-common-coupling \
    --checkpoint checkpoints/base_dfm_20261127_020259.ckpt \
    --gamma 20000 --steps 16 --num-samples 512 --seeds 0 1 2 \
    --out-dir runs/val_common_K16
```

Repeat with `--steps 32` and a separate output directory. The new JSON result
keys are `ind_common` and `shared_common`; the configuration records whether
common coupling was included. All six cells use the same guidance strength,
checkpoint, motif, sample count, and denoiser-call budget. Both shared common
and shared joint cells use the same `--ablation-expr`. Validation defaults to
chr2; retain chr1 for a frozen comparison after choosing a configuration.

Compare hit rate alongside FBD, motif-spanning and outside-motif 4-mer JSD,
Hamming diversity, mismatch trajectories, and runtime, all supplied by the
existing runner. The appendix's follow-up quality limits relative to the
joint-value baseline were `delta FBD <= 0.025`, `delta Span JS <= 0.006`,
`delta Out JS <= 0.0003`, and `delta diversity >= -0.003`. These are comparison
criteria, not sampler guarantees; the command reports metrics without selecting
a winner. Evaluate shifted placements and altered spacers before claiming
generalization. Stronger guidance should be a separate ablation.

## Verification

`exact_motif_step_kernel` integrates the shared uniform analytically. For a
base assignment, target choices require `V < u_i` and residual choices require
`V >= u_i`; the interval length is multiplied by conditional non-target
probabilities. It is an enumeration oracle for at most four masked sites,
not the sampling implementation.

The tests cover normalization, categorical and reveal marginals, first-order
rates, the target intersection bound, agreement of live transitions with the
exact kernel, trajectory mask survival, deterministic and impossible targets,
singleton and mismatched states, reproducibility, and the bundled checkpoint.

```bash
python -m pytest -q tests/test_guided_sampler.py tests/test_path.py
```
