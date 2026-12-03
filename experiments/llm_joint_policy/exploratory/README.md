# Exploratory joint-jump experiments

These records cover follow-ups to the main DNA study. Hit rate measures the sequence constraint defined in each notebook. FBD measures distance to a reference distribution in embedding space, with lower values indicating closer agreement.

| Run | Finding | Limitation |
| --- | --- | --- |
| [DNA barcode context](dna_context.ipynb) | At 32 steps, context gained 11.2 percentage points over the no-context arm but fell 39.6 points behind shuffled context. | Qwen selected a rule and time window. Validation selected ρ. Correct barcode rules could approach 100% hits. No FBD was measured. |
| [DNA mechanistic probes and chr1 sweep](mechinterp_and_chr1_pareto.ipynb) | First-reveal times tracked the clock prediction and sensitivity to flanking bases increased later in sampling. | The perturbation changed both visible bases and the mask. It does not establish why FBD changed. The saved chr1 sweep is partial. |
| [PepDFM feasibility gate](peptides_pepdfm_gate_test.ipynb) | Shared timing at ρ = 0.86 reduced pattern hits at both guidance strengths in the three-seed summary. | Results-only extract. The narrow timing comparison and absence of reference FBD limit conclusions about peptide quality. |
| [Peptide constraint selection](peptide_context.ipynb) | At 32 steps, context gained 17.7 points over shuffled and absent context, averaged over three families. One family accounted for the gain and a hand-coded rule matched it. | Rule selection on analytical standards. The study used short task-specific DPO runs and did not measure reference FBD or reproduce the published LFD cellular endpoints. |
| [Peptide timing and fidelity](peptide_rho_fidelity.ipynb) | The completed Qwen run found no consistent context advantage for choosing ρ. Guidance increased hits on both transfer tasks. FBD changed little on the terminal task and worsened on the internal task. | Quick profile, one menu order, and no matched independent-value arm to isolate the joint-value contribution. |

The four code notebooks retain their saved Colab measurements. The peptide asset downloads require access to the gated [MOG-DFM model](https://huggingface.co/ChatterjeeLab/MOG-DFM). The peptide comparison refers to [LLM-to-Flow Distillation](https://github.com/FedericoDiGennaro/LLM-to-Flow-Distillation).
