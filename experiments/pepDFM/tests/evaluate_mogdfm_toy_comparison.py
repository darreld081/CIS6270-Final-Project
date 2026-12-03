"""Compare the bundled MOG-DFM solver and the adaptive sampler on six-bit TV."""

from __future__ import annotations

from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from calibrate_symbol_joint import ORDERS, PARITY, metric_row, overlap_cases, paired_difference, predict, shifted_cases
from compare_symbol_sampling import BIT_WEIGHTS, HERE, WIDTH, WORDS, Case, digest, make_cases
from evaluate_symbol_adaptive_width import BUDGET, TOLERANCES, adaptive_plan, evaluate
from evaluate_symbol_pair_blocks import pair_kernels
from train_symbol_sampler_online import case_law

BUNDLE = HERE.parent / "MOG-DFM"
UPDATES = (2, 4, 8, 16, 32, 100)
NATIVE_UPDATES = 100
END_TIME = 1.0 - 1e-3
REPLAY_DRAWS = 16384
DIFFERENCES = (WORDS[:, None, :] != WORDS[None, :, :]).sum(axis=-1)
WORD_VALUES = WORDS.astype(np.float64)
FEATURES = PARITY[:, (ORDERS >= 1) & (ORDERS <= 3)]
FEATURES = FEATURES / np.sqrt(FEATURES.shape[1])
HAMMING_SCALE = 2.0
HAMMING_KERNEL = np.exp(-DIFFERENCES / HAMMING_SCALE)


def load_bundled_solver():
    sys.path.insert(0, str(BUNDLE))
    # Import the discrete solver without loading the solver package's optional ODE backends.
    spec = ModuleSpec("flow_matching.solver", loader=None, is_package=True)
    spec.submodule_search_locations = [str(BUNDLE / "flow_matching/solver")]
    sys.modules.setdefault(spec.name, module_from_spec(spec))
    from flow_matching.path import MixtureDiscreteProbPath
    from flow_matching.path.scheduler import PolynomialConvexScheduler
    from flow_matching.solver.discrete_solver import MixtureDiscreteEulerSolver

    return MixtureDiscreteEulerSolver, MixtureDiscreteProbPath(PolynomialConvexScheduler(n=2.0))


def solver_times(updates):
    step_size = 1 / updates
    return torch.tensor([step_size * i for i in range(updates)] + [END_TIME], dtype=torch.float32)


def posterior_marginals(source, signal):
    """Return one-bit marginals for each possible noisy six-bit word."""
    same = (1 + signal) / 2
    different = (1 - signal) / 2
    likelihood = same**(WIDTH - DIFFERENCES) * different**DIFFERENCES
    weighted = likelihood[None, :, :] * source[:, None, :]
    return (weighted @ WORD_VALUES) / weighted.sum(axis=-1, keepdims=True)


def bit_product(probability):
    output = np.ones((*probability.shape[:-1], 1))
    for one in np.moveaxis(probability, -1, 0):
        output = np.concatenate((output * (1 - one[..., None]), output * one[..., None]), axis=-1)
    return output


def euler_endpoint(source, updates, scheduler):
    """Propagate the shipped solver's coordinate-product kernel on all 64 states."""
    times = solver_times(updates)
    path = scheduler(times[:-1])
    jumps = (1 - torch.exp(-times.diff() * path.d_alpha_t / (1 - path.alpha_t))).numpy()
    state = np.full(source.shape, 1 / len(WORDS))
    for step, signal in enumerate(path.alpha_t.numpy()):
        last = step == updates - 1
        jump = 1.0 if last else float(jumps[step])
        if jump == 0.0:
            continue
        proposal = posterior_marginals(source, float(signal))
        probability = (1 - jump) * WORD_VALUES[None, :, :] + jump * proposal
        state = np.einsum("ni,nij->nj", state, bit_product(probability))
    if not np.allclose(state.sum(axis=1), 1.0, rtol=0, atol=1e-12):
        raise RuntimeError("The exact MOG-DFM state probabilities did not normalize")
    return state


class ToyPosterior(torch.nn.Module):
    def __init__(self, source, updates, scheduler):
        super().__init__()
        grid = solver_times(updates)[:-1]
        self.register_buffer("grid", grid)
        signals = scheduler(grid).alpha_t.numpy()
        p1 = np.stack([posterior_marginals(source[None], float(k))[0] for k in signals])
        self.register_buffer("probs", torch.from_numpy(np.stack((1 - p1, p1), axis=-1)))
        self.register_buffer("bits", torch.tensor(BIT_WEIGHTS))

    def forward(self, x, t):
        i = torch.searchsorted(self.grid, t[:1].contiguous())[0]
        if i == len(self.grid) or self.grid[i] != t[0]:
            raise RuntimeError("The bundled solver used an unexpected time grid")
        return self.probs[i, x @ self.bits]


def verify_solver(case_seed, source, endpoint, updates, solver_class, path):
    torch.manual_seed(case_seed ^ (updates * 17))
    model = ToyPosterior(source, updates, path.scheduler)
    solver = solver_class(model=model, path=path, vocabulary_size=2)
    sample = solver.sample(x_init=torch.randint(0, 2, (REPLAY_DRAWS, WIDTH)), step_size=1 / updates,
                           time_grid=torch.tensor([0.0, END_TIME]))
    if sample.shape != (REPLAY_DRAWS, WIDTH) or not ((sample == 0) | (sample == 1)).all():
        raise RuntimeError("The bundled solver did not return complete binary words")
    frequency = np.bincount(sample.numpy() @ BIT_WEIGHTS, minlength=len(WORDS)) / len(sample)
    tv = 0.5 * np.abs(frequency - endpoint).sum()
    if tv > 0.055:
        raise RuntimeError(f"The bundled solver replay disagreed with the exact kernel, TV {tv:.6f}")
    return float(tv)


def load_cases(width_report):
    config = width_report["configuration"]
    per_family = config["per_family"]
    panels = {
        "matched": list(make_cases(config["matched_seed"], per_family)),
        "overlap": list(overlap_cases(config["overlap_seed"], per_family)),
        "scale_shift": list(shifted_cases(config["scale_shift_seed"], per_family)),
    }
    for name, cases in panels.items():
        reported = width_report["case_metrics"][name]
        if [case.seed for case in cases] != [case["case_seed"] for case in reported]:
            raise RuntimeError("The adaptive holdout cases did not reproduce")
    return panels


def feature_moments(probability):
    mean = probability @ FEATURES
    center = FEATURES - mean
    covariance = (center.T * probability) @ center
    return mean, covariance


def reference_features(probability):
    mean, cov = feature_moments(probability)
    values, vectors = np.linalg.eigh(cov)
    root = (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T
    return mean, float(np.trace(cov)), root


def feature_distances(target, prediction, reference):
    target_mean, target_trace, target_root = reference
    mean, covariance = feature_moments(prediction)
    middle = target_root @ covariance @ target_root
    sqrt_trace = np.sqrt(np.maximum(np.linalg.eigvalsh((middle + middle.T) / 2), 0)).sum()
    shift = mean - target_mean
    frechet = shift @ shift + target_trace + np.trace(covariance) - 2 * sqrt_trace
    difference = target - prediction
    mmd2 = difference @ HAMMING_KERNEL @ difference
    return {"frechet": float(max(0, frechet)), "hamming_mmd2": float(max(0, mmd2))}


def score_panel(cases, correction, width_rows, solver_class, path):
    raw = np.stack([c.prediction for c in cases])
    calibrated = predict(correction, raw)
    sources = {"raw": raw, "calibrated": calibrated}
    laws = {f"mogdfm_{label}_{budget}": euler_endpoint(p, budget, path.scheduler)
            for label, p in sources.items() for budget in UPDATES}
    rows = []
    for i, case in enumerate(cases):
        c = Case(case.family, case.seed, case.truth, calibrated[i])
        pairs = pair_kernels(case_law(c)).law
        plan = adaptive_plan(pairs, TOLERANCES["adaptive_exact"])
        end, _, _ = evaluate(plan)
        outcomes = {**{name: law[i] for name, law in laws.items()}, "adaptive_2": end}
        reference = reference_features(case.truth)
        scores = {name: {**metric_row(case.truth, p), **feature_distances(case.truth, p, reference)}
                  for name, p in outcomes.items()}
        previous = width_rows[i]["scores"]["adaptive_exact"]["tv"]
        if not np.isclose(scores["adaptive_2"]["tv"], previous, rtol=0, atol=1e-12):
            raise RuntimeError("The original adaptive score did not reproduce")
        rows.append({"family": case.family, "case_seed": case.seed, "scores": scores})

    representative = next(i for i, c in enumerate(cases) if c.family != "independent bits")
    replays = []
    for label, budget in (("raw", NATIVE_UPDATES), ("calibrated", BUDGET), ("calibrated", NATIVE_UPDATES)):
        tv = verify_solver(cases[representative].seed, sources[label][representative],
                           laws[f"mogdfm_{label}_{budget}"][representative], budget, solver_class, path)
        replays.append({"source": label, "updates": budget, "case_seed": cases[representative].seed,
                        "draws": REPLAY_DRAWS, "sample_to_exact_tv": tv})
    return rows, replays


def render(summary, output, *, metric="tv"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.55), sharey=True)
    fig.subplots_adjust(left=.074, right=.982, top=.738, bottom=.16, wspace=.14)
    step_labels = [str(n) for n in UPDATES[:-1]] + ["100\n(default)"]
    axis_label, short_label = {
        "tv": ("Mean total variation from target", "TV"),
        "frechet": ("Mean squared Fréchet distance", "distance"),
    }[metric]
    values = [v[metric] for p in summary.values() for v in p.values()]
    highest, lowest = max(values), min(values)
    logarithmic = metric == "frechet" and lowest > 0
    handles = []
    for ax, panel, title in zip(axes, ("matched", "overlap", "scale_shift"),
                                ("Matched", "Overlapping dependencies", "Shifted interaction strengths"), strict=True):
        scores = summary[panel]
        traces = []
        for key, label, color, style, marker in (
            ("raw", "MOG-DFM with raw predictor", "#68707e", "-", "o"),
            ("calibrated", "MOG-DFM with shared calibration", "#245498", "--", "s"),
        ):
            y = [scores[f"mogdfm_{key}_{n}"][metric] for n in UPDATES]
            traces.append(ax.plot(UPDATES, y, color=color, linestyle=style, marker=marker,
                                  markersize=4, linewidth=1.8, label=label)[0])
        adaptive = scores["adaptive_2"][metric]
        traces.append(ax.scatter(BUDGET, adaptive, color="#11745e", marker="D", s=51, zorder=5,
                                 label="Adaptive sampler with shared calibration"))
        ax.annotate(f"{adaptive:.4f}", xy=(BUDGET, adaptive), xytext=(8, -1), textcoords="offset points",
                    ha="left", va="center", color="#11745e", fontsize=9, weight="bold")
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set(xticks=UPDATES, xticklabels=step_labels, xlim=(1.57, 126), title=title)
        if logarithmic:
            ax.set_yscale("log")
            ticks = [.005, .01, .02, .05, .1, .2, .4]
            ax.set_yticks(ticks, labels=[f"{tick:g}" for tick in ticks])
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_ylim(lowest * .72, highest * 1.3)
        else:
            ax.set_ylim(0, highest * 1.12)
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
        handles = traces
    axes[0].set_ylabel(axis_label)
    fig.supxlabel("Solver updates", y=.034, fontsize=10)
    fig.suptitle("MOG-DFM vs. adaptive sampling on six-bit distributions", fontsize=15, fontweight="bold", y=.974)
    scale_text = "  ·  Log scale" if logarithmic else ""
    fig.text(.5, .887, f"192 shared held-out cases per panel  ·  Lower {short_label} is better{scale_text}",
             ha="center", fontsize=10, color="#4b5361")
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .851), ncols=3, fontsize=9)
    stage = output.with_suffix(".tmp.png")
    fig.savefig(stage, dpi=180, facecolor="white")
    plt.close(fig)
    stage.replace(output)


def main():
    start = perf_counter()
    torch.set_num_threads(4)
    solver_class, path = load_bundled_solver()
    cal_path = HERE / "symbol_joint_calibration_report.json"
    width_path = HERE / "symbol_adaptive_width_report.json"
    calibration = json.loads(cal_path.read_text())
    width_report = json.loads(width_path.read_text())
    if width_report["calibration_report_sha256"] != digest(cal_path):
        raise RuntimeError("The saved adaptive sampler used a different calibration report")
    correction = calibration["candidate_models"][calibration["selected_models"]["draws"]]
    summary, case_rows, replays, comparisons, feature_comparisons = {}, {}, {}, {}, {}
    baseline_names = ("mogdfm_raw_2", "mogdfm_calibrated_2", "mogdfm_raw_100", "mogdfm_calibrated_100")
    for panel, cases in load_cases(width_report).items():
        rows, native = score_panel(cases, correction, width_report["case_metrics"][panel], solver_class, path)
        case_rows[panel], replays[panel] = rows, native
        summary[panel] = {name: {k: float(np.mean([row["scores"][name][k] for row in rows])) for k in statistics}
                          for name, statistics in rows[0]["scores"].items()}
        comparisons[panel] = {name: paired_difference(rows, name, "adaptive_2") for name in baseline_names}
        feature_comparisons[panel] = {
            name: {metric: paired_difference(rows, name, "adaptive_2", metric)
                   for metric in ("frechet", "hamming_mmd2")} for name in baseline_names
        }
        values = summary[panel]
        print(f"{panel}, two-update MOG-DFM with shared calibration {values['mogdfm_calibrated_2']['tv']:.6f}, "
              f"default raw MOG-DFM {values['mogdfm_raw_100']['tv']:.6f}, adaptive {values['adaptive_2']['tv']:.6f}",
              flush=True)

    report = {
        "scope": "Distribution metrics on shared six-bit test cases using the bundled MOG-DFM sampling algorithm",
        "configuration": {"mogdfm_updates": UPDATES, "native_updates": NATIVE_UPDATES,
                          "adaptive_updates": BUDGET, "path_power": 2, "source": "Uniform binary words",
                          "end_time": END_TIME, "vocabulary_size": 2,
                          "frechet_features": f"{FEATURES.shape[1]} signed bit products of orders 1 through 3, scaled to unit norm",
                          "hamming_kernel_scale": HAMMING_SCALE},
        "runner_sha256": digest(Path(__file__)), "calibration_report_sha256": digest(cal_path),
        "adaptive_report_sha256": digest(width_path),
        "bundled_solver_sha256": digest(BUNDLE / "flow_matching/solver/discrete_solver.py"),
        "bundled_configuration_sha256": digest(BUNDLE / "PepDFM_unconditional_sample.py"),
        "summary": summary, "paired_comparisons": comparisons, "feature_paired_comparisons": feature_comparisons,
        "bundled_solver_replays": replays,
        "case_metrics": case_rows, "elapsed_seconds": perf_counter() - start,
    }
    out = HERE / "mogdfm_toy_comparison_report.json"
    stage = out.with_suffix(".json.tmp")
    stage.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    stage.replace(out)
    render(summary, HERE / "mogdfm_toy_comparison.png")
    render(summary, HERE / "mogdfm_toy_frechet_comparison.png", metric="frechet")


if __name__ == "__main__":
    main()
