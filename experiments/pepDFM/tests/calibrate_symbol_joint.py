"""Fit and evaluate joint probability corrections on the six-bit benchmark."""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations, product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from scipy.stats import qmc

from compare_symbol_sampling import DRAWS, FAMILIES, HERE, STEPS, WIDTH, WORDS, Case, digest, distribution, make_cases
from train_symbol_sampler_online import NUM_FEATURES, TOPOLOGY, case_law, draw, forward

TRAIN_SEED = 100129
VALIDATION_SEED = 100811
MATCHED_HOLDOUT_SEEDS = (101267, 101501)
OVERLAP_SEED = 102001
SCALE_SHIFT_SEED = 102281
TRAIN_PER_FAMILY = 768
VALIDATION_PER_FAMILY = 128
HOLDOUT_PER_FAMILY = 64
STRESS_PER_FAMILY = 48
LABEL_DRAWS = 512
REPLAY_SEEDS = (103183, 103231)

SPINS = 2 * WORDS - 1
PARITY = np.prod(np.where(WORDS[None, :, :].astype(bool), SPINS[:, None, :], 1), axis=-1).astype(np.float64)
ORDERS = WORDS.sum(axis=1)
PAIR_OUTCOMES = np.stack([2 * WORDS[:, i] + WORDS[:, j] for i, j in combinations(range(WIDTH), 2)], axis=1)
PAIR_INDICATORS = (PAIR_OUTCOMES[:, :, None] == np.arange(4)).astype(np.float64).reshape(len(WORDS), -1)
ACTIVE_THRESHOLD = 1e-10
JOINT_POLICY = np.ones(NUM_FEATURES)


def coefficients(p):
    return np.log(p) @ PARITY / len(WORDS)


def probabilities(c):
    return softmax(c @ PARITY.T, axis=-1)


def dependent(c):
    return (np.abs(c[..., ORDERS >= 2]) > ACTIVE_THRESHOLD).any(axis=-1)


def val_spline_knots(c, count):
    knots = {}
    for order in (2, 3):
        magnitude = np.abs(c[:, ORDERS == order]).ravel()
        knots[str(order)] = np.quantile(magnitude[magnitude > ACTIVE_THRESHOLD], np.linspace(0, 1, count)).tolist()
    return knots


def spline_basis(x, knots):
    return np.stack([np.interp(x, knots, f) for f in np.eye(len(knots))], axis=-1)


def energy_features(c, form, knots):
    """Features for correcting log probability contrasts in the six-bit table."""
    active = dependent(c)
    if form == "temperature":
        return (c @ PARITY.T)[:, :, None] * active[:, None, None]
    pieces = []
    for order in (1, 2, 3):
        idx = ORDERS == order
        selected = c[:, idx] * active[:, None]
        if form == "spline" and order >= 2:
            bases = spline_basis(np.abs(selected), knots[str(order)])
            pieces.append(np.einsum("nij,wi->nwj", selected[:, :, None] * bases, PARITY[:, idx], optimize=True))
        else:
            pieces.append((selected @ PARITY[:, idx].T)[:, :, None])
    return np.concatenate(pieces, axis=-1)


def fit_energy(c, labels, form, knots, ridge, initial=None, objective="nll"):
    base = c @ PARITY.T
    features = energy_features(c, form, knots)
    design = np.ascontiguousarray(features.reshape(-1, features.shape[-1]))
    if initial is None:
        initial = np.zeros(design.shape[1])

    def loss(x):
        logits = base + (design @ x).reshape(base.shape)
        logp = logits - logsumexp(logits, axis=1, keepdims=True)
        p = np.exp(logp)
        if objective == "tv":
            error = p - labels
            smooth = np.sqrt(error**2 + 0.0002**2)
            value = 0.5 * smooth.sum(axis=1).mean()
            grad_p = 0.5 * error / smooth
            grad_z = p * (grad_p - (grad_p * p).sum(axis=1, keepdims=True))
        else:
            value = -np.sum(labels * logp, axis=1).mean()
            grad_z = p - labels
        return value + ridge * (x @ x) / 2, (design.T @ grad_z.ravel()) / len(labels) + ridge * x

    result = minimize(loss, initial, jac=True, method="L-BFGS-B",
                      options={"maxiter": 350, "ftol": 1e-11, "gtol": 1e-7})
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise RuntimeError("The joint probability correction failed to fit")
    return {"form": form, "knots": knots, "ridge": ridge, "weights": result.x.tolist(),
            "iterations": int(result.nit), "converged": bool(result.success), "objective": objective}


def fit_mixture(c, target, bandwidth, order=4):
    """Estimate conditional magnitude quantiles from training cases only."""
    quantiles = (np.arange(order) + 0.5) / order
    field_inputs, field_targets = c[dependent(c)][:, ORDERS == 1], target[dependent(c)][:, ORDERS == 1]
    field_scale = float(np.sum(field_inputs * field_targets) / np.square(field_inputs).sum())
    grids = {}
    for degree in (2, 3):
        x, y = np.abs(c[:, ORDERS == degree]).ravel(), np.abs(target[:, ORDERS == degree]).ravel()
        use = x > ACTIVE_THRESHOLD
        x, y = x[use], y[use]
        grid = np.linspace(x.min(), x.max(), 129)
        sort = np.argsort(y)
        x, y = x[sort], y[sort]
        distances = -0.5 * np.square((grid[:, None] - x[None, :]) / bandwidth)
        weights = softmax(distances, axis=1)
        cdf = weights.cumsum(axis=1)
        curves = np.stack([np.interp(quantiles, vector, y) for vector in cdf])
        grids[str(degree)] = {"magnitude": grid.tolist(), "quantiles": curves.tolist()}
    return {"form": "mixture", "bandwidth": bandwidth, "field_scale": field_scale, "quantile_count": order,
            "grids": grids}


@lru_cache(maxsize=None)
def mixture_levels(interactions, order):
    if interactions <= 3:
        return np.array(list(product(range(order), repeat=interactions)), dtype=np.int64)
    sample = qmc.Sobol(d=interactions, scramble=True, seed=103789).random_base2(7)
    return (sample * order).astype(np.int64)


def mixture_predict(model, c):
    options = []
    for i in np.flatnonzero((ORDERS >= 2) & (ORDERS <= 3) & (np.abs(c) > ACTIVE_THRESHOLD)):
        grid = model["grids"][str(ORDERS[i])]
        choices = [np.interp(abs(c[i]), grid["magnitude"], curve) for curve in np.array(grid["quantiles"]).T]
        options.append((i, np.sign(c[i]) * np.array(choices)))
    if not options:
        return probabilities(c)
    levels = mixture_levels(len(options), model["quantile_count"])
    weights = np.broadcast_to(c, (len(levels), len(c))).copy()
    weights[:, ORDERS == 1] *= model["field_scale"]
    for j, (column, choices) in enumerate(options):
        weights[:, column] = choices[levels[:, j]]
    return probabilities(weights).mean(axis=0)


def predict(model, source):
    raw = np.asarray(source, dtype=np.float64)
    batch = np.atleast_2d(raw)
    c = coefficients(batch)
    if model["form"] == "mixture":
        predicted = np.stack([mixture_predict(model, row) for row in c])
    else:
        features = energy_features(c, model["form"], model["knots"])
        predicted = softmax(c @ PARITY.T + features @ model["weights"], axis=1)
    blend = model.get("blend", 1.0)
    output = (1 - blend) * batch + blend * predicted
    return output[0] if raw.ndim == 1 else output


def mean_tv(p, target):
    return float(0.5 * np.abs(p - target).sum(axis=-1).mean())


def consider(options, name, model, valid_q, valid_p):
    prediction = predict(model, valid_q)
    scores = {blend: mean_tv((1 - blend) * valid_q + blend * prediction, valid_p)
              for blend in (0.5, 0.75, 1.0)}
    blend = min(scores, key=scores.get)
    options[name] = {**model, "blend": blend, "validation_tv": scores[blend]}


def training_models(train, validation):
    train_q = np.stack([c.prediction for c in train])
    target = np.stack([c.truth for c in train])
    sampled_target = np.stack([np.random.default_rng([c.seed, 102919]).multinomial(LABEL_DRAWS, c.truth)
                               for c in train]) / LABEL_DRAWS
    c = coefficients(train_q)
    valid_q, valid_p = np.stack([r.prediction for r in validation]), np.stack([r.truth for r in validation])
    options = {}
    configs = (("temperature", 0, 0.0001), ("degree", 0, 0.0001),
               ("spline", 5, 0.0001), ("spline", 9, 0.0001), ("spline", 9, 0.001))
    for label, y in (("draws", sampled_target), ("probabilities", target)):
        for form, knots, ridge in configs:
            name = f"{label}_{form}_{knots}_{ridge:g}"
            grid = val_spline_knots(c, knots) if form == "spline" else {}
            model = fit_energy(c, y, form, grid, ridge)
            consider(options, name, model, valid_q, valid_p)
        print(f"Fit the {label} calibration candidates", flush=True)
    exact_name = min((k for k in options if k.startswith("probabilities_")), key=lambda k: options[k]["validation_tv"])
    exact = options[exact_name]
    tv_model = fit_energy(c, target, exact["form"], exact["knots"], exact["ridge"], exact["weights"], objective="tv")
    consider(options, "probabilities_tv_refinement", tv_model, valid_q, valid_p)
    for bandwidth in (0.04, 0.08, 0.16, 0.30):
        consider(options, f"probabilities_mixture_{bandwidth:g}", fit_mixture(c, coefficients(target), bandwidth),
                 valid_q, valid_p)
    by_labels = {label: min((name for name in options if name.startswith(label + "_")),
                           key=lambda name: options[name]["validation_tv"]) for label in ("draws", "probabilities")}
    return options, by_labels


def overlap_cases(seed, per_family):
    """Fresh stress cases with crossing terms and the original scale noise range."""
    for code, name in enumerate(("overlapping pairs", "overlapping triples", "mixed interaction orders")):
        for i in range(per_family):
            case_seed = int(np.random.SeedSequence([seed, code, i]).generate_state(1)[0])
            rng = np.random.default_rng(case_seed)
            order = rng.permutation(WIDTH)
            if code == 0:
                groups = [order[[0, 1]], order[[1, 2]], order[[2, 3]], order[[3, 4]], order[[4, 5]]]
            elif code == 1:
                groups = [order[[0, 1, 2]], order[[1, 3, 4]], order[[2, 4, 5]]]
            else:
                groups = [order[[0, 1]], order[[4, 5]], order[[1, 2, 4]], order[[0, 3, 5]]]
            h = rng.normal(0, 0.25, WIDTH)
            terms = np.stack([SPINS[:, group].prod(axis=1) for group in groups], axis=1)
            weights = rng.uniform(0.55, 1.35, len(groups)) * rng.choice((-1, 1), len(groups))
            target = distribution(SPINS @ h + terms @ weights)
            source = distribution(SPINS @ (h + rng.normal(0, 0.035, WIDTH))
                                  + terms @ (weights * rng.uniform(0.65, 1.55, len(groups))))
            yield Case(name, case_seed, target, source)


def shifted_cases(seed, per_family):
    for case in make_cases(seed, per_family):
        c = coefficients(case.prediction)
        c[ORDERS >= 2] *= 0.78 if case.seed % 2 == 0 else 1.28
        yield Case(case.family, case.seed, case.truth, probabilities(c))


def holdout_panels():
    panels = {f"matched_{seed}": list(make_cases(seed, HOLDOUT_PER_FAMILY)) for seed in MATCHED_HOLDOUT_SEEDS}
    panels["overlap"] = list(overlap_cases(OVERLAP_SEED, STRESS_PER_FAMILY))
    panels["scale_shift"] = list(shifted_cases(SCALE_SHIFT_SEED, STRESS_PER_FAMILY))
    return panels


def metric_row(target, prediction):
    return {"tv": mean_tv(prediction, target),
            "forward_kl": float(target @ (np.log(target) - np.log(np.maximum(prediction, 1e-250)))),
            "pair_tv": float(0.5 * (np.abs((target - prediction) @ PAIR_INDICATORS).reshape(-1, 4)).sum(axis=1).mean())}


def read_baselines():
    p = HERE / "symbol_normalized_training_report.json"
    prior = json.loads(p.read_text())
    choices = prior["validation_selected"]
    policies = {"fixed_joint": JOINT_POLICY,
                "trained_qwen": np.array(prior["joint_probabilities"][choices["rescaled_qwen"]]),
                "trained_lookup": np.array(prior["joint_probabilities"][choices["lookup"]])}
    return policies, digest(p)


def score_panel(cases, models, baselines):
    source = np.stack([c.prediction for c in cases])
    calibrated = {name: predict(model, source) for name, model in models.items()}
    rows = []
    for i, case in enumerate(cases):
        native = case_law(case)
        states = {name: (native, policy) for name, policy in baselines.items()}
        for name, p in calibrated.items():
            law = case_law(Case(case.family, case.seed, case.truth, p[i]))
            states[name] = (law, JOINT_POLICY)
            if name == "calibrated_from_draws":
                states["calibration_plus_qwen"] = (law, baselines["trained_qwen"])
        metrics = {}
        for name, (law, policy) in states.items():
            final = forward(law, policy)[-1, TOPOLOGY.word_states]
            if not np.isclose(final.sum(), 1.0, rtol=0, atol=1e-10):
                raise RuntimeError("The sampler did not produce a probability distribution")
            row = metric_row(case.truth, final)
            if i % 2 == 0 and name not in ("calibration_plus_qwen", "trained_lookup"):
                counts = sum(draw(law, policy, seed) for seed in REPLAY_SEEDS)
                row["sampled_tv"] = mean_tv(counts / counts.sum(), case.truth)
            metrics[name] = row
        rows.append({"family": case.family, "case_seed": case.seed, "scores": metrics})
    return rows


def summarize_rows(rows):
    methods = rows[0]["scores"]
    summary = {}
    for name in methods:
        samples = [r["scores"][name] for r in rows]
        summary[name] = {k: float(np.mean([s[k] for s in samples])) for k in ("tv", "forward_kl", "pair_tv")}
        observed = [s["sampled_tv"] for s in samples if "sampled_tv" in s]
        if observed:
            summary[name].update({"sampled_tv": float(np.mean(observed)), "sampled_cases": len(observed)})
    return summary


def paired_difference(rows, baseline, candidate, metric="tv"):
    strata = {}
    for row in rows:
        a, b = row["scores"][baseline], row["scores"][candidate]
        if metric in a and metric in b:
            strata.setdefault(row["family"], []).append(a[metric] - b[metric])
    rng = np.random.default_rng(105713)
    replicates = []
    for values in strata.values():
        x = np.array(values)
        replicates.append(x[rng.integers(0, len(x), size=(4000, len(x)))])
    estimates = np.concatenate(replicates, axis=1).mean(axis=1)
    return {"gain": float(np.mean([v for series in strata.values() for v in series])),
            "paired_ci95": np.quantile(estimates, (0.025, 0.975)).tolist()}


def main():
    start = perf_counter()
    train = list(make_cases(TRAIN_SEED, TRAIN_PER_FAMILY))
    validation = list(make_cases(VALIDATION_SEED, VALIDATION_PER_FAMILY))
    options, selected = training_models(train, validation)
    models = {"calibrated_from_draws": options[selected["draws"]],
              "calibrated_from_probabilities": options[selected["probabilities"]]}
    print(f"Locked validation choices {selected}", flush=True)
    baselines, checksum = read_baselines()
    seen = {c.seed for c in [*train, *validation]}
    if len(seen) != len(train) + len(validation):
        raise RuntimeError("Training and validation cases overlapped")
    summaries, all_rows = {}, {}
    for panel, cases in holdout_panels().items():
        seeds = {c.seed for c in cases}
        if len(seeds) != len(cases) or seen.intersection(seeds):
            raise RuntimeError("A holdout case was reused")
        seen.update(seeds)
        rows = score_panel(cases, models, baselines)
        all_rows[panel] = rows
        summaries[panel] = summarize_rows(rows)
        print(f"{panel}, TV " + str({name: round(s["tv"], 6) for name, s in summaries[panel].items()}), flush=True)
    combined = [r for name, rows in all_rows.items() if name.startswith("matched_") for r in rows]
    summaries["matched_combined"] = summarize_rows(combined)
    comparisons = {}
    for panel, rows in {"matched_combined": combined, **all_rows}.items():
        comparisons[panel] = {f"{base}_to_{new}": paired_difference(rows, base, new)
                              for base in baselines for new in (*models, "calibration_plus_qwen")}
        comparisons[panel]["trained_qwen_to_draw_calibration_sampled"] = paired_difference(
            rows, "trained_qwen", "calibrated_from_draws", "sampled_tv")
    report = {
        "scope": "Joint calibration and sampler comparison for synthetic six-bit tables",
        "configuration": {"train_seed": TRAIN_SEED, "validation_seed": VALIDATION_SEED,
                          "matched_holdout_seeds": MATCHED_HOLDOUT_SEEDS, "overlap_seed": OVERLAP_SEED,
                          "scale_shift_seed": SCALE_SHIFT_SEED, "train_per_family": TRAIN_PER_FAMILY,
                          "validation_per_family": VALIDATION_PER_FAMILY, "holdout_per_family": HOLDOUT_PER_FAMILY,
                          "stress_per_family": STRESS_PER_FAMILY, "training_draws_per_case": LABEL_DRAWS,
                          "replay_draws_per_case_seed": DRAWS, "replay_seeds": REPLAY_SEEDS, "reveal_steps": STEPS,
                          "replay_selection": "Every second case in each panel in its original order"},
        "runner_sha256": digest(Path(__file__)), "parent_report_sha256": checksum,
        "benchmark_sha256": digest(HERE / "compare_symbol_sampling.py"),
        "reveal_kernel_sha256": digest(HERE / "train_symbol_sampler_online.py"),
        "training_cases": len(train), "validation_cases": len(validation),
        "candidate_models": options, "selected_models": selected, "matched_results": summaries["matched_combined"],
        "results_by_panel": summaries, "paired_comparisons": comparisons, "case_metrics": all_rows,
        "elapsed_seconds": perf_counter() - start,
    }
    report_path = HERE / "symbol_joint_calibration_report.json"
    staged = report_path.with_suffix(".json.tmp")
    staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(report_path)


if __name__ == "__main__":
    main()
