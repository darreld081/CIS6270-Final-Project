from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from dfm.policies import ExpressionPolicy, build_llm_prompt, load_llm_candidates, select_best_policy
from dfm.motif import default_tal1_motif
from dfm.policy_comparison import (METRIC_DIRECTIONS, assess_policy, confirm_policy,
                                   select_noninferior_policy, validate_contract)


def contract():
    return {"version": 1, "require_all_metrics": False, "comparators": ["joint_zero"],
            "metrics": {"hit_rate_mean": {"direction": "max", "noninferiority_margin": 0.01},
                        "spanning_kmer_jsd_mean.4": {"direction": "min", "noninferiority_margin": 0.0}},
            "improvement_metric": "spanning_kmer_jsd_mean.4", "minimum_improvement": 0.001,
            "alpha": 0.05}


def summary(hit=0.52, span=0.04):
    return {"hit_rate_mean": hit, "spanning_kmer_jsd_mean": {"4": span}}


def test_selection_requires_one_rule_to_meet_every_requirement():
    candidates = [
        {"name": "high_hit_bad_context", "expr": "0.1", "summary": summary(0.6, 0.06)},
        {"name": "good_context_bad_hit", "expr": "0.2", "summary": summary(0.4, 0.01)},
        {"name": "qualifies", "expr": "0.3", "summary": summary(0.515, 0.035)},
    ]
    result = select_best_policy(candidates, {}, metric_contract=contract(),
                                comparators={"joint_zero": summary()})
    assert result["winner"]["name"] == "qualifies"
    assert result["evidence"] == "validation_point_estimates_only"
    result = select_noninferior_policy(candidates[:2], {"joint_zero": summary()}, contract())
    assert result["winner"] is None
    assert result["reason"] == "no qualifying policy"


def test_equality_is_not_improvement_and_missing_metrics_fail_closed():
    base = {"joint_zero": summary()}
    c = contract()
    c["minimum_improvement"] = 0
    assert not assess_policy(summary(), base, c)["qualifies"]
    assert not assess_policy({"hit_rate_mean": 0.8}, base, c)["qualifies"]
    assert not assess_policy(summary(float("nan")), base, c)["qualifies"]
    with pytest.raises(ValueError, match="missing comparator"):
        select_noninferior_policy([], {}, c)


def test_every_comparator_must_be_beaten_on_predeclared_target():
    c = contract()
    c["comparators"].append("strong_context")
    base = {"joint_zero": summary(), "strong_context": summary(0.51, 0.03)}
    result = assess_policy(summary(0.52, 0.035), base, c)
    assert not result["qualifies"]
    assert result["comparisons"]["strong_context"]["spanning_kmer_jsd_mean.4"]["gain"] < 0


def test_contract_rejects_omissions_wrong_directions_and_invalid_margins():
    c = contract()
    c["require_all_metrics"] = True
    with pytest.raises(ValueError, match="complete metric registry"):
        validate_contract(c)
    c = contract()
    c["metrics"]["hit_rate_mean"]["direction"] = "min"
    with pytest.raises(ValueError, match="incorrect direction"):
        validate_contract(c)
    c = contract()
    c["metrics"]["hit_rate_mean"]["noninferiority_margin"] = float("inf")
    with pytest.raises(ValueError, match="margin"):
        validate_contract(c)
    example = json.loads((Path(__file__).parents[1] / "configs/policy_contract.strict.json").read_text())
    assert set(validate_contract(example)["metrics"]) == set(METRIC_DIRECTIONS)


def test_confirmation_uses_paired_blocks_and_checks_resolution():
    base = {f"d{d}": {str(s): summary(0.5 + 0.001 * d + 0.002 * s, 0.04)
                        for s in range(3)} for d in range(3)}
    candidate = {d: {s: summary(v["hit_rate_mean"], 0.03) for s, v in rows.items()}
                 for d, rows in base.items()}
    result = confirm_policy(candidate, {"joint_zero": base}, contract(), num_resamples=1000, seed=4)
    assert result["qualifies"]
    assert result["comparisons"]["joint_zero"]["hit_rate_mean"]["gain_lower_bound"] == 0
    assert result["comparisons"]["joint_zero"]["spanning_kmer_jsd_mean.4"]["gain_lower_bound"] == pytest.approx(0.01)
    assert not confirm_policy(candidate, {"joint_zero": base}, contract(), num_resamples=10)["qualifies"]
    broken = deepcopy(base)
    broken["d0"].pop("0")
    with pytest.raises(ValueError, match="unmatched"):
        confirm_policy(candidate, {"joint_zero": broken}, contract())


def test_positive_point_estimate_does_not_establish_noninferiority():
    base = {f"d{d}": {str(s): summary(0.5, 0.04) for s in range(3)} for d in range(3)}
    candidate = {f"d{d}": {str(s): summary([0.25, 0.65, 0.66][d], 0.03)
                             for s in range(3)} for d in range(3)}
    assert assess_policy(summary(0.52, 0.03), {"joint_zero": summary(0.5, 0.04)}, contract())["qualifies"]
    report = confirm_policy(candidate, {"joint_zero": base}, contract(), num_resamples=1000)
    assert not report["qualifies"]
    assert not report["noninferior"]


def test_prompt_context_and_provenance_validation(tmp_path):
    prompt = build_llm_prompt(default_tal1_motif(), {"ind_qb": summary()}, gamma=20000,
                             num_steps=32, metric_contract=contract(),
                             feedback=[{"name": "old", "failed": "hit_rate_mean"}], round_index=2)
    assert "PRODUCT" in prompt and "gamma=20000" in prompt and "K=32" in prompt
    assert "ind_qb" in prompt and "mostly-zero" in prompt and "failed" in prompt
    path = tmp_path / "response.json"
    payload = {"model": "test fixture", "prompt_sha256": "actual", "candidates": [
        {"name": "a", "expr": "0.1"}, {"name": "b", "expr": "0.10"},
        {"name": "c", "expr": "__import__('os')"}, {"name": "d", "expr": "0.2"}]}
    path.write_text(json.dumps(payload))
    good, rejected, meta = load_llm_candidates(path, budget=4, expected_count=4,
                                               expected_prompt_sha256="actual")
    assert len(good) == 2 and len(rejected) == 2
    assert meta["num_submitted"] == 4 and meta["response_sha256"]
    with pytest.raises(ValueError, match="SHA-256"):
        load_llm_candidates(path, expected_prompt_sha256="tampered")


def search_script():
    spec = importlib.util.spec_from_file_location("search_llm_policies", Path(__file__).parents[1] / "scripts/search_llm_policies.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("controls", ["rho", "rho_gamma"])
def test_two_round_workflow_counts_rejections_and_freezes_no_winner(tmp_path, monkeypatch, controls):
    script = search_script()
    checkpoint, fbd, raw = [tmp_path / name for name in ("model.ckpt", "fbd.pt", "dhs.txt")]
    for p in (checkpoint, fbd, raw):
        p.write_text("test fixture, not a checkpoint")
    config = dict(steps=32, gamma=20000, num_samples=16, batch_size=8,
        seeds=[0, 1], budget=8, timing_repeats=3, device="cpu", split="val",
        checkpoints=[str(checkpoint)], fbd_checkpoint=str(fbd), raw_dir=str(tmp_path),
        input_sha256={str(p): script.sha(p) for p in (checkpoint, fbd, raw)})
    config.update(policy_controls=controls, gamma_max=250000)
    baseline = tmp_path / "baseline.json"
    script.write(baseline, {"config": config, "contract": contract(),
                            "results": {"joint_zero": {"summary": summary()}}})
    out = tmp_path / "search"
    args = SimpleNamespace(out_dir=out, baseline_results=baseline, contract=None, include_excerpts=False)
    script.prepare(args)
    # Exercise the real loader, budget ledger, feedback export and selector; only
    # expensive generation is replaced. Fixtures deliberately do not qualify.
    def evaluate(item, config, folder):
        return {**item, "summary": summary(0.3, 0.02), "ast_nodes": ExpressionPolicy(item["expr"]).ast_nodes}
    monkeypatch.setattr(script, "evaluate_rule", evaluate)
    for index, expressions in [(1, ["0.1", "0.2", "0.3", "__import__('os')"]),
                               (2, ["0.1", "0.4", "0.5", "0.6"])]:
        request = script.read(out / f"round{index}/request.json")
        response = tmp_path / f"response{index}.json"
        script.write(response, {"model": "test fixture", "round": index, "include_excerpts": False,
            "policy_controls": controls,
            "prompt_sha256": request["prompt_sha256"],
            "candidates": [{"name": f"r{index}_{j}", "expr": e,
                            **({"gamma_expr": "20000"} if controls == "rho_gamma" else {})}
                           for j, e in enumerate(expressions)]})
        script.evaluate(SimpleNamespace(out_dir=out, response=response, round=index))
    assert "rejected" in (out / "round2/prompt.txt").read_text()
    first = script.read(out / "round1/evaluation.json")
    second = script.read(out / "round2/evaluation.json")
    assert first["metadata"]["num_submitted"] + second["metadata"]["num_submitted"] == 8
    assert len(first["rejected"]) == 1 and len(second["rejected"]) == 1
    assert script.read(out / "selection.json")["winner"] is None
    assert script.read(out / "selected_policies.json")["winners"] == {}
    assert script.read(out / "selected_policies.json")["policy_controls"] == controls
    if controls == "rho_gamma":
        assert "gamma_expr" in (out / "round2/prompt.txt").read_text()
    with pytest.raises(FileExistsError):
        script.prepare(args)
    plan = script.read(out / "plan.json")
    plan["contract"]["minimum_improvement"] = 0.2
    (out / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="changed after baseline"):
        script.load_plan(out)


@pytest.mark.parametrize("controls", ["rho", "rho_gamma"])
def test_confirmation_workflow_freezes_rules_and_labels_inspected_test_exploratory(tmp_path, monkeypatch, controls):
    script = search_script()
    paths = [tmp_path / name for name in ("d0.ckpt", "d1.ckpt", "fbd.pt", "dhs.txt")]
    for p in paths:
        p.write_text(p.name)
    config = dict(steps=32, gamma=20000, num_samples=16, batch_size=8,
        seeds=[0, 1], budget=8, timing_repeats=3, device="cpu", split="val",
        checkpoints=[str(p) for p in paths[:2]], fbd_checkpoint=str(paths[2]), raw_dir=str(tmp_path),
        input_sha256={str(p): script.sha(p) for p in paths})
    config.update(policy_controls=controls, gamma_max=250000)
    base = script.rule("zero", expr="0.0")
    winner = script.rule("llm_fixed", expr="0.1", family="llm_no_excerpts",
                         gamma_expr="20000 * (0.5 + t)" if controls == "rho_gamma" else None)
    baseline = tmp_path / "baseline.json"
    script.write(baseline, {"config": config, "contract": contract(),
                            "results": {"joint_zero": {**base, "summary": summary()}}})
    out = tmp_path / "search"
    script.prepare(SimpleNamespace(out_dir=out, baseline_results=baseline, contract=None, include_excerpts=False))
    script.write(out / "selection.json", {"winner": winner})
    calls = []
    def evaluate(item, config, folder, **kwargs):
        calls.append((item["expr"], config["steps"], config["seeds"], kwargs["split"]))
        span = 0.03 if item["family"] == "llm_no_excerpts" else 0.04
        runs = []
        for d in range(2):
            for seed in config["seeds"]:
                runs.append({"checkpoint_id": f"denoiser_{d}", "seed": seed,
                    "motif": {"hit_rate": 0.52, "half1_hit_rate": 0.6, "half2_hit_rate": 0.6},
                    "mean_pairwise_hamming": 0.74, "unique_fraction": 1.0,
                    "gc_generated_mean": 0.5, "ms_per_seq": 5.0,
                    "kmer_jsd": {str(k): 0.01 for k in (3, 4, 6)},
                    "outside_kmer_jsd": {str(k): 0.01 for k in (3, 4, 6)},
                    "spanning_kmer_jsd": {str(k): span for k in (3, 4, 6)}})
        return {**item, "per_run": runs}
    monkeypatch.setattr(script, "evaluate_rule", evaluate)
    args = SimpleNamespace(out_dir=out, confirmation_seeds=[101, 102], confirmation_steps=[32, 16],
                           confirmation_samples=32, bootstrap_resamples=1000, fresh_reference=None)
    script.confirm(args)
    report = script.read(out / "confirmation/report.json")
    assert report["passes_statistical_contract"]
    assert not report["fresh_confirmation_claim_supported"]
    assert report["evaluation_role"] == "exploratory_existing_chr1"
    assert report["cases"]["32"]["alpha"] == 0.025
    assert len(calls) == 4
    assert all(seeds == [101, 102] and split == "test" for _, _, seeds, split in calls)
    frozen = script.read(out / "confirmation/protocol.json")
    assert frozen["definitions"]["llm_candidate"]["gamma_expr"] == winner["gamma_expr"]
    with pytest.raises(FileExistsError):
        script.confirm(args)


def test_fresh_reference_rejects_reverse_complement_leakage(tmp_path, monkeypatch):
    import numpy as np
    script = search_script()
    existing = np.zeros((1, 200), dtype=np.int8)
    monkeypatch.setattr(script, "load_experiment_assets", lambda *a: (None, None, {"train": existing}, {}, "cpu"))
    path = tmp_path / "reference.npz"
    np.savez_compressed(path, sequences=np.vstack([np.full(200, 3, dtype=np.int8), np.ones(200, dtype=np.int8)]))
    config = {"checkpoints": ["unused"], "raw_dir": "unused", "fbd_checkpoint": "unused"}
    with pytest.raises(ValueError, match="overlaps"):
        script.fresh_reference(path, config)
