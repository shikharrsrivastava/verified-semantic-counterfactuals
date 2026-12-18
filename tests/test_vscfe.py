"""Unit and reproduction tests verifying all proposal equations & pilot data."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vscfe.classifier import analyze_logits, preprocess_for_resnet, standardize_square_frame
from vscfe.config import AuditConfig, BetaDecisionConfig, BudgetConfig
from vscfe.cub import (
    load_binary_mask,
    partition_dev_and_eval_sources,
    pick_eligible_species_representatives,
    screen_runner_up_pairs,
    summarize_breast_annotations,
)
from vscfe.decision_rules import (
    BaseEditorPolicy,
    ConstrainedEditorPolicy,
    FixedAllocationPolicy,
    SequentialAllocationPolicy,
    TrialObservation,
    VisualSelectionPolicy,
    beta_posterior_prob_gt,
    can_still_pass,
)
from vscfe.evaluation import (
    aggregate_method_metrics,
    compute_source_metrics,
    run_shared_audit,
)
from vscfe.verification import (
    HeuristicVisualVerifier,
    VisualVerdict,
    colour_fraction_hsv,
    export_blinded_review_manifest,
    masked_gray_ssim,
    outside_rgb_drift,
)


def test_preliminary_image605_matches_proposal_page3():
    art = REPO_ROOT / "artifacts/preliminary"
    data = np.load(art / "preliminary_arrays.npz")
    pilot_logits = data["pilot605_logits"]
    src_idx = int(data["source_class_idx"])
    tgt_idx = int(data["target_class_idx"])
    seeds = [int(s) for s in data["seeds"]]

    orig = np.asarray(Image.open(art / "image605_original.png").convert("RGB"))
    mask = np.asarray(Image.open(art / "image605_mask.png").convert("L")) > 0
    assert int(mask.sum()) == 2501

    images = [orig] + [
        np.asarray(Image.open(art / f"image605_seed_{s}.png").convert("RGB"))
        for s in seeds
    ]

    expected_ranks = [4, 3, 2, 3]
    expected_probs = [0.41, 1.72, 1.29, 0.98]
    expected_red = [0.00, 0.44, 0.08, 0.12]
    expected_ssim = [1.000, 0.106, 0.280, 0.100]

    for img, logits, erank, eprob, ered, essim in zip(
        images, pilot_logits, expected_ranks, expected_probs, expected_red, expected_ssim
    ):
        res = analyze_logits(logits, src_idx, tgt_idx)
        assert res.target_rank == erank
        assert not res.is_target_flip
        assert round(100.0 * res.target_prob, 2) == eprob
        assert round(100.0 * colour_fraction_hsv(img, mask, "red"), 2) == ered
        assert round(masked_gray_ssim(orig, img, mask), 3) == essim
    assert outside_rgb_drift(orig, orig, mask) == 0.0


def test_cub_annotation_counts_and_screen73():
    art = REPO_ROOT / "artifacts/preliminary"
    data = np.load(art / "preliminary_arrays.npz")
    table = data["cub_train_breast_table"]
    scores = data["screen73_logits"]
    names = json.loads((art / "cub_class_names.json").read_text(encoding="utf-8"))

    s3 = summarize_breast_annotations(table, min_certainty=3)
    assert s3["meta"]["total_training_photos"] == 5994
    assert s3["meta"]["visible_breast_point"] == 5573
    assert s3["yellow"]["solid"] == 451
    assert s3["red"]["solid"] == 136

    s4 = summarize_breast_annotations(table, min_certainty=4)
    assert s4["yellow"]["solid"] == 326
    assert s4["red"]["solid"] == 104

    ids = pick_eligible_species_representatives(table)
    assert len(ids) == 73
    correct2, pairs2 = screen_runner_up_pairs(table, ids, scores, names, support=3, top_k=2)
    assert correct2 == 73
    assert len(pairs2) == 3

    correct5, pairs5 = screen_runner_up_pairs(table, ids, scores, names, support=3, top_k=5)
    assert correct5 == 73
    assert len(pairs5) == 10


def test_beta_posterior_matches_proposal_page5():
    # Exact values cited on Proposal Page 5: 93.75% for 3/3 and 68.75% for 2/3
    assert np.isclose(beta_posterior_prob_gt(3, 3, 0.50), 0.9375, atol=1e-12)
    assert np.isclose(beta_posterior_prob_gt(2, 3, 0.50), 0.6875, atol=1e-12)
    assert np.isclose(beta_posterior_prob_gt(0, 0, 0.50), 0.50, atol=1e-12)


def test_sequential_early_accept_and_futility_stop():
    budget = BudgetConfig(total_calls=12, fixed_search_calls=4, fixed_repeat_calls=6, fixed_control_calls=2)
    rule = BetaDecisionConfig()
    seq = SequentialAllocationPolicy(budget, rule, use_controls=True, use_early_stopping=True)

    # Case 1: Clean reliable edit -> 1 search hit + 3/3 repeats + 2/2 clean controls = 6 calls!
    def clean_runner(rid: str, seed: int, mode: str) -> TrialObservation:
        is_ctrl = mode == "control"
        return TrialObservation(
            call_index=0,
            phase="",
            recipe_id=rid,
            seed=seed,
            is_control=is_ctrl,
            visual_verdict=VisualVerdict.VALID,
            target_flip=not is_ctrl,
            target_score=5.0 if not is_ctrl else 0.0,
            prompt_mode=mode,
        )

    out = seq.run(1, ["breast_red"], clean_runner)
    assert out.accepted and not out.abstained
    assert out.calls_used == 6
    assert out.valid_repeats == 3 and out.repeat_hits == 3
    assert out.valid_controls == 2 and out.control_hits == 0
    assert out.stop_reason == "early_stop_accepted"

    # Case 2: Control flips -> immediate futility stop
    def control_flip_runner(rid: str, seed: int, mode: str) -> TrialObservation:
        return TrialObservation(
            call_index=0,
            phase="",
            recipe_id=rid,
            seed=seed,
            is_control=(mode == "control"),
            visual_verdict=VisualVerdict.VALID,
            target_flip=True,
            target_score=6.0,
            prompt_mode=mode,
        )

    out_ctrl = seq.run(2, ["breast_red"], control_flip_runner)
    assert not out_ctrl.accepted and out_ctrl.abstained
    assert out_ctrl.stop_reason == "early_stop_futility"
    assert out_ctrl.calls_used < 12


def test_fixed_allocation_excludes_discovery_and_respects_cap():
    budget = BudgetConfig(total_calls=12, fixed_search_calls=4, fixed_repeat_calls=6, fixed_control_calls=2)
    fixed = FixedAllocationPolicy(budget, BetaDecisionConfig(), use_controls=True)

    def runner(rid: str, seed: int, mode: str) -> TrialObservation:
        is_ctrl = mode == "control"
        return TrialObservation(
            call_index=0,
            phase="",
            recipe_id=rid,
            seed=seed,
            is_control=is_ctrl,
            visual_verdict=VisualVerdict.VALID,
            target_flip=not is_ctrl,
            target_score=4.0,
            prompt_mode=mode,
        )

    out = fixed.run(10, ["crown_red"], runner, base_seed=500)
    assert out.accepted
    assert out.calls_used == 12
    assert out.valid_repeats == 6 and out.repeat_hits == 6
    assert out.valid_controls == 2 and out.control_hits == 0
    search_seeds = {t.seed for t in out.trace if t.phase == "search"}
    repeat_seeds = {t.seed for t in out.trace if t.phase == "repeat"}
    assert search_seeds.isdisjoint(repeat_seeds)


def test_metrics_undefined_and_unclear_bounds():
    # V = 0 -> repeatability and specificity gap must be None
    t_zero = [
        TrialObservation(1, "audit", "r", 1, False, VisualVerdict.INVALID, True, 5.0),
        TrialObservation(2, "audit", "r", 2, False, VisualVerdict.INVALID, False, 1.0),
    ]
    c_ok = [
        TrialObservation(3, "audit", "r", 3, True, VisualVerdict.VALID, False, 0.5),
    ]
    m0 = compute_source_metrics(1, "r", "constrained", t_zero, c_ok)
    assert m0.repeatability is None
    assert m0.specificity_gap is None
    assert m0.raw_target_hits == 1

    # Unclear trials bracket conditional repeatability
    t_unc = [
        TrialObservation(1, "audit", "r", 1, False, VisualVerdict.VALID, True, 5.0),
        TrialObservation(2, "audit", "r", 2, False, VisualVerdict.VALID, False, 1.0),
        TrialObservation(3, "audit", "r", 3, False, VisualVerdict.UNCLEAR, False, 2.0),
    ]
    m1 = compute_source_metrics(2, "r", "constrained", t_unc, c_ok)
    assert np.isclose(m1.repeatability, 0.5)
    lo, hi = m1.repeatability_bounds_with_unclear
    assert np.isclose(lo, 1 / 3)
    assert np.isclose(hi, 2 / 3)


def test_disjoint_dev_eval_split():
    dev, ev = partition_dev_and_eval_sources(list(range(1, 201)), dev_fraction=0.25)
    assert len(dev) == 50 and len(ev) == 150
    assert set(dev).isdisjoint(ev)


def test_sequential_full_first_round_stops_after_round_with_early_hit():
    budget = BudgetConfig(total_calls=12, fixed_search_calls=4, fixed_repeat_calls=6, fixed_control_calls=2)
    seq = SequentialAllocationPolicy(
        budget, BetaDecisionConfig(), use_controls=True, use_early_stopping=True, full_first_round=True
    )

    def runner(rid: str, seed: int, mode: str) -> TrialObservation:
        if mode == "control":
            return TrialObservation(0, "", rid, seed, True, VisualVerdict.VALID, False, 0.0, mode)
        # Only recipe r0 succeeds in search; r1 and r2 fail in round 1
        hit = rid == "r0"
        return TrialObservation(0, "", rid, seed, False, VisualVerdict.VALID, hit, 5.0 if hit else 0.0, mode)

    out = seq.run(1, ["r0", "r1", "r2"], runner, base_seed=100)
    search_calls = [t for t in out.trace if t.phase == "search"]
    assert len(search_calls) == 3
    assert out.accepted
    assert out.selected_recipe_id == "r0"
    assert out.valid_repeats == 3 and out.repeat_hits == 3
    assert out.valid_controls == 2 and out.control_hits == 0
    assert out.calls_used == 8  # 3 search + 3 repeats + 2 controls


def test_sequential_excludes_discovery_and_counts_unclear_against_budget():
    budget = BudgetConfig(total_calls=12, fixed_search_calls=4, fixed_repeat_calls=6, fixed_control_calls=2)
    seq = SequentialAllocationPolicy(budget, BetaDecisionConfig(), use_controls=True, use_early_stopping=True)

    call_counter = {"n": 0}

    def runner(rid: str, seed: int, mode: str) -> TrialObservation:
        call_counter["n"] += 1
        idx = call_counter["n"]
        if idx == 1:
            # Discovery hit
            return TrialObservation(0, "", rid, seed, False, VisualVerdict.VALID, True, 6.0, mode)
        if mode == "control":
            return TrialObservation(0, "", rid, seed, True, VisualVerdict.VALID, False, 0.0, mode)
        # Make the first 4 repeat attempts UNCLEAR -> they consume budget without counting as valid
        if idx in (2, 4, 6, 7):
            return TrialObservation(0, "", rid, seed, False, VisualVerdict.UNCLEAR, True, 4.0, mode)
        return TrialObservation(0, "", rid, seed, False, VisualVerdict.VALID, True, 5.0, mode)

    out = seq.run(7, ["breast_red"], runner, base_seed=200)
    search_seeds = {t.seed for t in out.trace if t.phase == "search"}
    repeat_seeds = {t.seed for t in out.trace if t.phase == "repeat"}
    assert search_seeds.isdisjoint(repeat_seeds)
    # 1 search + 2 valid controls + 4 unclear repeats + 3 valid repeats = 10 calls
    assert out.calls_used == 10
    assert out.valid_repeats == 3 and out.repeat_hits == 3
    assert out.accepted


def test_shared_audit_isolated_and_frozen():
    budget = BudgetConfig()
    pol_a = BaseEditorPolicy(budget)
    pol_b = ConstrainedEditorPolicy(budget)

    def op_runner(rid: str, seed: int, mode: str) -> TrialObservation:
        return TrialObservation(0, "", rid, seed, False, VisualVerdict.VALID, True, 5.0, mode)

    out_a = pol_a.run(5, ["r1"], op_runner, base_seed=1000)
    out_b = pol_b.run(5, ["r1"], op_runner, base_seed=1000)
    frozen = {pol_a.name: [out_a], pol_b.name: [out_b]}

    audit_calls = []

    def audit_runner(src_id: int, rid: str, seed: int, mode: str) -> TrialObservation:
        audit_calls.append((src_id, rid, seed, mode))
        assert seed >= AuditConfig().audit_seed_offset
        return TrialObservation(0, "audit", rid, seed, mode == "control", VisualVerdict.VALID, mode != "control", 4.0, mode)

    cache = run_shared_audit(frozen, audit_runner, AuditConfig(target_trials=8, control_trials=4))
    # Distinct keys: (5, 'r1', 'direct') and (5, 'r1', 'constrained') -> 2 * 12 = 24 calls
    assert len(audit_calls) == 24
    summary_a = aggregate_method_metrics(pol_a.name, frozen[pol_a.name], cache)
    assert summary_a.accepted_requests == 1
    assert np.isclose(summary_a.mean_repeatability, 1.0)
    assert np.isclose(summary_a.mean_specificity_gap, 1.0)


def test_verification_mask_dtypes_and_heuristic_verifier():
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    img[8:24, 8:24] = [220, 20, 20]  # red square
    mask_bool = np.zeros((32, 32), dtype=bool)
    mask_bool[8:24, 8:24] = True
    mask_01 = mask_bool.astype(np.uint8)
    mask_255 = mask_01 * 255

    f_bool = colour_fraction_hsv(img, mask_bool, "red")
    f_01 = colour_fraction_hsv(img, mask_01, "red")
    f_255 = colour_fraction_hsv(img, mask_255, "red")
    assert np.isclose(f_bool, 1.0)
    assert np.isclose(f_01, f_bool)
    assert np.isclose(f_255, f_bool)

    orig = np.zeros((32, 32, 3), dtype=np.uint8)
    orig[8:24, 8:24] = [230, 210, 40]  # yellow square
    verifier = HeuristicVisualVerifier()
    # Uniform colour edit gives valid colour but low gray variance SSIM inside flat synthetic block;
    # test outside drift rejection directly
    drifted = orig.copy()
    drifted[0:6, 0:6] = 255
    res_drift = verifier.verify(orig, drifted, mask_bool, "yellow", "red", is_control=False)
    assert res_drift.verdict == VisualVerdict.INVALID
    assert res_drift.reason == "outside_region_drift"

    res_ctrl = verifier.verify(orig, orig, mask_bool, "yellow", "red", is_control=True)
    assert res_ctrl.verdict == VisualVerdict.VALID


def test_load_binary_mask_matches_square_fit(tmp_path: Path):
    # Non-square 120x80 mask with a centered square region
    raw_mask = Image.new("L", (120, 80), 0)
    for y in range(20, 60):
        for x in range(40, 80):
            raw_mask.putpixel((x, y), 255)
    mask_path = tmp_path / "nonsquare_mask.png"
    raw_mask.save(mask_path)

    loaded = load_binary_mask(mask_path, target_size=(80, 80))
    assert loaded.shape == (80, 80)
    # Center-cropped 80x80 preserves the 40x40 centered box (indices 20:60)
    assert loaded[20:60, 20:60].all()
    assert not loaded[:15, :].any()


def test_blinded_human_review_export_hides_private_fields(tmp_path: Path):
    records = [
        {
            "source_image_path": f"src_{i}.png",
            "edited_image_path": f"edit_{i}.png",
            "requested_edit_text": "Turn breast red",
            "source_id": i,
            "method": "sequential_allocation",
            "recipe_id": "breast_red",
            "seed": 1000 + i,
            "is_control": i % 2 == 0,
            "target_flip": True,
            "operational_verdict": "valid",
        }
        for i in range(10)
    ]
    blind_csv, key_csv = export_blinded_review_manifest(
        records, tmp_path / "blind.csv", seed=123, max_pairs=5
    )
    blind_text = blind_csv.read_text(encoding="utf-8")
    key_text = key_csv.read_text(encoding="utf-8")
    assert "sequential_allocation" not in blind_text
    assert "target_flip" not in blind_text
    assert "is_control" not in blind_text
    assert len(blind_text.strip().splitlines()) == 6  # header + 5 sampled rows
    assert "sequential_allocation" in key_text
    assert len(key_text.strip().splitlines()) == 6


def test_preprocessing_consistency_and_budget_validation():
    img = Image.new("RGB", (500, 375), (120, 140, 160))
    framed = standardize_square_frame(img, size=384)
    assert framed.size == (384, 384)
    tensor = preprocess_for_resnet(framed, input_size=288)
    assert tensor.shape == (3, 288, 288)
    assert tensor.dtype == np.float32

    try:
        BudgetConfig(total_calls=12, fixed_search_calls=4, fixed_repeat_calls=4, fixed_control_calls=2)
    except ValueError:
        pass
    else:
        raise AssertionError("BudgetConfig should reject split sums != total_calls")
