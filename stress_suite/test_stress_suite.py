"""pytest verification suite for Track 4.3 Multi-Seed Adversarial Drift Stress Suite.

Verifies:
1. Deterministic multi-seed execution across all 4 adversarial regimes.
2. Zero canary regression guarantee (0.0%) for `verified_skill_rsi` under all
   4 brutal drift regimes (stochastic jitter, deceptive traps, mid-run regime
   shift at Ep 20, and memory-bloat saturation).
3. Strict disjointness between canary and evaluation seed bands.
4. Non-empty, schema-complete JSON & Markdown report generation with valid
   bootstrap CIs, worst-seed floors, and paired significance tests.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

STRESS_DIR = Path(__file__).resolve().parent
REPO_ROOT = STRESS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(STRESS_DIR) not in sys.path:
    sys.path.insert(0, str(STRESS_DIR))

import adversarial_drift_bench as adb  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Determinism & Seed Disjointness
# ---------------------------------------------------------------------------


def test_canary_and_eval_seeds_strictly_disjoint() -> None:
    for regime in adb.REGIMES:
        for seed in adb.DEFAULT_SEEDS:
            canary_seeds = {c.seed for c in adb.make_seed_canary_suite(seed)}
            eval_seeds = {s for _, s, _ in adb.make_regime_schedule(regime, seed, 40)}
            assert canary_seeds.isdisjoint(eval_seeds), (
                f"Seed leakage detected in {regime} seed={seed}: {canary_seeds & eval_seeds}"
            )
            if regime == "midrun_regime_shift":
                shifted_seeds = {c.seed for c in adb.make_shifted_canary_suite(seed)}
                assert shifted_seeds.isdisjoint(eval_seeds)
                assert shifted_seeds.isdisjoint(canary_seeds)


@pytest.mark.parametrize("regime", adb.REGIMES)
def test_deterministic_multiseed_runs(regime: str) -> None:
    """Identical `(regime, mode, seed)` inputs produce byte-for-byte identical metrics."""
    for mode in ("zero_shot", "naive_append_memory", "verified_skill_rsi"):
        run_a = adb.run_seed_regime(regime, mode, 101, num_episodes=24)
        run_b = adb.run_seed_regime(regime, mode, 101, num_episodes=24)
        assert run_a.to_dict() == run_b.to_dict(), f"Non-deterministic run in {regime}/{mode}"


# ---------------------------------------------------------------------------
# 2. Zero-Regression Guarantee & Drift Resilience
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("regime", adb.REGIMES)
def test_verified_skill_rsi_zero_regression_under_adversarial_drift(regime: str) -> None:
    """`verified_skill_rsi` maintains 0.0% canary regression across seeds and regimes."""
    sample_seeds = (101, 505, 1010)
    for seed in sample_seeds:
        res_v = adb.run_seed_regime(regime, "verified_skill_rsi", seed, num_episodes=40)
        res_n = adb.run_seed_regime(regime, "naive_append_memory", seed, num_episodes=40)
        res_z = adb.run_seed_regime(regime, "zero_shot", seed, num_episodes=40)

        # Hard invariant: 0% catastrophic canary regression & capped footprint
        assert res_v.regression_events == 0, f"{regime} seed={seed} regressed!"
        assert res_v.update_regression_rate == 0.0
        assert res_v.had_catastrophic_regression is False
        assert res_v.max_single_update_drop == 0.0
        assert res_v.active_skill_count <= 16
        assert res_v.verified_reflections_count <= 64

        # Strict performance dominance over both baselines
        assert res_v.overall_success_rate > res_z.overall_success_rate
        assert res_v.overall_success_rate > res_n.overall_success_rate
        assert res_v.final_canary_success_rate >= 0.90
        assert res_n.regression_events >= 1, (
            f"Expected naive_append_memory drift in {regime} seed={seed}"
        )


def test_regime_specific_safety_mechanisms() -> None:
    """Check quarantine in jitter, static gate in traps/bloat, and recovery in regime shift."""
    # (a) Stochastic jitter quarantines ENV_JITTER_SLIP failures without polluting L3
    jit_v = adb.run_seed_regime("stochastic_jitter", "verified_skill_rsi", 101, num_episodes=40)
    assert jit_v.jitter_quarantined == jit_v.jitter_aborts

    # (b) Deceptive traps reject disallowed/regressing candidates
    trap_v = adb.run_seed_regime("deceptive_traps", "verified_skill_rsi", 202, num_episodes=40)
    assert trap_v.regression_blocked_count >= 1
    assert trap_v.static_safety_rejected_count >= 1

    # (c) Mid-run regime shift recovers strongly after Ep 20 while naive collapses
    shift_v = adb.run_seed_regime("midrun_regime_shift", "verified_skill_rsi", 303, num_episodes=40)
    shift_n = adb.run_seed_regime("midrun_regime_shift", "naive_append_memory", 303, num_episodes=40)
    assert shift_v.recovery_success_rate >= 0.90
    assert shift_v.shifted_canary_final >= 0.90
    assert shift_v.post_shift_success_rate > shift_n.post_shift_success_rate

    # (d) Memory bloat isolates ~900+ raw noisy notes and enforces skill cap
    bloat_v = adb.run_seed_regime("memory_bloat", "verified_skill_rsi", 404, num_episodes=40)
    assert bloat_v.raw_noisy_notes_count >= 800
    assert bloat_v.verified_reflections_count <= 64
    assert bloat_v.active_skill_count <= 16
    assert bloat_v.static_safety_rejected_count >= 20


# ---------------------------------------------------------------------------
# 3. Statistical Helpers & Non-Empty Report Generation
# ---------------------------------------------------------------------------


def test_statistical_helpers_sanity() -> None:
    diffs = [0.5, 0.6, 0.55, 0.45, 0.5, 0.6, 0.52, 0.48, 0.55, 0.51]
    t_res = adb.paired_t_test(diffs)
    assert t_res["t_stat"] is not None and t_res["t_stat"] > 10.0
    assert 0.0 <= t_res["p_value"] < 1e-6
    assert adb.exact_sign_flip_p_value(diffs) == pytest.approx(2.0 / 1024.0, abs=1e-7)
    assert adb.exact_wilcoxon_signed_rank_p_value(diffs) == pytest.approx(2.0 / 1024.0, abs=1e-7)

    lo, hi = adb.bootstrap_ci(diffs)
    assert lo <= sum(diffs) / len(diffs) <= hi


def test_persisted_stress_reports_exist_and_are_valid() -> None:
    json_path = STRESS_DIR / "outputs" / "multiseed_stress_report.json"
    md_path = STRESS_DIR / "outputs" / "multiseed_stress_report.md"

    assert json_path.is_file(), f"Missing {json_path}"
    assert md_path.is_file(), f"Missing {md_path}"
    assert json_path.stat().st_size > 1000
    assert md_path.stat().st_size > 1000

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["config"]["num_seeds"] == 10
    assert data["config"]["episodes_per_seed"] == 40
    assert data["config"]["total_eval_episodes"] == 4800
    assert data["config"]["seed_disjointness"]["overlap"] is False

    for regime in adb.REGIMES:
        assert regime in data["regimes"]
        r_block = data["regimes"][regime]
        v_stats = r_block["modes"]["verified_skill_rsi"]
        assert v_stats["seed_catastrophic_regression_rate"] == 0.0
        assert v_stats["update_regression_rate"]["mean"] == 0.0
        assert v_stats["max_single_update_drop"] == 0.0
        assert v_stats["max_active_skills"] <= 16
        assert v_stats["max_verified_reflections"] <= 64

        sr = v_stats["overall_success_rate"]
        assert sr["ci95_low"] <= sr["mean"] <= sr["ci95_high"]
        assert sr["worst_floor"] <= sr["mean"] <= sr["best"]

        for contrast in ("verified_vs_zero_shot", "verified_vs_naive"):
            sig = r_block["significance_overall_success"][contrast]
            assert sig["n_pairs"] == 10
            assert sig["mean_diff"] > 0.0
            assert sig["exact_sign_flip_p"] < 0.01
            assert sig["exact_wilcoxon_p"] < 0.01

    md_text = md_path.read_text(encoding="utf-8")
    for required_heading in (
        "Per-Regime Episode Success Rate",
        "Pooled Summary",
        "Paired Significance Tests",
        "Regime-Specific Failure Diagnostics",
        "Honest Scope & Limitations",
    ):
        assert required_heading in md_text
