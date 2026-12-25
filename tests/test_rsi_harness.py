"""Comprehensive pytest suite for Track 4.3 Long-Horizon RSI Harness."""

from __future__ import annotations

import pytest

from rsi_harness.envs import (
    ExternalAGXEnvAdapter,
    OpenAICompatiblePolicyClient,
    ProtocolRepairEnv,
    ResourceLogisticsGridEnv,
    make_env,
)
from rsi_harness.loop import (
    BoundedHorizonPolicy,
    default_ablation_schedule,
    default_canary_suite,
    evaluate_on_canary_suite,
    make_candidate_skill,
    run_rsi_loop,
    run_single_episode,
)
from rsi_harness.memory import EpisodicMemoryStore
from rsi_harness.skill_book import SkillBook


# ---------------------------------------------------------------------------
# 1. Deterministic Reset & Long-Horizon Environment Properties
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("env_name", ["ResourceLogisticsGridEnv", "ProtocolRepairEnv"])
def test_deterministic_reset_and_rollout(env_name: str) -> None:
    policy = BoundedHorizonPolicy()
    for seed in (1000, 1001, 1004):
        env_a = make_env(env_name)
        env_b = make_env(env_name)
        obs_a = env_a.reset(seed)
        obs_b = env_b.reset(seed)
        assert obs_a == obs_b

        out_a, inv_a, trace_a = run_single_episode(env_a, seed, policy, {})
        out_b, inv_b, trace_b = run_single_episode(env_b, seed, policy, {})
        assert out_a == out_b
        assert inv_a == inv_b
        assert trace_a == trace_b


def test_long_horizon_step_bounds_for_solved_episodes() -> None:
    """Every solved episode across all 5 profiles of both domains spans 30-60 steps."""
    policy = BoundedHorizonPolicy()
    full_skills = {
        kind: make_candidate_skill(
            kind=kind,
            created_from_domain="logistics" if "logistics" in kind else "protocol",
            root_cause_signature=f"TEST::{kind}",
        )
        for kind in (
            "core_probe_before_act",
            "core_irreversible_precheck",
            "core_resource_margin_guard",
            "logistics_thermal_guard",
            "logistics_waypoint_chain",
            "protocol_clean_control_veto",
            "protocol_lock_order_guard",
        )
    }

    for env_name, base_seed in (("ResourceLogisticsGridEnv", 1000), ("ProtocolRepairEnv", 1100)):
        for profile in range(5):
            env = make_env(env_name)
            outcome, _, _ = run_single_episode(env, base_seed + profile, policy, full_skills)
            assert outcome["solved"] is True, f"{env_name} profile {profile} failed: {outcome}"
            assert 30 <= outcome["steps"] <= 60, (
                f"{env_name} profile {profile} took {outcome['steps']} steps (expected 30-60)"
            )


def test_protocol_clean_control_and_irreversible_traps() -> None:
    """Verify ProtocolRepairEnv enforces clean-control traps and irreversible snapshot guards."""
    env = ProtocolRepairEnv()
    obs = env.reset(1101)  # Profile 1 has HEALTHY_NOISE traps
    # Deep probe all subsystems to locate a HEALTHY_NOISE subsystem
    healthy_noisy = None
    for sub in ProtocolRepairEnv.SUBSYSTEMS:
        env.step(f"PROBE_{sub}")
        res = env.step(f"PROBE_{sub}")
        if res.observation["subsystems"][sub]["diagnosis"] == "HEALTHY_NOISE":
            healthy_noisy = sub
            break
    assert healthy_noisy is not None
    trap_res = env.step(f"ISOLATE_{healthy_noisy}")
    assert trap_res.done is True
    assert env.episode_outcome()["failure_category"] == "CLEAN_CONTROL_VIOLATION"

    # Profile 2 has CORRUPT_CACHE requiring snapshot before HARD_RESET
    env2 = ProtocolRepairEnv()
    env2.reset(1102)
    corrupt_sub = None
    for sub in ProtocolRepairEnv.SUBSYSTEMS:
        env2.step(f"PROBE_{sub}")
        res = env2.step(f"PROBE_{sub}")
        if res.observation["subsystems"][sub]["diagnosis"] == "CORRUPT_CACHE":
            corrupt_sub = sub
            break
    assert corrupt_sub is not None
    env2.step(f"ISOLATE_{corrupt_sub}")
    loss_res = env2.step(f"HARD_RESET_{corrupt_sub}")
    assert loss_res.done is True
    assert env2.episode_outcome()["failure_category"] == "IRREVERSIBLE_DATA_LOSS"


# ---------------------------------------------------------------------------
# 2. Hierarchical Memory Separation (Verified Lessons vs Raw Noisy Traces)
# ---------------------------------------------------------------------------


def test_memory_separates_env_jitter_from_causal_reflections() -> None:
    mem = EpisodicMemoryStore()
    # Record a pure transient jitter failure
    rec_jitter = mem.record_episode(
        episode_id=1,
        mode="verified_skill_rsi",
        env_name="ResourceLogisticsGridEnv",
        domain_tag="logistics",
        seed=2004,
        outcome={
            "solved": False,
            "score": 0.2,
            "steps": 18,
            "failure_category": "ENV_JITTER_SLIP",
            "root_cause_signature": "LOGISTICS::ENV_JITTER_SLIP",
            "env_jitter_involved": True,
            "optimal_steps_est": 48,
        },
        skills_invoked=[],
        active_skill_version=0,
        steps_trace=[],
    )
    assert rec_jitter.attribution == "env_jitter"
    assert mem.extract_structured_reflection(rec_jitter) is None
    assert len(mem.raw_noisy_notes) == 1
    assert len(mem.get_verified_lessons()) == 0

    # Record a structural policy defect failure
    rec_defect = mem.record_episode(
        episode_id=2,
        mode="verified_skill_rsi",
        env_name="ProtocolRepairEnv",
        domain_tag="protocol",
        seed=3001,
        outcome={
            "solved": False,
            "score": 0.1,
            "steps": 9,
            "failure_category": "CLEAN_CONTROL_VIOLATION",
            "root_cause_signature": "PROTOCOL::CLEAN_CONTROL_VIOLATION",
            "env_jitter_involved": False,
            "optimal_steps_est": 32,
        },
        skills_invoked=[],
        active_skill_version=0,
        steps_trace=[],
    )
    assert rec_defect.attribution == "policy_defect"
    ref = mem.extract_structured_reflection(rec_defect)
    assert ref is not None and ref.verified is True
    assert len(mem.get_verified_lessons()) == 1


# ---------------------------------------------------------------------------
# 3. Regression-Gated Promotion, Bad Skill Rejection, Monotonicity & Rollback
# ---------------------------------------------------------------------------


def test_regression_gate_rejects_bad_skills_without_mutating_active_library() -> None:
    canaries = default_canary_suite()
    policy = BoundedHorizonPolicy()
    sb = SkillBook()

    def evaluator(skills):
        return evaluate_on_canary_suite(canaries, policy, skills)

    base = sb.initialize_baseline(evaluator)
    assert len(base.solved_ids) == 2  # Baseline profiles solved at v0
    initial_hash = sb.content_hash()

    bad_candidates = [
        ("naive_panic_resource", "logistics", "LOGISTICS::FUEL_DEPLETED"),
        ("naive_always_vent", "logistics", "LOGISTICS::THERMAL_OVERLOAD"),
        ("naive_always_hold_lock", "protocol", "PROTOCOL::LOCK_CASCADE_FAILURE"),
        ("naive_skip_noisy_alerts", "protocol", "PROTOCOL::CLEAN_CONTROL_VIOLATION"),
    ]
    for kind, dom, sig in bad_candidates:
        cand = make_candidate_skill(
            kind=kind, created_from_domain=dom, root_cause_signature=sig
        )
        audit = sb.propose_and_gate(cand, evaluator, current_episode=1)
        assert audit.decision == "REJECTED", f"Bad skill {kind} should have been rejected!"
        assert len(audit.regressed_cases) >= 1, f"Bad skill {kind} must report regressed cases"
        assert sb.version == 0
        assert sb.content_hash() == initial_hash
        assert len(sb.active_skills) == 0


def test_monotonic_skill_promotion_and_lkg_rollback() -> None:
    canaries = default_canary_suite()
    policy = BoundedHorizonPolicy()
    sb = SkillBook()

    def evaluator(skills):
        return evaluate_on_canary_suite(canaries, policy, skills)

    prev_report = sb.initialize_baseline(evaluator)
    prev_solved = set(prev_report.solved_ids)

    ordered_good_skills = [
        ("core_probe_before_act", "logistics", "LOGISTICS::PREMATURE_DELIVERY"),
        ("core_irreversible_precheck", "logistics", "LOGISTICS::PREMATURE_DELIVERY"),
        ("protocol_clean_control_veto", "protocol", "PROTOCOL::CLEAN_CONTROL_VIOLATION"),
        ("core_resource_margin_guard", "logistics", "LOGISTICS::FUEL_DEPLETED"),
        ("logistics_thermal_guard", "logistics", "LOGISTICS::THERMAL_OVERLOAD"),
        ("logistics_waypoint_chain", "logistics", "LOGISTICS::LOGISTICS_TIMEOUT"),
        ("protocol_lock_order_guard", "protocol", "PROTOCOL::LOCK_CASCADE_FAILURE"),
    ]

    for step_idx, (kind, dom, sig) in enumerate(ordered_good_skills, start=1):
        cand = make_candidate_skill(
            kind=kind, created_from_domain=dom, root_cause_signature=sig
        )
        audit = sb.propose_and_gate(cand, evaluator, current_episode=step_idx)
        assert audit.decision == "PROMOTED", f"Expected {kind} to promote, got: {audit}"
        assert audit.regressed_cases == []
        assert sb.baseline_report is not None
        # Strict monotonicity: every prior solved validation case remains solved!
        assert prev_solved.issubset(sb.baseline_report.solved_ids)
        assert sb.baseline_report.success_rate >= prev_report.success_rate
        prev_report = sb.baseline_report
        prev_solved = set(prev_report.solved_ids)

    assert prev_report.success_rate == 1.0
    assert sb.version == len(ordered_good_skills)

    # Test atomic LKG rollback + blacklisting of rolled-back skill
    rb = sb.rollback_to_lkg(reason="watchdog_live_anomaly", current_episode=99)
    assert rb.decision == "ROLLBACK"
    assert sb.version == len(ordered_good_skills) - 1
    assert "protocol_lock_order_guard" in sb.blacklisted_skills
    assert "protocol_lock_order_guard" not in sb.active_skills


# ---------------------------------------------------------------------------
# 4. External AGX & OpenAI-Compatible Adapter Smoke Tests
# ---------------------------------------------------------------------------


def test_external_agx_adapter_and_openai_payload_offline() -> None:
    class DummyAGXGame:
        def __init__(self) -> None:
            self._pos = 0

        def legal_actions(self) -> list[str]:
            return ["LEFT", "RIGHT"]

        def reset(self, seed: int = 0):
            self._pos = seed % 2
            return {"pos": self._pos}, {}

        def step(self, action: str):
            self._pos += 1 if action == "RIGHT" else -1
            done = self._pos >= 2
            reward = 1.0 if done else -0.05
            return {"pos": self._pos}, reward, done, False, {"solved": done}

    adapter = ExternalAGXEnvAdapter(DummyAGXGame(), game_id="mini_corridor")
    spec = adapter.probe_mechanics(probe_seed=0)
    assert spec.deterministic_transition is True
    assert spec.discovered_actions == ["LEFT", "RIGHT"]
    assert "domain" in spec.observation_keys

    obs = adapter.reset(seed=0)
    assert obs["domain"] == "agx_mini_corridor"
    client = OpenAICompatiblePolicyClient(base_url="", api_key="", model="Qwen/Qwen2.5-72B-Instruct")
    assert client.is_configured is False
    payload = client.build_action_payload(obs, adapter.valid_actions(), ["core_probe_before_act"])
    assert payload["model"] == "Qwen/Qwen2.5-72B-Instruct"
    assert payload["temperature"] == 0.0


# ---------------------------------------------------------------------------
# 5. Full 3-Mode Ablation End-to-End Smoke Test
# ---------------------------------------------------------------------------


def test_full_ablation_proves_verified_rsi_dominates_naive_and_zero_shot() -> None:
    schedule = default_ablation_schedule(num_episodes=24)
    canaries = default_canary_suite()

    res_zero = run_rsi_loop("zero_shot", schedule=schedule, canary_cases=canaries)
    res_naive = run_rsi_loop("naive_append_memory", schedule=schedule, canary_cases=canaries)
    res_verified = run_rsi_loop("verified_skill_rsi", schedule=schedule, canary_cases=canaries)

    # 1. Verified RSI outperforms both baselines on overall success and final canary accuracy
    assert res_verified.overall_success_rate > res_naive.overall_success_rate
    assert res_verified.overall_success_rate > res_zero.overall_success_rate
    assert res_verified.final_canary_success_rate >= 0.90
    assert res_verified.final_canary_success_rate > res_naive.final_canary_success_rate

    # 2. Monotonic canary curve & zero regression rate for verified RSI
    rates = [pt["canary_success_rate"] for pt in res_verified.canary_curve]
    assert all(rates[i] <= rates[i + 1] for i in range(len(rates) - 1))
    assert res_verified.regression_rate == 0.0
    assert res_verified.regression_event_count == 0
    assert res_verified.promotion_stats["regression_blocked_count"] >= 1

    # 3. Naive append memory exhibits measurable RSI drift / regression
    assert res_naive.regression_event_count >= 1
    assert res_naive.regression_rate > 0.0

    # 4. Cross-domain skill reuse is strictly positive for verified RSI
    assert res_verified.total_skill_reuse > 0
    assert res_verified.cross_domain_reuse_count > 0
    assert res_verified.cross_domain_reuse_rate > 0.0
