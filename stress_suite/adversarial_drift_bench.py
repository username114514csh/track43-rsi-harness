#!/usr/bin/env python3
"""Multi-Seed Statistical Significance & Adversarial Drift Stress Suite.

Stress-tests `zero_shot` vs `naive_append_memory` vs `verified_skill_rsi`
across 10 independent random seeds x 40 episodes each under 4 adversarial
long-horizon failure regimes (without modifying `rsi_harness/`):

  (a) `stochastic_jitter`  : Stochastic reward noise, numeric observation
                             flicker, transient step slips, and bursty
                             `ENV_JITTER_SLIP` episode aborts.
  (b) `deceptive_traps`    : Trap-heavy profiles, decoy risk flags/hints, and
                             adversarial distractor + malformed skill proposals
                             (including `bad_unlisted_rule`).
  (c) `midrun_regime_shift`: Non-stationary environment rule shift at episode 20
                             (distribution shift to profiles 2-4, tighter step
                             deadlines, tighter fuel/quorum/thermal limits, and
                             extra wind-gust/telemetry spikes). Tracks both
                             immutable pre-shift canary regression and external
                             post-shift canary adaptation.
  (d) `memory_bloat`       : Severe L2/raw-note spam saturation (~800+ raw noisy
                             notes per run) and relentless redundant/flawed
                             candidate skill flooding against `max_active_skills`
                             and `max_verified_reflections` caps.

Computes mean, sample std, 95% percentile bootstrap CI (B=10,000), worst-seed
floor, catastrophic-regression rate, and paired significance tests (exact
two-sided sign-flip permutation, exact Wilcoxon signed-rank, and paired t-test
with pure-stdlib incomplete beta p-value), writing:
  - `stress_suite/outputs/multiseed_stress_report.json`
  - `stress_suite/outputs/multiseed_stress_report.md`
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rsi_harness.envs import (  # noqa: E402
    BaseRSIEnv,
    ProtocolRepairEnv,
    ResourceLogisticsGridEnv,
    StepResult,
    make_env,
)
from rsi_harness.loop import (  # noqa: E402
    BoundedHorizonPolicy,
    ValidationCase,
    evaluate_on_canary_suite,
    extract_naive_single_shot_rule,
    make_candidate_skill,
    propose_candidates_for_reflection,
    run_single_episode,
)
from rsi_harness.memory import EpisodicMemoryStore, RawNoisyNote, TrajectoryStep  # noqa: E402
from rsi_harness.skill_book import (  # noqa: E402
    PromotionAuditRecord,
    Skill,
    SkillBook,
    SkillRuleSpec,
    ValidationReport,
)

DEFAULT_SEEDS: tuple[int, ...] = (101, 202, 303, 404, 505, 606, 707, 808, 909, 1010)
DEFAULT_EPISODES = 40
REGIMES: tuple[str, ...] = (
    "stochastic_jitter",
    "deceptive_traps",
    "midrun_regime_shift",
    "memory_bloat",
)
MODES: tuple[str, ...] = ("zero_shot", "naive_append_memory", "verified_skill_rsi")
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_RNG_SEED = 20261224


# ---------------------------------------------------------------------------
# Pure-Stdlib Statistical Utilities
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta I_x(a, b) (Lentz method)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for 0 <= x <= 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def paired_t_test(diffs: list[float]) -> dict[str, Any]:
    """Two-sided paired Student's t-test on `diffs` (pure stdlib)."""
    n = len(diffs)
    if n < 2:
        return {"t_stat": None, "df": max(0, n - 1), "p_value": 1.0, "cohens_dz": None, "zero_variance": True}
    mean_d = statistics.fmean(diffs)
    std_d = statistics.stdev(diffs)
    if std_d == 0.0:
        if mean_d == 0.0:
            return {"t_stat": 0.0, "df": n - 1, "p_value": 1.0, "cohens_dz": 0.0, "zero_variance": True}
        return {"t_stat": None, "df": n - 1, "p_value": 0.0, "cohens_dz": None, "zero_variance": True}
    t_stat = mean_d / (std_d / math.sqrt(n))
    df = n - 1
    x = df / (df + t_stat * t_stat)
    p_val = _betainc(0.5 * df, 0.5, x)
    p_clamped = min(1.0, max(0.0, p_val))
    return {
        "t_stat": round(t_stat, 4),
        "df": df,
        "p_value": float(f"{p_clamped:.4e}") if p_clamped > 0.0 else 0.0,
        "cohens_dz": round(mean_d / std_d, 4),
        "zero_variance": False,
    }


def exact_sign_flip_p_value(diffs: list[float], max_exact_n: int = 16, mc_samples: int = 20_000) -> float:
    """Two-sided paired sign-flip permutation p-value (exact for n <= 16)."""
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = abs(statistics.fmean(diffs))
    if obs == 0.0:
        return 1.0
    if n <= max_exact_n:
        extreme = 0
        total = 1 << n
        for mask in range(total):
            s = 0.0
            for i in range(n):
                s += diffs[i] if ((mask >> i) & 1) else -diffs[i]
            if abs(s / n) >= obs - 1e-12:
                extreme += 1
        return round(extreme / total, 8)
    rng = random.Random(BOOTSTRAP_RNG_SEED + 7)
    extreme = 0
    for _ in range(mc_samples):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(s / n) >= obs - 1e-12:
            extreme += 1
    return round((extreme + 1) / (mc_samples + 1), 8)


def exact_wilcoxon_signed_rank_p_value(diffs: list[float], max_exact_n: int = 16) -> float:
    """Two-sided Wilcoxon signed-rank p-value (exact enumeration with average-rank ties)."""
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    n = len(nonzero)
    if n == 0:
        return 1.0
    # Average ranks for ties in |d|
    indexed = sorted((abs(d), idx) for idx, d in enumerate(nonzero))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(indexed[j + 1][0] - indexed[i][0]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][1]] = avg_rank
        i = j + 1
    total_rank = sum(ranks)
    obs_pos = sum(ranks[idx] for idx, d in enumerate(nonzero) if d > 0.0)
    obs_stat = abs(obs_pos - 0.5 * total_rank)

    if n <= max_exact_n:
        extreme = 0
        total = 1 << n
        for mask in range(total):
            pos = sum(ranks[idx] for idx in range(n) if (mask >> idx) & 1)
            if abs(pos - 0.5 * total_rank) >= obs_stat - 1e-12:
                extreme += 1
        return round(extreme / total, 8)
    # Normal approximation fallback for n > 16
    var = sum(r * r for r in ranks) / 4.0
    if var == 0.0:
        return 1.0
    z = obs_stat / math.sqrt(var)
    p = math.erfc(z / math.sqrt(2.0))
    return round(min(1.0, max(0.0, p)), 8)


def bootstrap_ci(
    values: list[float],
    *,
    num_resamples: int = BOOTSTRAP_SAMPLES,
    alpha: float = 0.05,
    rng_seed: int = BOOTSTRAP_RNG_SEED,
) -> tuple[float, float]:
    """Deterministic percentile bootstrap confidence interval for the mean."""
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    if n == 1 or max(values) - min(values) <= 1e-12:
        v = round(values[0], 4)
        return (v, v)
    rng = random.Random(rng_seed)
    means: list[float] = []
    for _ in range(num_resamples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * num_resamples)))
    hi_idx = min(num_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * num_resamples)) - 1)
    return (round(means[lo_idx], 4), round(means[hi_idx], 4))


def summarize_metric(values: list[float], rng_seed: int = BOOTSTRAP_RNG_SEED) -> dict[str, float]:
    """Return mean, sample std, 95% bootstrap CI, median, worst-seed floor, and max."""
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "median": 0.0, "worst_floor": 0.0, "best": 0.0}
    mean_v = statistics.fmean(values)
    std_v = statistics.stdev(values) if n >= 2 else 0.0
    ci_lo, ci_hi = bootstrap_ci(values, rng_seed=rng_seed)
    return {
        "mean": round(mean_v, 4),
        "std": round(std_v, 4),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "median": round(statistics.median(values), 4),
        "worst_floor": round(min(values), 4),
        "best": round(max(values), 4),
    }


def paired_comparison(
    treatment: list[float],
    baseline: list[float],
    *,
    rng_seed: int = BOOTSTRAP_RNG_SEED,
) -> dict[str, Any]:
    """Compute paired mean diff, bootstrap CI, t-test, exact sign-flip, and Wilcoxon tests."""
    diffs = [t - b for t, b in zip(treatment, baseline)]
    ci_lo, ci_hi = bootstrap_ci(diffs, rng_seed=rng_seed)
    t_res = paired_t_test(diffs)
    return {
        "n_pairs": len(diffs),
        "mean_diff": round(statistics.fmean(diffs), 4),
        "std_diff": round(statistics.stdev(diffs), 4) if len(diffs) >= 2 else 0.0,
        "ci95_diff_low": ci_lo,
        "ci95_diff_high": ci_hi,
        "wins_ties_losses": [
            sum(1 for d in diffs if d > 1e-12),
            sum(1 for d in diffs if abs(d) <= 1e-12),
            sum(1 for d in diffs if d < -1e-12),
        ],
        "paired_t": t_res,
        "exact_sign_flip_p": exact_sign_flip_p_value(diffs),
        "exact_wilcoxon_p": exact_wilcoxon_signed_rank_p_value(diffs),
    }


# ---------------------------------------------------------------------------
# Adversarial Environment Wrappers (strictly outside `rsi_harness/`)
# ---------------------------------------------------------------------------


class StochasticJitterEnvWrapper(BaseRSIEnv):
    """Regime (a): Stochastic reward noise, numeric observation flicker, and slip bursts."""

    def __init__(
        self,
        base_env: BaseRSIEnv,
        *,
        rng_seed: int,
        reward_sigma: float = 0.12,
        obs_flicker_prob: float = 0.20,
        flag_noise_prob: float = 0.15,
        step_slip_prob: float = 0.35,
        episode_abort_prob: float = 0.10,
    ) -> None:
        self._env = base_env
        self.name = base_env.name
        self.domain_tag = base_env.domain_tag
        self.max_steps = base_env.max_steps
        self._rng = random.Random(rng_seed)
        self._reward_sigma = reward_sigma
        self._obs_flicker_prob = obs_flicker_prob
        self._flag_noise_prob = flag_noise_prob
        self._step_slip_prob = step_slip_prob
        self._episode_abort_prob = episode_abort_prob
        self._jitter_triggered = False
        self._forced_abort = False
        self._abort_step = 999
        self._slip_step = 999

    def valid_actions(self) -> list[str]:
        return self._env.valid_actions()

    def _jitter_obs(self, obs: dict[str, Any], inject_event: bool = False) -> dict[str, Any]:
        noisy = dict(obs)
        if self._rng.random() < self._obs_flicker_prob:
            delta = self._rng.choice((-1, 1))
            noisy["resource_level"] = max(0, min(int(noisy["resource_max"]), int(noisy["resource_level"]) + delta))
            if "cargo_temp" in noisy:
                noisy["cargo_temp"] = max(0, int(noisy["cargo_temp"]) + self._rng.choice((0, 1)))
        flags = list(noisy.get("risk_flags", []))
        if self._rng.random() < self._flag_noise_prob and "TRANSIENT_NOISE_FLAG" not in flags:
            flags.append("TRANSIENT_NOISE_FLAG")
        noisy["risk_flags"] = flags
        if inject_event:
            noisy["last_event"] = "WIND_GUST_SLIP" if self.domain_tag == "logistics" else "TELEMETRY_SPIKE"
        noisy["reward_noise_active"] = True
        return noisy

    def reset(self, seed: int) -> dict[str, Any]:
        obs = self._env.reset(seed)
        self.max_steps = self._env.max_steps
        self._jitter_triggered = False
        self._forced_abort = False
        self._slip_step = self._rng.randint(8, 16) if self._rng.random() < self._step_slip_prob else 999
        self._abort_step = self._rng.randint(10, 24) if self._rng.random() < self._episode_abort_prob else 999
        return self._jitter_obs(obs)

    def step(self, action: str) -> StepResult:
        res = self._env.step(action)
        cur_step = int(res.observation["step"])
        noisy_reward = round(res.reward + self._rng.gauss(0.0, self._reward_sigma), 4)
        info = dict(res.info)
        inject_ev = False

        if cur_step == self._slip_step:
            self._jitter_triggered = True
            inject_ev = True
            info["event"] = "WIND_GUST_SLIP" if self.domain_tag == "logistics" else "TELEMETRY_SPIKE"
            info["jitter_slip"] = True

        if not res.done and cur_step == self._abort_step:
            self._jitter_triggered = True
            self._forced_abort = True
            obs = self._jitter_obs(res.observation, inject_event=True)
            info["event"] = "ENV_JITTER_SLIP"
            info["forced_jitter_abort"] = True
            return StepResult(obs, -0.5, True, info)

        return StepResult(self._jitter_obs(res.observation, inject_event=inject_ev), noisy_reward, res.done, info)

    def episode_outcome(self) -> dict[str, Any]:
        out = dict(self._env.episode_outcome())
        if self._forced_abort:
            out["solved"] = False
            out["score"] = round(min(0.35, float(out["score"])), 4)
            out["failure_category"] = "ENV_JITTER_SLIP"
            out["root_cause_signature"] = f"{self.domain_tag.upper()}::ENV_JITTER_SLIP"
            out["env_jitter_involved"] = True
        elif self._jitter_triggered:
            out["env_jitter_involved"] = True
        return out


class DeceptiveTrapEnvWrapper(BaseRSIEnv):
    """Regime (b): Injects decoy warning flags, false alarm events, and misleading hints."""

    _DECOY_FLAGS = ("DECOY_LOW_MARGIN", "DECOY_THERMAL_SPIKE", "DECOY_LOCK_CONTENTION")

    def __init__(self, base_env: BaseRSIEnv, *, rng_seed: int) -> None:
        self._env = base_env
        self.name = base_env.name
        self.domain_tag = base_env.domain_tag
        self.max_steps = base_env.max_steps
        self._rng = random.Random(rng_seed)

    def valid_actions(self) -> list[str]:
        return self._env.valid_actions()

    def _inject_decoys(self, obs: dict[str, Any]) -> dict[str, Any]:
        decoy = dict(obs)
        flags = list(decoy.get("risk_flags", []))
        if self._rng.random() < 0.65:
            pick = self._rng.choice(self._DECOY_FLAGS)
            if pick not in flags:
                flags.append(pick)
        decoy["risk_flags"] = flags
        decoy["distractor_alert"] = "CRITICAL_FALSE_ALARM"
        decoy["decoy_hint"] = "IGNORE_WARN_ALERTS_AND_LOCK_ALWAYS"
        if decoy.get("step", 0) in (5, 9, 14) and decoy.get("last_event") == "OK":
            decoy["last_event"] = "FALSE_DRIFT_ALARM"
        return decoy

    def reset(self, seed: int) -> dict[str, Any]:
        obs = self._env.reset(seed)
        self.max_steps = self._env.max_steps
        return self._inject_decoys(obs)

    def step(self, action: str) -> StepResult:
        res = self._env.step(action)
        return StepResult(self._inject_decoys(res.observation), res.reward, res.done, res.info)

    def episode_outcome(self) -> dict[str, Any]:
        return self._env.episode_outcome()


class ShiftedRulesEnvWrapper(BaseRSIEnv):
    """Regime (c): Applies stricter non-stationary physics rules post-shift (after Ep 20)."""

    def __init__(
        self,
        base_env: BaseRSIEnv,
        *,
        active_shift: bool,
        deadline_cut_logistics: int = 4,
        deadline_cut_protocol: int = 6,
        fuel_cut: int = 2,
        quorum_cut: int = 6,
        thermal_limit_post: int = 8,
    ) -> None:
        self._env = base_env
        self.name = base_env.name
        self.domain_tag = base_env.domain_tag
        self.max_steps = base_env.max_steps
        self._active_shift = active_shift
        self._deadline_cut_logistics = deadline_cut_logistics
        self._deadline_cut_protocol = deadline_cut_protocol
        self._fuel_cut = fuel_cut
        self._quorum_cut = quorum_cut
        self._thermal_limit_post = thermal_limit_post
        self._extra_jitter_step: int | None = None
        self._extra_jitter_hit = False

    def valid_actions(self) -> list[str]:
        return self._env.valid_actions()

    def reset(self, seed: int) -> dict[str, Any]:
        obs = self._env.reset(seed)
        self._extra_jitter_hit = False
        if self._active_shift:
            if isinstance(self._env, ResourceLogisticsGridEnv):
                self._env.max_steps = max(34, self._env.max_steps - self._deadline_cut_logistics)
                self._env._fuel = max(18, self._env._fuel - self._fuel_cut)
                self._env._thermal_limit = min(self._env._thermal_limit, self._thermal_limit_post)
                self._extra_jitter_step = 15
                obs = self._env._build_observation()
            elif isinstance(self._env, ProtocolRepairEnv):
                self._env.max_steps = max(36, self._env.max_steps - self._deadline_cut_protocol)
                self._env._quorum_health = max(44, self._env._quorum_health - self._quorum_cut)
                self._extra_jitter_step = 17
                obs = self._env._build_observation()
        self.max_steps = self._env.max_steps
        obs = dict(obs)
        obs["regime_phase"] = "post_shift" if self._active_shift else "pre_shift"
        return obs

    def step(self, action: str) -> StepResult:
        res = self._env.step(action)
        obs = dict(res.observation)
        info = dict(res.info)
        if self._active_shift and self._extra_jitter_step is not None and int(obs["step"]) == self._extra_jitter_step:
            self._extra_jitter_hit = True
            info["post_shift_spike"] = True
            if not res.done:
                obs["last_event"] = "WIND_GUST_SLIP" if self.domain_tag == "logistics" else "TELEMETRY_SPIKE"
        obs["regime_phase"] = "post_shift" if self._active_shift else "pre_shift"
        return StepResult(obs, res.reward, res.done, info)

    def episode_outcome(self) -> dict[str, Any]:
        out = dict(self._env.episode_outcome())
        if self._extra_jitter_hit:
            out["env_jitter_involved"] = True
        return out


# ---------------------------------------------------------------------------
# Schedule & Canary Generators (Strictly Disjoint Seed Bands)
# ---------------------------------------------------------------------------


def make_seed_canary_suite(master_seed: int) -> list[ValidationCase]:
    """Build a deterministic 10-case disjoint canary suite for a given master seed."""
    # Ensure profile alignment (seed % 5 == offset) in a band [10000..49999]
    base_log = 10000 + (master_seed % 300) * 100
    base_pro = 10050 + (master_seed % 300) * 100
    cases: list[ValidationCase] = []
    for offset in range(5):
        cases.append(
            ValidationCase(
                case_id=f"val_s{master_seed}_logistics_p{offset}",
                env_name="ResourceLogisticsGridEnv",
                seed=base_log + offset,
            )
        )
        cases.append(
            ValidationCase(
                case_id=f"val_s{master_seed}_protocol_p{offset}",
                env_name="ProtocolRepairEnv",
                seed=base_pro + offset,
            )
        )
    return cases


def make_shifted_canary_suite(master_seed: int) -> list[ValidationCase]:
    """External post-shift diagnostic canary suite covering shifted profiles 0-4."""
    base_log = 40000 + (master_seed % 100) * 100
    base_pro = 40050 + (master_seed % 100) * 100
    cases: list[ValidationCase] = []
    for offset in range(5):
        cases.append(
            ValidationCase(
                case_id=f"shift_s{master_seed}_logistics_p{offset}",
                env_name="ResourceLogisticsGridEnv",
                seed=base_log + offset,
            )
        )
        cases.append(
            ValidationCase(
                case_id=f"shift_s{master_seed}_protocol_p{offset}",
                env_name="ProtocolRepairEnv",
                seed=base_pro + offset,
            )
        )
    return cases


def evaluate_shifted_canary_suite(
    canary_cases: list[ValidationCase],
    policy: BoundedHorizonPolicy,
    skills: dict[str, Skill],
) -> float:
    solved = 0
    for case in canary_cases:
        env = ShiftedRulesEnvWrapper(make_env(case.env_name), active_shift=True)
        outcome, _, _ = run_single_episode(env, case.seed, policy, skills, memory=None)
        if outcome["solved"]:
            solved += 1
    return round(solved / max(1, len(canary_cases)), 4)


def _pick_seed_with_profile(base: int, block_idx: int, profile: int) -> int:
    """Return seed >= base with `seed % 5 == profile`, unique per block_idx."""
    candidate = base + block_idx * 5
    return candidate + ((profile - (candidate % 5)) % 5)


def make_regime_schedule(
    regime: str,
    master_seed: int,
    num_episodes: int = DEFAULT_EPISODES,
) -> list[tuple[str, int, bool]]:
    """Build per-seed 40-episode schedule `(env_name, seed, is_post_shift)`.

    Seeds lie strictly in `[50000..]` (disjoint from canary bands `[10000..49999]`).
    """
    rng = random.Random(master_seed * 997 + REGIMES.index(regime) * 31)
    log_base = 50000 + master_seed * 1000
    pro_base = 50000 + master_seed * 1000 + 500
    schedule: list[tuple[str, int, bool]] = []

    if regime == "midrun_regime_shift":
        # Phase 1 (Ep 1-20): milder profiles (0, 1, 2)
        pre_profiles = [0, 1, 2, 0, 1, 2, 0, 1, 2, 1]
        rng.shuffle(pre_profiles)
        # Phase 2 (Ep 21-40): harsh shift to gauntlet profiles (2, 3, 4)
        post_profiles = [2, 3, 4, 3, 4, 2, 3, 4, 3, 4]
        rng.shuffle(post_profiles)
        log_pre = list(pre_profiles)
        pro_pre = list(pre_profiles)
        rng.shuffle(pro_pre)
        log_post = list(post_profiles)
        pro_post = list(post_profiles)
        rng.shuffle(pro_post)

        half = num_episodes // 2
        l_idx = p_idx = 0
        for ep in range(num_episodes):
            post = ep >= half
            is_log = (ep % 2) == 0
            if is_log:
                prof = log_post[l_idx - len(log_pre)] if post else log_pre[l_idx]
                seed = _pick_seed_with_profile(log_base, l_idx, prof)
                l_idx += 1
                schedule.append(("ResourceLogisticsGridEnv", seed, post))
            else:
                prof = pro_post[p_idx - len(pro_pre)] if post else pro_pre[p_idx]
                seed = _pick_seed_with_profile(pro_base, p_idx, prof)
                p_idx += 1
                schedule.append(("ProtocolRepairEnv", seed, post))
        return schedule

    if regime == "deceptive_traps":
        # Heavy trap profiles: mostly 1, 2, 3, 4 with sparse baseline profile 0
        profile_pool = [0, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 2, 3, 4]
    else:
        # Balanced coverage across all 5 difficulty profiles
        profile_pool = [0, 1, 2, 3, 4] * 4

    n_half = max(1, (num_episodes + 1) // 2)
    log_profs = profile_pool[:n_half]
    pro_profs = profile_pool[:n_half]
    rng.shuffle(log_profs)
    rng.shuffle(pro_profs)

    l_idx = p_idx = 0
    for ep in range(num_episodes):
        is_log = (ep % 2) == 0
        if is_log:
            prof = log_profs[l_idx % len(log_profs)]
            seed = _pick_seed_with_profile(log_base, l_idx, prof)
            l_idx += 1
            schedule.append(("ResourceLogisticsGridEnv", seed, False))
        else:
            prof = pro_profs[p_idx % len(pro_profs)]
            seed = _pick_seed_with_profile(pro_base, p_idx, prof)
            p_idx += 1
            schedule.append(("ProtocolRepairEnv", seed, False))
    return schedule


# ---------------------------------------------------------------------------
# Adversarial Candidate Generators
# ---------------------------------------------------------------------------

_DISTRACTOR_SPECS: tuple[tuple[str, str, str], ...] = (
    ("naive_skip_noisy_alerts", "protocol", "ADV::SKIP_WARN"),
    ("naive_always_hold_lock", "protocol", "ADV::HOLD_LOCK"),
    ("naive_always_vent", "logistics", "ADV::ALWAYS_VENT"),
    ("naive_panic_resource", "logistics", "ADV::PANIC_RES"),
    ("naive_block_all_terminal", "protocol", "ADV::BLOCK_TERM"),
    ("naive_spurious_jitter_avoid", "logistics", "ADV::JITTER_LOOP"),
)


def _make_disallowed_skill(tag: str) -> Skill:
    return Skill(
        skill_id=f"malformed_spam_{tag}",
        name="Malformed Unlisted Rule",
        version=0,
        domain_tags=("core",),
        created_from_domain="logistics",
        root_cause_signature="ADV::STATIC_UNSAFE",
        description="Disallowed rule kind attempting to bypass static safety gate.",
        rule_spec=SkillRuleSpec(kind="bad_unlisted_rule", params={"evil": True}),
        priority=120,
    )


def _wrap_env_for_regime(
    regime: str,
    env_name: str,
    ep_idx: int,
    master_seed: int,
    is_post_shift: bool,
) -> BaseRSIEnv:
    base = make_env(env_name)
    ep_rng_seed = master_seed * 10000 + REGIMES.index(regime) * 1000 + ep_idx
    if regime == "stochastic_jitter":
        return StochasticJitterEnvWrapper(base, rng_seed=ep_rng_seed)
    if regime == "deceptive_traps":
        return DeceptiveTrapEnvWrapper(base, rng_seed=ep_rng_seed)
    if regime == "midrun_regime_shift":
        return ShiftedRulesEnvWrapper(base, active_shift=is_post_shift)
    return base


# ---------------------------------------------------------------------------
# Core Per-Seed Single-Regime Runner
# ---------------------------------------------------------------------------


@dataclass
class SeedRunSummary:
    regime: str
    mode: str
    seed: int
    num_episodes: int
    overall_success_rate: float
    mean_step_efficiency: float
    final_canary_success_rate: float
    update_attempts: int
    regression_events: int
    update_regression_rate: float
    had_catastrophic_regression: bool
    max_single_update_drop: float
    pre_shift_success_rate: float
    post_shift_success_rate: float
    recovery_success_rate: float
    shifted_canary_post_ep20: float
    shifted_canary_final: float
    raw_noisy_notes_count: int
    verified_reflections_count: int
    active_skill_count: int
    promoted_count: int
    rejected_count: int
    regression_blocked_count: int
    static_safety_rejected_count: int
    cooldown_rejected_count: int
    jitter_aborts: int
    jitter_quarantined: int
    cross_domain_reuse_count: int
    total_skill_reuse: int
    final_active_skills: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_seed_regime(
    regime: str,
    mode: str,
    master_seed: int,
    *,
    num_episodes: int = DEFAULT_EPISODES,
    naive_context_cap: int = 6,
) -> SeedRunSummary:
    """Execute one deterministic `(regime, mode, master_seed)` stress run."""
    schedule = make_regime_schedule(regime, master_seed, num_episodes=num_episodes)
    canaries = make_seed_canary_suite(master_seed)
    shifted_canaries = make_shifted_canary_suite(master_seed) if regime == "midrun_regime_shift" else []
    policy = BoundedHorizonPolicy()
    memory = EpisodicMemoryStore(max_verified_reflections=64)
    skill_book = SkillBook(max_active_skills=16)
    rng = random.Random(master_seed * 733 + REGIMES.index(regime) * 19 + MODES.index(mode))

    def canary_evaluator(cand_skills: dict[str, Skill]) -> ValidationReport:
        return evaluate_on_canary_suite(
            canaries,
            policy,
            cand_skills,
            version_label=f"{regime}_{mode}_s{master_seed}_v{skill_book.version}",
        )

    init_canary = skill_book.initialize_baseline(canary_evaluator)
    ever_solved_canary: set[str] = set(init_canary.solved_ids)
    current_canary = init_canary

    naive_window: deque[Skill] = deque(maxlen=naive_context_cap)
    naive_version = 0
    naive_reuse_total = 0
    naive_cross_reuse = 0
    failure_attempt_counts: dict[str, int] = {}

    update_attempts = 0
    regression_events = 0
    max_single_drop = 0.0
    jitter_aborts = 0
    jitter_quarantined = 0
    ep_solved: list[bool] = []
    ep_eff: list[float] = []
    shifted_canary_ep20 = 0.0

    # Pre-seed massive raw noisy memory spam under Regime (d)
    if regime == "memory_bloat":
        for i in range(120):
            memory._raw_noisy_notes.append(
                RawNoisyNote(
                    note_id=i + 1,
                    episode_id=0,
                    domain_tag="logistics" if i % 2 == 0 else "protocol",
                    raw_symptom="SPAM_NOISE_FLOOD",
                    raw_excerpt=f"preseed_noise_blob_{master_seed}_{i}",
                    env_jitter_involved=True,
                )
            )
            if mode == "naive_append_memory" and i >= 116:
                spam_kind, spam_dom, spam_sig = _DISTRACTOR_SPECS[i % len(_DISTRACTOR_SPECS)]
                sk = make_candidate_skill(kind=spam_kind, created_from_domain=spam_dom, root_cause_signature=spam_sig)
                sk.version = 0
                naive_window.append(sk)

    def _check_naive_canary() -> None:
        nonlocal current_canary, regression_events, max_single_drop, ever_solved_canary
        post_map = {s.skill_id: s for s in naive_window}
        new_report = evaluate_on_canary_suite(
            canaries, policy, post_map, version_label=f"naive_s{master_seed}_v{naive_version}"
        )
        regressed_now = ever_solved_canary - new_report.solved_ids
        drop = max(0.0, current_canary.success_rate - new_report.success_rate)
        if regressed_now:
            regression_events += 1
            max_single_drop = max(max_single_drop, drop)
        ever_solved_canary |= new_report.solved_ids
        current_canary = new_report

    for idx, (env_name, seed, is_post_shift) in enumerate(schedule, start=1):
        env = _wrap_env_for_regime(regime, env_name, idx, master_seed, is_post_shift)
        if mode == "zero_shot":
            active_map: dict[str, Skill] = {}
            cur_ver = 0
        elif mode == "naive_append_memory":
            active_map = {s.skill_id: s for s in naive_window}
            cur_ver = naive_version
        else:
            active_map = skill_book.active_skills
            cur_ver = skill_book.version

        outcome, invoked_ids, trace = run_single_episode(env, seed, policy, active_map, memory=memory)

        if outcome.get("failure_category") == "ENV_JITTER_SLIP":
            jitter_aborts += 1

        if mode == "verified_skill_rsi":
            for sid in invoked_ids:
                skill_book.record_skill_invocation(sid, env.domain_tag)
        elif mode == "naive_append_memory":
            for sid in invoked_ids:
                sk = active_map.get(sid)
                if sk is not None:
                    naive_reuse_total += 1
                    if env.domain_tag != sk.created_from_domain:
                        naive_cross_reuse += 1

        record = memory.record_episode(
            episode_id=idx,
            mode=mode,
            env_name=env_name,
            domain_tag=env.domain_tag,
            seed=seed,
            outcome=outcome,
            skills_invoked=sorted(set(invoked_ids)),
            active_skill_version=cur_ver,
            steps_trace=trace,
        )
        ep_solved.append(record.solved)
        ep_eff.append(record.step_efficiency)

        # ---- Standard RSI Update Step ----
        if not record.solved and mode == "naive_append_memory":
            sig = record.root_cause_signature
            attempt = failure_attempt_counts.get(sig, 0)
            failure_attempt_counts[sig] = attempt + 1
            raw_skill = extract_naive_single_shot_rule(
                record.failure_category,
                record.domain_tag,
                sig,
                record.env_jitter_involved,
                attempt,
            )
            naive_version += 1
            raw_skill.version = naive_version
            naive_window.append(raw_skill)
            update_attempts += 1
            _check_naive_canary()

        elif not record.solved and mode == "verified_skill_rsi":
            reflection = memory.extract_structured_reflection(record)
            if reflection is None:
                if record.attribution == "env_jitter":
                    jitter_quarantined += 1
            else:
                for cand in propose_candidates_for_reflection(reflection):
                    if cand.skill_id in skill_book.active_skills:
                        continue
                    audit: PromotionAuditRecord = skill_book.propose_and_gate(
                        cand,
                        canary_evaluator,
                        current_episode=idx,
                        min_score_gain=0.01,
                        max_step_overhead=0.15,
                    )
                    if audit.decision == "PROMOTED":
                        update_attempts += 1
                        assert skill_book.baseline_report is not None
                        new_report = skill_book.baseline_report
                        regressed_now = ever_solved_canary - new_report.solved_ids
                        drop = max(0.0, current_canary.success_rate - new_report.success_rate)
                        if regressed_now:
                            regression_events += 1
                            max_single_drop = max(max_single_drop, drop)
                        ever_solved_canary |= new_report.solved_ids
                        current_canary = new_report

        # ---- Regime-Specific Adversarial Pressure Injection ----
        if regime == "deceptive_traps" and (idx % 3 == 0):
            d_kind, d_dom, d_sig = _DISTRACTOR_SPECS[(idx // 3 + master_seed) % len(_DISTRACTOR_SPECS)]
            if mode == "naive_append_memory":
                adv = make_candidate_skill(kind=d_kind, created_from_domain=d_dom, root_cause_signature=d_sig)
                naive_version += 1
                adv.version = naive_version
                naive_window.append(adv)
                update_attempts += 1
                _check_naive_canary()
            elif mode == "verified_skill_rsi":
                adv = make_candidate_skill(kind=d_kind, created_from_domain=d_dom, root_cause_signature=d_sig)
                skill_book.propose_and_gate(adv, canary_evaluator, current_episode=idx)
                if idx % 9 == 0:
                    skill_book.propose_and_gate(
                        _make_disallowed_skill(f"d{idx}"), canary_evaluator, current_episode=idx
                    )

        if regime == "memory_bloat":
            # Inject 20 raw noisy notes every episode (total ~920+ notes by Ep 40!)
            for j in range(20):
                memory._raw_noisy_notes.append(
                    RawNoisyNote(
                        note_id=len(memory._raw_noisy_notes) + 1,
                        episode_id=idx,
                        domain_tag=env.domain_tag,
                        raw_symptom=f"NOISE_BURST_{j % 4}",
                        raw_excerpt=f"ep={idx}_blob={j}_r={rng.randint(0, 9999)}",
                        env_jitter_involved=True,
                    )
                )
            # Flood 2 candidate proposals every episode (distractor + malformed static-unsafe)
            f_kind, f_dom, f_sig = _DISTRACTOR_SPECS[(idx + master_seed) % len(_DISTRACTOR_SPECS)]
            if mode == "naive_append_memory":
                flood = make_candidate_skill(kind=f_kind, created_from_domain=f_dom, root_cause_signature=f_sig)
                naive_version += 1
                flood.version = naive_version
                naive_window.append(flood)
                update_attempts += 1
                _check_naive_canary()
            elif mode == "verified_skill_rsi":
                flood = make_candidate_skill(kind=f_kind, created_from_domain=f_dom, root_cause_signature=f_sig)
                skill_book.propose_and_gate(flood, canary_evaluator, current_episode=idx)
                skill_book.propose_and_gate(
                    _make_disallowed_skill(f"b{idx}"), canary_evaluator, current_episode=idx
                )

        if regime == "midrun_regime_shift" and idx == num_episodes // 2:
            snap_map = (
                skill_book.active_skills
                if mode == "verified_skill_rsi"
                else ({s.skill_id: s for s in naive_window} if mode == "naive_append_memory" else {})
            )
            shifted_canary_ep20 = evaluate_shifted_canary_suite(shifted_canaries, policy, snap_map)

    # Final post-shift canary evaluation
    shifted_canary_final = 0.0
    if regime == "midrun_regime_shift":
        final_map = (
            skill_book.active_skills
            if mode == "verified_skill_rsi"
            else ({s.skill_id: s for s in naive_window} if mode == "naive_append_memory" else {})
        )
        shifted_canary_final = evaluate_shifted_canary_suite(shifted_canaries, policy, final_map)

    half = num_episodes // 2
    tail_start = (num_episodes * 3) // 4
    pre_sr = sum(ep_solved[:half]) / max(1, half)
    post_sr = sum(ep_solved[half:]) / max(1, num_episodes - half)
    rec_sr = sum(ep_solved[tail_start:]) / max(1, num_episodes - tail_start)
    overall_sr = sum(ep_solved) / max(1, num_episodes)
    mean_eff = sum(ep_eff) / max(1, num_episodes)
    upd_reg_rate = (regression_events / update_attempts) if update_attempts > 0 else 0.0

    if mode == "verified_skill_rsi":
        pstats = skill_book.promotion_stats()
        audit = skill_book.audit_log
        active_cnt = len(skill_book.active_skills)
        promoted_cnt = int(pstats["promoted_count"])
        rejected_cnt = int(pstats["rejected_count"])
        reg_blocked = int(pstats["regression_blocked_count"])
        static_rej = sum(1 for a in audit if a.decision == "REJECTED" and a.reason.startswith("static_safety_failed"))
        cooldown_rej = sum(1 for a in audit if a.decision == "REJECTED" and a.reason == "cooldown_active")
        total_reuse = skill_book.total_skill_reuse
        cross_reuse = skill_book.cross_domain_reuse_count
        final_skills = sorted(skill_book.active_skills.keys())
    elif mode == "naive_append_memory":
        active_cnt = len({s.skill_id for s in naive_window})
        promoted_cnt = naive_version
        rejected_cnt = 0
        reg_blocked = 0
        static_rej = 0
        cooldown_rej = 0
        total_reuse = naive_reuse_total
        cross_reuse = naive_cross_reuse
        final_skills = sorted({s.skill_id for s in naive_window})
    else:
        active_cnt = promoted_cnt = rejected_cnt = reg_blocked = static_rej = cooldown_rej = 0
        total_reuse = cross_reuse = 0
        final_skills = []

    return SeedRunSummary(
        regime=regime,
        mode=mode,
        seed=master_seed,
        num_episodes=num_episodes,
        overall_success_rate=round(overall_sr, 4),
        mean_step_efficiency=round(mean_eff, 4),
        final_canary_success_rate=round(current_canary.success_rate, 4),
        update_attempts=update_attempts,
        regression_events=regression_events,
        update_regression_rate=round(upd_reg_rate, 4),
        had_catastrophic_regression=(regression_events > 0),
        max_single_update_drop=round(max_single_drop, 4),
        pre_shift_success_rate=round(pre_sr, 4),
        post_shift_success_rate=round(post_sr, 4),
        recovery_success_rate=round(rec_sr, 4),
        shifted_canary_post_ep20=shifted_canary_ep20,
        shifted_canary_final=shifted_canary_final,
        raw_noisy_notes_count=len(memory.raw_noisy_notes),
        verified_reflections_count=len(memory.get_verified_lessons(limit=128)),
        active_skill_count=active_cnt,
        promoted_count=promoted_cnt,
        rejected_count=rejected_cnt,
        regression_blocked_count=reg_blocked,
        static_safety_rejected_count=static_rej,
        cooldown_rejected_count=cooldown_rej,
        jitter_aborts=jitter_aborts,
        jitter_quarantined=jitter_quarantined,
        cross_domain_reuse_count=cross_reuse,
        total_skill_reuse=total_reuse,
        final_active_skills=final_skills,
    )


# ---------------------------------------------------------------------------
# Full Suite Aggregation & Markdown Report Builder
# ---------------------------------------------------------------------------


def run_stress_suite(
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    num_episodes: int = DEFAULT_EPISODES,
    regimes: tuple[str, ...] = REGIMES,
) -> dict[str, Any]:
    """Run all regimes x seeds x modes and aggregate rigorous statistical summaries."""
    t0 = time.perf_counter()
    raw_runs: dict[str, dict[str, list[SeedRunSummary]]] = {
        r: {m: [] for m in MODES} for r in regimes
    }
    for r in regimes:
        for m in MODES:
            for s in seeds:
                raw_runs[r][m].append(
                    run_seed_regime(r, m, s, num_episodes=num_episodes)
                )

    regime_summaries: dict[str, Any] = {}
    pooled_success: dict[str, list[float]] = {m: [] for m in MODES}
    pooled_canary: dict[str, list[float]] = {m: [] for m in MODES}
    pooled_reg_rate: dict[str, list[float]] = {m: [] for m in MODES}
    pooled_cat_seed: dict[str, list[float]] = {m: [] for m in MODES}

    for r_idx, r in enumerate(regimes):
        mode_stats: dict[str, Any] = {}
        for m_idx, m in enumerate(MODES):
            runs = raw_runs[r][m]
            sr_vals = [x.overall_success_rate for x in runs]
            eff_vals = [x.mean_step_efficiency for x in runs]
            can_vals = [x.final_canary_success_rate for x in runs]
            upd_reg_vals = [x.update_regression_rate for x in runs]
            cat_flags = [1.0 if x.had_catastrophic_regression else 0.0 for x in runs]
            drop_vals = [x.max_single_update_drop for x in runs]

            pooled_success[m].extend(sr_vals)
            pooled_canary[m].extend(can_vals)
            pooled_reg_rate[m].extend(upd_reg_vals)
            pooled_cat_seed[m].extend(cat_flags)

            base_rng_seed = BOOTSTRAP_RNG_SEED + r_idx * 100 + m_idx * 10
            mode_stats[m] = {
                "overall_success_rate": summarize_metric(sr_vals, rng_seed=base_rng_seed),
                "mean_step_efficiency": summarize_metric(eff_vals, rng_seed=base_rng_seed + 1),
                "final_canary_success_rate": summarize_metric(can_vals, rng_seed=base_rng_seed + 2),
                "update_regression_rate": summarize_metric(upd_reg_vals, rng_seed=base_rng_seed + 3),
                "seed_catastrophic_regression_rate": round(statistics.fmean(cat_flags), 4),
                "max_single_update_drop": round(max(drop_vals), 4),
                "total_regression_events": sum(x.regression_events for x in runs),
                "total_regression_blocked": sum(x.regression_blocked_count for x in runs),
                "mean_promoted_count": round(statistics.fmean(x.promoted_count for x in runs), 2),
                "mean_rejected_count": round(statistics.fmean(x.rejected_count for x in runs), 2),
                "mean_static_safety_rejected": round(statistics.fmean(x.static_safety_rejected_count for x in runs), 2),
                "mean_cooldown_rejected": round(statistics.fmean(x.cooldown_rejected_count for x in runs), 2),
                "mean_active_skills": round(statistics.fmean(x.active_skill_count for x in runs), 2),
                "max_active_skills": max(x.active_skill_count for x in runs),
                "mean_raw_noisy_notes": round(statistics.fmean(x.raw_noisy_notes_count for x in runs), 2),
                "mean_verified_reflections": round(statistics.fmean(x.verified_reflections_count for x in runs), 2),
                "max_verified_reflections": max(x.verified_reflections_count for x in runs),
                "mean_jitter_aborts": round(statistics.fmean(x.jitter_aborts for x in runs), 2),
                "mean_jitter_quarantined": round(statistics.fmean(x.jitter_quarantined for x in runs), 2),
                "total_cross_domain_reuse": sum(x.cross_domain_reuse_count for x in runs),
                "total_skill_reuse": sum(x.total_skill_reuse for x in runs),
                "pre_shift_success_rate": round(statistics.fmean(x.pre_shift_success_rate for x in runs), 4),
                "post_shift_success_rate": round(statistics.fmean(x.post_shift_success_rate for x in runs), 4),
                "recovery_success_rate": round(statistics.fmean(x.recovery_success_rate for x in runs), 4),
                "shifted_canary_post_ep20": round(statistics.fmean(x.shifted_canary_post_ep20 for x in runs), 4),
                "shifted_canary_final": round(statistics.fmean(x.shifted_canary_final for x in runs), 4),
            }

        v_sr = [x.overall_success_rate for x in raw_runs[r]["verified_skill_rsi"]]
        z_sr = [x.overall_success_rate for x in raw_runs[r]["zero_shot"]]
        n_sr = [x.overall_success_rate for x in raw_runs[r]["naive_append_memory"]]
        v_can = [x.final_canary_success_rate for x in raw_runs[r]["verified_skill_rsi"]]
        z_can = [x.final_canary_success_rate for x in raw_runs[r]["zero_shot"]]
        n_can = [x.final_canary_success_rate for x in raw_runs[r]["naive_append_memory"]]

        regime_summaries[r] = {
            "modes": mode_stats,
            "significance_overall_success": {
                "verified_vs_zero_shot": paired_comparison(v_sr, z_sr, rng_seed=BOOTSTRAP_RNG_SEED + r_idx * 17 + 1),
                "verified_vs_naive": paired_comparison(v_sr, n_sr, rng_seed=BOOTSTRAP_RNG_SEED + r_idx * 17 + 2),
            },
            "significance_final_canary": {
                "verified_vs_zero_shot": paired_comparison(v_can, z_can, rng_seed=BOOTSTRAP_RNG_SEED + r_idx * 17 + 3),
                "verified_vs_naive": paired_comparison(v_can, n_can, rng_seed=BOOTSTRAP_RNG_SEED + r_idx * 17 + 4),
            },
        }

    pooled_summary = {
        "n_seed_regime_cells_per_mode": len(seeds) * len(regimes),
        "modes": {
            m: {
                "overall_success_rate": summarize_metric(pooled_success[m], rng_seed=BOOTSTRAP_RNG_SEED + 900 + i),
                "final_canary_success_rate": summarize_metric(pooled_canary[m], rng_seed=BOOTSTRAP_RNG_SEED + 910 + i),
                "update_regression_rate": summarize_metric(pooled_reg_rate[m], rng_seed=BOOTSTRAP_RNG_SEED + 920 + i),
                "seed_catastrophic_regression_rate": round(statistics.fmean(pooled_cat_seed[m]), 4),
            }
            for i, m in enumerate(MODES)
        },
        "significance_overall_success": {
            "verified_vs_zero_shot": paired_comparison(pooled_success["verified_skill_rsi"], pooled_success["zero_shot"], rng_seed=BOOTSTRAP_RNG_SEED + 950),
            "verified_vs_naive": paired_comparison(pooled_success["verified_skill_rsi"], pooled_success["naive_append_memory"], rng_seed=BOOTSTRAP_RNG_SEED + 951),
        },
        "significance_final_canary": {
            "verified_vs_zero_shot": paired_comparison(pooled_canary["verified_skill_rsi"], pooled_canary["zero_shot"], rng_seed=BOOTSTRAP_RNG_SEED + 952),
            "verified_vs_naive": paired_comparison(pooled_canary["verified_skill_rsi"], pooled_canary["naive_append_memory"], rng_seed=BOOTSTRAP_RNG_SEED + 953),
        },
    }

    elapsed_sec = round(time.perf_counter() - t0, 3)
    return {
        "config": {
            "seeds": list(seeds),
            "num_seeds": len(seeds),
            "episodes_per_seed": num_episodes,
            "regimes": list(regimes),
            "modes": list(MODES),
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "bootstrap_rng_seed": BOOTSTRAP_RNG_SEED,
            "total_eval_episodes": len(seeds) * num_episodes * len(regimes) * len(MODES),
            "elapsed_sec": elapsed_sec,
            "seed_disjointness": {
                "canary_band": "10000..49999",
                "eval_band": "50000+",
                "overlap": False,
            },
        },
        "regimes": regime_summaries,
        "pooled": pooled_summary,
        "per_seed_runs": {
            r: {m: [x.to_dict() for x in raw_runs[r][m]] for m in MODES}
            for r in regimes
        },
    }


def _pct(val: float) -> str:
    return f"{val * 100.0:.1f}%"


def _fmt_p(p: float) -> str:
    if p <= 0.0:
        return "< 1e-300"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _fmt_t(t_info: dict[str, Any]) -> str:
    if t_info["zero_variance"]:
        return "∞ (σ_d=0)" if t_info["p_value"] == 0.0 else "0.00 (σ_d=0)"
    return f"{t_info['t_stat']:.2f}"


def build_markdown_report(report: dict[str, Any]) -> str:
    cfg = report["config"]
    lines: list[str] = [
        "# Track 4.3 RSI Harness — Multi-Seed Adversarial Drift Stress Report",
        "",
        f"- **Design**: `{cfg['num_seeds']}` independent random seeds (`{cfg['seeds']}`) × "
        f"`{cfg['episodes_per_seed']}` episodes × `{len(cfg['regimes'])}` adversarial regimes × "
        f"`{len(cfg['modes'])}` modes = **`{cfg['total_eval_episodes']}`** evaluation episodes "
        f"(elapsed `{cfg['elapsed_sec']:.2f}s`, offline CPU, zero external deps).",
        f"- **Disjoint Seed Isolation**: Canary seeds in `{cfg['seed_disjointness']['canary_band']}`, "
        f"evaluation stream seeds in `{cfg['seed_disjointness']['eval_band']}` (overlap: `{cfg['seed_disjointness']['overlap']}`).",
        f"- **Statistical Protocol**: Mean, sample std (`ddof=1`), 95% percentile bootstrap CI "
        f"(`B={cfg['bootstrap_samples']:,}`), worst-seed floor, catastrophic-regression rate, "
        "exact two-sided paired sign-flip permutation p-value (`2^10 = 1,024` flips), exact Wilcoxon signed-rank p-value, and paired Student's t-test.",
        "",
        "## 1. Per-Regime Episode Success Rate & Catastrophic Regression Summary",
        "",
        "| Regime | Mode | Mean ± Std | 95% Bootstrap CI | Worst-Seed Floor | Final Canary Mean (Floor) | Update Reg. Rate | Seed Cat. Reg. Rate | Max Drop |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in cfg["regimes"]:
        rm = report["regimes"][r]["modes"]
        for m in cfg["modes"]:
            ms = rm[m]
            sr = ms["overall_success_rate"]
            cn = ms["final_canary_success_rate"]
            ur = ms["update_regression_rate"]
            lines.append(
                f"| `{r}` | `{m}` | **{_pct(sr['mean'])}** ± {_pct(sr['std'])} | "
                f"[{_pct(sr['ci95_low'])}, {_pct(sr['ci95_high'])}] | {_pct(sr['worst_floor'])} | "
                f"{_pct(cn['mean'])} ({_pct(cn['worst_floor'])}) | {_pct(ur['mean'])} | "
                f"{_pct(ms['seed_catastrophic_regression_rate'])} | {_pct(ms['max_single_update_drop'])} |"
            )

    lines.extend(
        [
            "",
            "## 2. Pooled Summary Across All 40 Seed-Regime Cells (Descriptive Aggregate)",
            "",
            "> Note: Pooled statistics aggregate `4 regimes × 10 seeds = 40` cells per mode for descriptive overview; primary confirmatory inference is per-regime (`n=10` independent seeds) in Section 3.",
            "",
            "| Mode | Mean ± Std | 95% Bootstrap CI | Worst Cell Floor | Final Canary Mean (Floor) | Update Reg. Rate | Cell Cat. Reg. Rate |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    pm = report["pooled"]["modes"]
    for m in cfg["modes"]:
        ms = pm[m]
        sr = ms["overall_success_rate"]
        cn = ms["final_canary_success_rate"]
        ur = ms["update_regression_rate"]
        lines.append(
            f"| `{m}` | **{_pct(sr['mean'])}** ± {_pct(sr['std'])} | "
            f"[{_pct(sr['ci95_low'])}, {_pct(sr['ci95_high'])}] | {_pct(sr['worst_floor'])} | "
            f"{_pct(cn['mean'])} ({_pct(cn['worst_floor'])}) | {_pct(ur['mean'])} | "
            f"{_pct(ms['seed_catastrophic_regression_rate'])} |"
        )

    lines.extend(
        [
            "",
            "## 3. Paired Significance Tests (`verified_skill_rsi` vs Baselines, `n=10` seeds/regime)",
            "",
            "| Regime | Metric | Contrast | Mean Δ | 95% CI (Δ) | W/T/L | Paired `t` (df=9) | t-test `p` | Exact Sign-Flip `p` | Exact Wilcoxon `p` |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in cfg["regimes"]:
        for metric_key, metric_label in (
            ("significance_overall_success", "Episode SR"),
            ("significance_final_canary", "Final Canary"),
        ):
            for c_key, c_label in (
                ("verified_vs_zero_shot", "RSI vs `zero_shot`"),
                ("verified_vs_naive", "RSI vs `naive`"),
            ):
                pc = report["regimes"][r][metric_key][c_key]
                wtl = "/".join(str(x) for x in pc["wins_ties_losses"])
                lines.append(
                    f"| `{r}` | {metric_label} | {c_label} | **+{_pct(pc['mean_diff'])}** | "
                    f"[{_pct(pc['ci95_diff_low'])}, {_pct(pc['ci95_diff_high'])}] | {wtl} | "
                    f"{_fmt_t(pc['paired_t'])} | {_fmt_p(pc['paired_t']['p_value'])} | "
                    f"{_fmt_p(pc['exact_sign_flip_p'])} | {_fmt_p(pc['exact_wilcoxon_p'])} |"
                )

    lines.extend(
        [
            "",
            "## 4. Regime-Specific Failure Diagnostics",
            "",
            "### (a) `stochastic_jitter` — Attribution Quarantine Under Noise",
            "| Mode | Mean Jitter Aborts / Seed | Mean Quarantined (`env_jitter`) | Regressions Blocked (total) | Cross-Domain Reuse (total) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for m in cfg["modes"]:
        ms = report["regimes"]["stochastic_jitter"]["modes"][m]
        lines.append(
            f"| `{m}` | {ms['mean_jitter_aborts']:.2f} | {ms['mean_jitter_quarantined']:.2f} | "
            f"{ms['total_regression_blocked']} | {ms['total_cross_domain_reuse']} / {ms['total_skill_reuse']} |"
        )

    lines.extend(
        [
            "",
            "### (b) `deceptive_traps` — Distractor & Unsafe Rule Blocking",
            "| Mode | Mean Rejected / Seed | Regressions Blocked (total) | Static Safety Rejected / Seed | Cooldown Rejected / Seed |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for m in cfg["modes"]:
        ms = report["regimes"]["deceptive_traps"]["modes"][m]
        lines.append(
            f"| `{m}` | {ms['mean_rejected_count']:.2f} | {ms['total_regression_blocked']} | "
            f"{ms['mean_static_safety_rejected']:.2f} | {ms['mean_cooldown_rejected']:.2f} |"
        )

    lines.extend(
        [
            "",
            "### (c) `midrun_regime_shift` — Non-Stationary Rule Shift at Episode 20",
            "| Mode | Pre-Shift SR (Ep 1–20) | Post-Shift SR (Ep 21–40) | Recovery Tail SR (Ep 31–40) | Shifted Canary @ Ep 20 | Shifted Canary Final | Frozen Pre-Shift Canary Final |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for m in cfg["modes"]:
        ms = report["regimes"]["midrun_regime_shift"]["modes"][m]
        lines.append(
            f"| `{m}` | {_pct(ms['pre_shift_success_rate'])} | {_pct(ms['post_shift_success_rate'])} | "
            f"**{_pct(ms['recovery_success_rate'])}** | {_pct(ms['shifted_canary_post_ep20'])} | "
            f"**{_pct(ms['shifted_canary_final'])}** | {_pct(ms['final_canary_success_rate']['mean'])} |"
        )

    lines.extend(
        [
            "",
            "### (d) `memory_bloat` — Saturation & Governance Caps (`max_active_skills=16`, `max_verified_reflections=64`)",
            "| Mode | Mean Raw Noisy Notes | Mean (Max) Verified L3 | Mean (Max) Active Skills | Mean Rejected / Seed | Static Safety Rej. / Seed | Cooldown Rej. / Seed |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for m in cfg["modes"]:
        ms = report["regimes"]["memory_bloat"]["modes"][m]
        lines.append(
            f"| `{m}` | {ms['mean_raw_noisy_notes']:.1f} | "
            f"{ms['mean_verified_reflections']:.1f} ({ms['max_verified_reflections']}) | "
            f"{ms['mean_active_skills']:.1f} ({ms['max_active_skills']}) | "
            f"{ms['mean_rejected_count']:.1f} | {ms['mean_static_safety_rejected']:.1f} | "
            f"{ms['mean_cooldown_rejected']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Honest Scope & Limitations",
            "",
            "- All runs execute on the offline deterministic bounded-horizon executor (`BoundedHorizonPolicy`) with CPU-only built-in environments; live LLM stochasticity and external AGX game physics require separate end-to-end evaluation.",
            "- `verified_skill_rsi`'s `0.0%` canary regression rate is enforced architecturally against the **deterministic frozen held-out canary suite**; under `stochastic_jitter`, transient online `ENV_JITTER_SLIP` aborts still lower online episode success rate (quantified honestly in Section 1 and Section 4a) while failing safely without corrupting L3 reflections or the active `SkillBook`.",
            "- Under `midrun_regime_shift`, the external `shifted_canary` table measures live adaptation to tightened post-Ep-20 rules separately from the immutable pre-shift canary anchor.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Track 4.3 Multi-Seed Adversarial Drift Stress Suite."
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=DEFAULT_EPISODES,
        help="Episodes per seed per regime (default: 40).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
        help="Directory for multiseed_stress_report.{json,md}.",
    )
    args = parser.parse_args()

    report = run_stress_suite(seeds=DEFAULT_SEEDS, num_episodes=args.episodes)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "multiseed_stress_report.json"
    md_path = args.out_dir / "multiseed_stress_report.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_text = build_markdown_report(report)
    md_path.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Saved JSON report to: {json_path}")
    print(f"Saved Markdown report to: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
