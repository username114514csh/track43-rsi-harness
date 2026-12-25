"""Versioned SkillBook with Regression-Gated Promotion & Atomic LKG Rollback.

Implements the Immutable Kernel governance gate from Track 4.3 (HKUDS RSI):
- Every candidate skill/policy patch is evaluated in an isolated copy against
  a held-out deterministic validation suite (Frozen Canary Suite).
- Hard Gates:
  1. Static schema & safety validation (bounded priority, active cap, blacklist).
  2. Zero crashes on validation suite.
  3. Zero Regression on every previously solved validation episode
     (`prior_solved_validation_ids`).
  4. Bounded step overhead on previously solved episodes (default <= +15%).
  5. Strict Net Gain (newly solved episodes >= 1 OR score gain >= min_score_gain).
- Failed promotions leave the active library untouched, record an immutable
  audit entry, and apply exponential-backoff cooldown.
- Live watchdog rollback restores Last-Known-Good (LKG) atomically and
  blacklists offending skills.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Callable


ALLOWED_RULE_KINDS: frozenset[str] = frozenset(
    {
        # Verified domain-agnostic core skills (cross-domain transferable)
        "core_probe_before_act",
        "core_irreversible_precheck",
        "core_resource_margin_guard",
        # Verified domain-specific skills
        "logistics_waypoint_chain",
        "logistics_thermal_guard",
        "protocol_clean_control_veto",
        "protocol_lock_order_guard",
        "protocol_staged_repair_pipeline",
        # Realistic flawed/overbroad hypotheses (for gate rejection & naive baseline testing)
        "naive_panic_resource",
        "naive_always_vent",
        "naive_always_hold_lock",
        "naive_skip_noisy_alerts",
        "naive_block_all_terminal",
        "naive_spurious_jitter_avoid",
    }
)


@dataclass(frozen=True)
class SkillRuleSpec:
    """Declarative, inspectable policy patch specification (no arbitrary eval)."""

    kind: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "params": dict(self.params)}


@dataclass
class Skill:
    """Versioned executable policy skill with domain provenance and reuse accounting."""

    skill_id: str
    name: str
    version: int
    domain_tags: tuple[str, ...]
    created_from_domain: str
    root_cause_signature: str
    description: str
    rule_spec: SkillRuleSpec
    priority: int = 50
    verified_win_delta: float = 0.0
    reuse_count: int = 0
    cross_domain_reuse_count: int = 0

    def applies_to(self, domain_tag: str) -> bool:
        return "core" in self.domain_tags or domain_tag in self.domain_tags

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "name": self.name,
            "version": self.version,
            "domain_tags": list(self.domain_tags),
            "created_from_domain": self.created_from_domain,
            "root_cause_signature": self.root_cause_signature,
            "description": self.description,
            "rule_spec": self.rule_spec.to_dict(),
            "priority": self.priority,
            "verified_win_delta": round(self.verified_win_delta, 4),
            "reuse_count": self.reuse_count,
            "cross_domain_reuse_count": self.cross_domain_reuse_count,
        }


@dataclass
class ValidationReport:
    """Deterministic evaluation snapshot over the Frozen Canary validation suite."""

    version_label: str
    total_cases: int
    solved_ids: set[str]
    avg_score: float
    avg_steps: float
    crash_count: int
    per_case_steps: dict[str, int]
    per_case_solved: dict[str, bool]
    per_case_scores: dict[str, float]

    @property
    def success_rate(self) -> float:
        return len(self.solved_ids) / self.total_cases if self.total_cases > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_label": self.version_label,
            "total_cases": self.total_cases,
            "solved_count": len(self.solved_ids),
            "success_rate": round(self.success_rate, 4),
            "avg_score": round(self.avg_score, 4),
            "avg_steps": round(self.avg_steps, 2),
            "crash_count": self.crash_count,
            "solved_ids": sorted(self.solved_ids),
        }


@dataclass
class PromotionAuditRecord:
    """Immutable audit log entry for every promotion attempt or rollback."""

    audit_id: int
    episode_id: int
    candidate_skill_id: str
    from_version: int
    to_version: int
    decision: str  # "PROMOTED" | "REJECTED" | "ROLLBACK"
    reason: str
    regressed_cases: list[str]
    newly_solved_cases: list[str]
    win_delta: float
    step_overhead_ratio: float
    lkg_hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


SkillEvaluator = Callable[[dict[str, Skill]], ValidationReport]


class SkillBook:
    """Versioned Skill Library guarded by deterministic Regression-Gated Promotion."""

    def __init__(self, max_active_skills: int = 16) -> None:
        self.max_active_skills = max_active_skills
        self.version: int = 0
        self.lkg_version: int = 0
        self._active_skills: dict[str, Skill] = {}
        self._snapshots: dict[int, dict[str, Skill]] = {0: {}}
        self._prior_solved_ids: set[str] = set()
        self._baseline_report: ValidationReport | None = None
        self._audit_log: list[PromotionAuditRecord] = []
        self._cooldown_until: dict[str, int] = {}
        self._rejection_streaks: dict[str, int] = {}
        self._blacklisted_skills: set[str] = set()
        self._total_invocations: int = 0
        self._cross_domain_invocations: int = 0

    @property
    def active_skills(self) -> dict[str, Skill]:
        """Return a shallow mapping of active skills (ordered by descending priority)."""
        ordered = sorted(
            self._active_skills.values(),
            key=lambda s: (-s.priority, s.skill_id),
        )
        return {s.skill_id: s for s in ordered}

    @property
    def prior_solved_validation_ids(self) -> frozenset[str]:
        return frozenset(self._prior_solved_ids)

    @property
    def baseline_report(self) -> ValidationReport | None:
        return self._baseline_report

    @property
    def audit_log(self) -> tuple[PromotionAuditRecord, ...]:
        return tuple(self._audit_log)

    @property
    def blacklisted_skills(self) -> frozenset[str]:
        return frozenset(self._blacklisted_skills)

    def content_hash(self, skills: dict[str, Skill] | None = None) -> str:
        target = self._active_skills if skills is None else skills
        payload = [
            {
                "id": s.skill_id,
                "v": s.version,
                "tags": list(s.domain_tags),
                "spec": s.rule_spec.to_dict(),
                "prio": s.priority,
            }
            for _, s in sorted(target.items())
        ]
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def initialize_baseline(self, evaluator: SkillEvaluator) -> ValidationReport:
        """Evaluate current active skills on validation suite to establish LKG anchor."""
        report = evaluator(self.active_skills)
        self._baseline_report = report
        self._prior_solved_ids = set(report.solved_ids)
        return report

    def validate_static_safety(self, candidate: Skill) -> tuple[bool, str]:
        """Static gate preventing malformed, blacklisted, or unbounded skill bloat."""
        if not candidate.skill_id or not candidate.skill_id.replace("_", "").isalnum():
            return False, "invalid_skill_id"
        if candidate.skill_id in self._blacklisted_skills:
            return False, "blacklisted_skill"
        if candidate.rule_spec.kind not in ALLOWED_RULE_KINDS:
            return False, f"disallowed_rule_kind:{candidate.rule_spec.kind}"
        if not (1 <= candidate.priority <= 100):
            return False, "priority_out_of_bounds"
        if not candidate.domain_tags:
            return False, "empty_domain_tags"
        if (
            candidate.skill_id not in self._active_skills
            and len(self._active_skills) >= self.max_active_skills
        ):
            return False, "active_skill_cap_reached"
        return True, "ok"

    def is_on_cooldown(self, skill_id: str, current_episode: int) -> bool:
        return current_episode < self._cooldown_until.get(skill_id, -1)

    def _record_audit(
        self,
        *,
        episode_id: int,
        candidate_skill_id: str,
        from_version: int,
        to_version: int,
        decision: str,
        reason: str,
        regressed_cases: list[str],
        newly_solved_cases: list[str],
        win_delta: float,
        step_overhead_ratio: float,
    ) -> PromotionAuditRecord:
        rec = PromotionAuditRecord(
            audit_id=len(self._audit_log) + 1,
            episode_id=episode_id,
            candidate_skill_id=candidate_skill_id,
            from_version=from_version,
            to_version=to_version,
            decision=decision,
            reason=reason,
            regressed_cases=regressed_cases,
            newly_solved_cases=newly_solved_cases,
            win_delta=round(win_delta, 4),
            step_overhead_ratio=round(step_overhead_ratio, 4),
            lkg_hash=self.content_hash(),
        )
        self._audit_log.append(rec)
        return rec

    def _apply_cooldown(self, skill_id: str, current_episode: int) -> None:
        streak = self._rejection_streaks.get(skill_id, 0) + 1
        self._rejection_streaks[skill_id] = streak
        backoff = min(16, 2 ** (streak - 1))
        self._cooldown_until[skill_id] = current_episode + backoff

    def propose_and_gate(
        self,
        candidate: Skill,
        evaluator: SkillEvaluator,
        *,
        current_episode: int = 0,
        min_score_gain: float = 0.01,
        max_step_overhead: float = 0.15,
    ) -> PromotionAuditRecord:
        """Evaluate candidate in an isolated sandbox copy; promote ONLY if all gates pass."""
        if self._baseline_report is None:
            self.initialize_baseline(evaluator)
        assert self._baseline_report is not None

        if self.is_on_cooldown(candidate.skill_id, current_episode):
            return self._record_audit(
                episode_id=current_episode,
                candidate_skill_id=candidate.skill_id,
                from_version=self.version,
                to_version=self.version,
                decision="REJECTED",
                reason="cooldown_active",
                regressed_cases=[],
                newly_solved_cases=[],
                win_delta=0.0,
                step_overhead_ratio=0.0,
            )

        safe, safe_reason = self.validate_static_safety(candidate)
        if not safe:
            self._apply_cooldown(candidate.skill_id, current_episode)
            return self._record_audit(
                episode_id=current_episode,
                candidate_skill_id=candidate.skill_id,
                from_version=self.version,
                to_version=self.version,
                decision="REJECTED",
                reason=f"static_safety_failed:{safe_reason}",
                regressed_cases=[],
                newly_solved_cases=[],
                win_delta=0.0,
                step_overhead_ratio=0.0,
            )

        # Skip redundant no-op skill already active with identical rule_spec
        existing = self._active_skills.get(candidate.skill_id)
        if existing is not None and existing.rule_spec == candidate.rule_spec:
            return self._record_audit(
                episode_id=current_episode,
                candidate_skill_id=candidate.skill_id,
                from_version=self.version,
                to_version=self.version,
                decision="REJECTED",
                reason="already_active_identical",
                regressed_cases=[],
                newly_solved_cases=[],
                win_delta=0.0,
                step_overhead_ratio=0.0,
            )

        # Isolated candidate clone — NEVER mutates active library prior to gate pass
        candidate_copy = copy.deepcopy(candidate)
        sandbox_skills = copy.deepcopy(self._active_skills)
        sandbox_skills[candidate_copy.skill_id] = candidate_copy

        cand_report = evaluator(sandbox_skills)
        base_report = self._baseline_report

        regressed = sorted(self._prior_solved_ids - cand_report.solved_ids)
        newly_solved = sorted(cand_report.solved_ids - self._prior_solved_ids)
        win_delta = cand_report.success_rate - base_report.success_rate
        score_delta = cand_report.avg_score - base_report.avg_score

        # Measure step overhead strictly over previously solved intersection
        # (avoiding false penalty when newly solved cases run longer than early crashes)
        common_prior = self._prior_solved_ids & cand_report.solved_ids
        if common_prior:
            base_prior_steps = sum(base_report.per_case_steps[cid] for cid in common_prior)
            cand_prior_steps = sum(cand_report.per_case_steps[cid] for cid in common_prior)
            step_overhead = (
                (cand_prior_steps - base_prior_steps) / max(1.0, float(base_prior_steps))
            )
        else:
            step_overhead = 0.0

        # Hard Gate 1: Zero Crashes
        if cand_report.crash_count > 0:
            self._apply_cooldown(candidate.skill_id, current_episode)
            return self._record_audit(
                episode_id=current_episode,
                candidate_skill_id=candidate.skill_id,
                from_version=self.version,
                to_version=self.version,
                decision="REJECTED",
                reason=f"validation_crash_count={cand_report.crash_count}",
                regressed_cases=regressed,
                newly_solved_cases=newly_solved,
                win_delta=win_delta,
                step_overhead_ratio=step_overhead,
            )

        # Hard Gate 2: Zero Catastrophic Regression on prior solved episodes
        if regressed:
            self._apply_cooldown(candidate.skill_id, current_episode)
            return self._record_audit(
                episode_id=current_episode,
                candidate_skill_id=candidate.skill_id,
                from_version=self.version,
                to_version=self.version,
                decision="REJECTED",
                reason=f"regression_on_prior_solved({len(regressed)})",
                regressed_cases=regressed,
                newly_solved_cases=newly_solved,
                win_delta=win_delta,
                step_overhead_ratio=step_overhead,
            )

        # Hard Gate 3: Bounded Step Overhead on previously solved episodes
        if step_overhead > max_step_overhead:
            self._apply_cooldown(candidate.skill_id, current_episode)
            return self._record_audit(
                episode_id=current_episode,
                candidate_skill_id=candidate.skill_id,
                from_version=self.version,
                to_version=self.version,
                decision="REJECTED",
                reason=f"step_overhead_exceeded({step_overhead:.3f}>{max_step_overhead:.3f})",
                regressed_cases=[],
                newly_solved_cases=newly_solved,
                win_delta=win_delta,
                step_overhead_ratio=step_overhead,
            )

        # Hard Gate 4: Measurable Net Gain
        if len(newly_solved) == 0 and score_delta < min_score_gain:
            self._apply_cooldown(candidate.skill_id, current_episode)
            return self._record_audit(
                episode_id=current_episode,
                candidate_skill_id=candidate.skill_id,
                from_version=self.version,
                to_version=self.version,
                decision="REJECTED",
                reason=f"insufficient_net_gain(score_delta={score_delta:.4f})",
                regressed_cases=[],
                newly_solved_cases=[],
                win_delta=win_delta,
                step_overhead_ratio=step_overhead,
            )

        # All gates passed -> Atomic Promotion!
        old_version = self.version
        new_version = self.version + 1
        candidate_copy.version = new_version
        candidate_copy.verified_win_delta = round(win_delta, 4)

        self._active_skills[candidate_copy.skill_id] = candidate_copy
        self.version = new_version
        self.lkg_version = new_version
        self._snapshots[new_version] = copy.deepcopy(self._active_skills)
        self._baseline_report = cand_report
        self._prior_solved_ids |= cand_report.solved_ids
        self._rejection_streaks.pop(candidate.skill_id, None)

        return self._record_audit(
            episode_id=current_episode,
            candidate_skill_id=candidate_copy.skill_id,
            from_version=old_version,
            to_version=new_version,
            decision="PROMOTED",
            reason=f"passed_regression_gate(+{len(newly_solved)}_solved,score_delta={score_delta:+.3f})",
            regressed_cases=[],
            newly_solved_cases=newly_solved,
            win_delta=win_delta,
            step_overhead_ratio=step_overhead,
        )

    def rollback_to_lkg(
        self,
        *,
        reason: str,
        current_episode: int = 0,
        target_version: int | None = None,
        blacklist_diff: bool = True,
    ) -> PromotionAuditRecord:
        """Atomically restore a previous LKG snapshot and optionally blacklist culprit skills."""
        prev_ver = self.version
        if target_version is None:
            target_version = max(0, self.version - 1)
        if target_version not in self._snapshots:
            raise ValueError(f"Unknown snapshot version: {target_version}")

        target_snapshot = copy.deepcopy(self._snapshots[target_version])
        culprit_ids = sorted(set(self._active_skills.keys()) - set(target_snapshot.keys()))
        if blacklist_diff:
            for sid in culprit_ids:
                self._blacklisted_skills.add(sid)

        self._active_skills = target_snapshot
        self.version = target_version
        self.lkg_version = target_version
        self._baseline_report = None  # Force fresh validation anchor on next check

        return self._record_audit(
            episode_id=current_episode,
            candidate_skill_id=",".join(culprit_ids) if culprit_ids else "none",
            from_version=prev_ver,
            to_version=target_version,
            decision="ROLLBACK",
            reason=reason,
            regressed_cases=[],
            newly_solved_cases=[],
            win_delta=0.0,
            step_overhead_ratio=0.0,
        )

    def record_skill_invocation(self, skill_id: str, current_domain: str) -> None:
        skill = self._active_skills.get(skill_id)
        if skill is None:
            return
        skill.reuse_count += 1
        self._total_invocations += 1
        if current_domain != skill.created_from_domain:
            skill.cross_domain_reuse_count += 1
            self._cross_domain_invocations += 1

    @property
    def total_skill_reuse(self) -> int:
        return self._total_invocations

    @property
    def cross_domain_reuse_count(self) -> int:
        return self._cross_domain_invocations

    @property
    def cross_domain_reuse_rate(self) -> float:
        if self._total_invocations == 0:
            return 0.0
        return round(self._cross_domain_invocations / self._total_invocations, 4)

    def promotion_stats(self) -> dict[str, Any]:
        promoted = sum(1 for a in self._audit_log if a.decision == "PROMOTED")
        rejected = sum(1 for a in self._audit_log if a.decision == "REJECTED")
        rollbacks = sum(1 for a in self._audit_log if a.decision == "ROLLBACK")
        regression_blocks = sum(
            1
            for a in self._audit_log
            if a.decision == "REJECTED" and len(a.regressed_cases) > 0
        )
        return {
            "version": self.version,
            "lkg_version": self.lkg_version,
            "lkg_hash": self.content_hash(),
            "active_skill_count": len(self._active_skills),
            "active_skill_ids": sorted(self._active_skills.keys()),
            "promoted_count": promoted,
            "rejected_count": rejected,
            "regression_blocked_count": regression_blocks,
            "rollback_count": rollbacks,
            "total_skill_reuse": self.total_skill_reuse,
            "cross_domain_reuse_count": self.cross_domain_reuse_count,
            "cross_domain_reuse_rate": self.cross_domain_reuse_rate,
        }
