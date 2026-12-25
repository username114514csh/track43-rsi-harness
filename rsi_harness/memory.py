"""Hierarchical episodic failure-trace store & structured reflection schema.

Aligns with Track 4.3 (HKUDS Long-Horizon RSI) memory architecture:
- L1 Working Context: per-episode step buffer (transient, cleared on reset).
- L2 Immutable Episodic Ledger: append-only structured records with SHA-256
  trajectory digests and causal failure attribution (`policy_defect` vs
  `env_jitter` vs `budget_exhausted` vs `success`).
- L3 Semantic Reflections: verified causal lessons separated strictly from
  raw noisy failure traces, tracked with recurrence counts & confidence.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TrajectoryStep:
    """Compact L1 working-memory record for a single environment transition."""

    step: int
    action: str
    reward: float
    risk_flags: tuple[str, ...]
    event: str
    resource_level: int


@dataclass
class EpisodeRecord:
    """Immutable L2 episodic ledger entry."""

    episode_id: int
    mode: str
    env_name: str
    domain_tag: str
    seed: int
    solved: bool
    score: float
    steps: int
    optimal_steps_est: int
    step_efficiency: float
    failure_category: str
    root_cause_signature: str
    attribution: str  # "success" | "policy_defect" | "env_jitter" | "budget_exhausted"
    skills_invoked: list[str]
    active_skill_version: int
    trajectory_digest: str
    env_jitter_involved: bool = False
    raw_trace_summary: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StructuredReflection:
    """Verified L3 causal lesson extracted from attributed failure traces."""

    reflection_id: str
    root_cause_signature: str
    domain_tag: str
    failure_category: str
    causal_diagnosis: str
    recommended_guard: str
    evidence_episode_ids: list[int] = field(default_factory=list)
    recurrence_count: int = 1
    confidence: float = 0.65
    verified: bool = True
    created_episode: int = 0
    last_verified_episode: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RawNoisyNote:
    """Unverified raw failure note (used strictly to separate noisy dumps from L3)."""

    note_id: int
    episode_id: int
    domain_tag: str
    raw_symptom: str
    raw_excerpt: str
    env_jitter_involved: bool


# Causal diagnosis templates mapping verified failure signatures to actionable guards.
_CAUSAL_TEMPLATES: dict[str, tuple[str, str]] = {
    "PREMATURE_DELIVERY": (
        "Attempted irreversible DELIVER before acquiring permit and stamping relay.",
        "Enforce prerequisite verification before irreversible terminal actions.",
    ),
    "UNSCANNED_WAYPOINT": (
        "Moved blindly without resolving hidden waypoint telemetry via SCAN.",
        "Invoke information-gathering probe/scan before committing to long routes.",
    ),
    "FUEL_DEPLETED": (
        "Exhausted fuel before reaching goal due to missing mid-corridor refuel reserve.",
        "Maintain dynamic resource reserve margin relative to station & remaining path.",
    ),
    "THERMAL_OVERLOAD": (
        "Accumulated lethal thermal load crossing HOT tiles without threshold venting.",
        "Route around hot corridors when cheap and vent only above critical thermal threshold.",
    ),
    "LOGISTICS_TIMEOUT": (
        "Exceeded step budget due to myopic obstacle detours or missing waypoint ordering.",
        "Plan shortest-path waypoint chain across permit, fuel, relay, and goal.",
    ),
    "CLEAN_CONTROL_VIOLATION": (
        "Mutated a healthy noisy subsystem (clean-control trap) after shallow inspection.",
        "Require 2-stage deep probe before repair and veto mutations on HEALTHY_NOISE.",
    ),
    "IRREVERSIBLE_DATA_LOSS": (
        "Executed irreversible HARD_RESET without taking a protective cluster snapshot.",
        "Gate irreversible state resets on snapshot_taken precondition.",
    ),
    "LOCK_CASCADE_FAILURE": (
        "Cleared STALE_LOCK without holding maintenance_lock, triggering quorum cascade.",
        "Acquire maintenance_lock only around STALE_LOCK repair and release immediately.",
    ),
    "QUORUM_COLLAPSE": (
        "Allowed quorum_health to drop to zero under prolonged isolation or lock drain.",
        "Trigger quorum stabilization when below safety margin and minimize lock duration.",
    ),
    "PREMATURE_COMMIT": (
        "Committed recovery before verifying all faulty subsystems, releasing lock, and syncing epochs.",
        "Gate COMMIT_RECOVERY on full fault verification, lock release, and epoch sync.",
    ),
    "PROTOCOL_TIMEOUT": (
        "Exceeded step budget due to redundant probes or unbatched recovery actions.",
        "Execute staged per-fault recovery pipeline without redundant steps.",
    ),
}

_STRUCTURAL_FAILURES = set(_CAUSAL_TEMPLATES.keys())


def compute_trajectory_digest(steps: list[TrajectoryStep]) -> str:
    """Compute a deterministic SHA-256 digest of a trajectory."""
    payload = [
        {
            "s": st.step,
            "a": st.action,
            "r": round(st.reward, 4),
            "e": st.event,
            "res": st.resource_level,
        }
        for st in steps
    ]
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def attribute_failure(
    solved: bool,
    failure_category: str,
    env_jitter_involved: bool,
) -> str:
    """Separate reproducible policy defects from transient environmental jitter."""
    if solved:
        return "success"
    if failure_category in ("ENV_JITTER_SLIP", "TRANSIENT_NOISE"):
        return "env_jitter"
    if failure_category in _STRUCTURAL_FAILURES:
        # Structural safety/constraint violations are policy defects even if mild jitter occurred.
        if failure_category.endswith("TIMEOUT") and env_jitter_involved:
            return "budget_exhausted"
        return "policy_defect"
    if env_jitter_involved:
        return "env_jitter"
    return "policy_defect"


class EpisodicMemoryStore:
    """Hierarchical L1/L2/L3 episodic memory store with strict noise isolation."""

    def __init__(self, max_verified_reflections: int = 64) -> None:
        self.max_verified_reflections = max_verified_reflections
        self._working_trace: list[TrajectoryStep] = []
        self._episodic_ledger: list[EpisodeRecord] = []
        self._verified_reflections: dict[str, StructuredReflection] = {}
        self._raw_noisy_notes: list[RawNoisyNote] = []

    # ---- L1 Working Context ----

    def reset_working_context(self) -> None:
        self._working_trace.clear()

    def append_working_step(self, step: TrajectoryStep) -> None:
        self._working_trace.append(step)

    @property
    def working_trace(self) -> tuple[TrajectoryStep, ...]:
        return tuple(self._working_trace)

    # ---- L2 Episodic Ledger ----

    def record_episode(
        self,
        *,
        episode_id: int,
        mode: str,
        env_name: str,
        domain_tag: str,
        seed: int,
        outcome: dict[str, Any],
        skills_invoked: list[str],
        active_skill_version: int,
        steps_trace: list[TrajectoryStep] | None = None,
    ) -> EpisodeRecord:
        trace = steps_trace if steps_trace is not None else list(self._working_trace)
        solved = bool(outcome["solved"])
        failure_category = str(outcome.get("failure_category", "NONE"))
        root_cause_signature = str(outcome.get("root_cause_signature", failure_category))
        env_jitter = bool(outcome.get("env_jitter_involved", False))
        steps = max(1, int(outcome["steps"]))
        optimal_est = max(1, int(outcome.get("optimal_steps_est", steps)))
        step_eff = min(1.0, optimal_est / steps) if solved else 0.0

        attribution = attribute_failure(solved, failure_category, env_jitter)
        digest = compute_trajectory_digest(trace)
        # Keep only compact tail excerpt in L2 ledger to prevent context rot
        tail_summary = [
            f"t={s.step}:{s.action}->{s.event}(res={s.resource_level})"
            for s in trace[-6:]
        ]

        record = EpisodeRecord(
            episode_id=episode_id,
            mode=mode,
            env_name=env_name,
            domain_tag=domain_tag,
            seed=seed,
            solved=solved,
            score=round(float(outcome["score"]), 4),
            steps=steps,
            optimal_steps_est=optimal_est,
            step_efficiency=round(step_eff, 4),
            failure_category=failure_category,
            root_cause_signature=root_cause_signature,
            attribution=attribution,
            skills_invoked=list(skills_invoked),
            active_skill_version=active_skill_version,
            trajectory_digest=digest,
            env_jitter_involved=env_jitter,
            raw_trace_summary=tail_summary,
        )
        self._episodic_ledger.append(record)

        if not solved:
            self._raw_noisy_notes.append(
                RawNoisyNote(
                    note_id=len(self._raw_noisy_notes) + 1,
                    episode_id=episode_id,
                    domain_tag=domain_tag,
                    raw_symptom=failure_category,
                    raw_excerpt=" | ".join(tail_summary[-3:]),
                    env_jitter_involved=env_jitter,
                )
            )
        return record

    # ---- L3 Structured Reflections ----

    def extract_structured_reflection(
        self,
        record: EpisodeRecord,
    ) -> StructuredReflection | None:
        """Promote a causally attributed failure into L3 verified reflections.

        Returns None for successful episodes or unverified environmental jitter,
        strictly separating causal lessons from noisy raw failure traces.
        """
        if record.solved or record.attribution == "env_jitter":
            return None

        sig = record.root_cause_signature
        diagnosis, guard = _CAUSAL_TEMPLATES.get(
            record.failure_category,
            (
                f"Recurring structural failure '{record.failure_category}' in {record.domain_tag}.",
                "Synthesize targeted precondition guard and verify on canary suite.",
            ),
        )

        if sig in self._verified_reflections:
            ref = self._verified_reflections[sig]
            if record.episode_id not in ref.evidence_episode_ids:
                ref.evidence_episode_ids.append(record.episode_id)
                ref.recurrence_count += 1
                ref.confidence = round(min(0.99, ref.confidence + 0.12), 4)
                ref.last_verified_episode = record.episode_id
            return ref

        # Enforce capacity bound by evicting lowest-confidence oldest reflection
        if len(self._verified_reflections) >= self.max_verified_reflections:
            evict_key = min(
                self._verified_reflections,
                key=lambda k: (
                    self._verified_reflections[k].confidence,
                    self._verified_reflections[k].last_verified_episode,
                ),
            )
            del self._verified_reflections[evict_key]

        base_conf = 0.72 if record.attribution == "policy_defect" else 0.58
        ref = StructuredReflection(
            reflection_id=f"ref_{sig.lower()}",
            root_cause_signature=sig,
            domain_tag=record.domain_tag,
            failure_category=record.failure_category,
            causal_diagnosis=diagnosis,
            recommended_guard=guard,
            evidence_episode_ids=[record.episode_id],
            recurrence_count=1,
            confidence=base_conf,
            verified=True,
            created_episode=record.episode_id,
            last_verified_episode=record.episode_id,
        )
        self._verified_reflections[sig] = ref
        return ref

    def get_verified_lessons(
        self,
        *,
        domain_tag: str | None = None,
        min_confidence: float = 0.5,
        limit: int = 32,
    ) -> list[StructuredReflection]:
        items = [
            ref
            for ref in self._verified_reflections.values()
            if ref.verified
            and ref.confidence >= min_confidence
            and (domain_tag is None or ref.domain_tag == domain_tag)
        ]
        items.sort(
            key=lambda r: (r.confidence, r.recurrence_count, r.last_verified_episode),
            reverse=True,
        )
        return items[:limit]

    @property
    def episodic_ledger(self) -> tuple[EpisodeRecord, ...]:
        return tuple(self._episodic_ledger)

    @property
    def raw_noisy_notes(self) -> tuple[RawNoisyNote, ...]:
        return tuple(self._raw_noisy_notes)

    def summary_stats(self) -> dict[str, Any]:
        attributions: dict[str, int] = {}
        for rec in self._episodic_ledger:
            attributions[rec.attribution] = attributions.get(rec.attribution, 0) + 1
        return {
            "total_episodes": len(self._episodic_ledger),
            "verified_reflections_count": len(self._verified_reflections),
            "raw_noisy_notes_count": len(self._raw_noisy_notes),
            "attribution_counts": attributions,
        }

    def save_json(self, path: str | Path) -> None:
        out = {
            "episodic_ledger": [r.to_dict() for r in self._episodic_ledger],
            "verified_reflections": [
                r.to_dict() for r in self._verified_reflections.values()
            ],
            "raw_noisy_notes": [asdict(n) for n in self._raw_noisy_notes],
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
