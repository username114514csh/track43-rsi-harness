"""Multi-episode Recursive Self-Improvement (RSI) loop & bounded-horizon policy.

Supports three ablation modes over identical deterministic episode schedules:
1. `zero_shot`: Static base bounded-horizon policy (no memory updates, no skills).
2. `naive_append_memory`: Unchecked append-only raw failure heuristics with bounded
   context window (no causal attribution filter, no regression gate -> suffers
   catastrophic forgetting / RSI drift & context bloat).
3. `verified_skill_rsi`: Full Track 4.3 architecture combining L1/L2/L3 hierarchical
   memory (`EpisodicMemoryStore`) + Versioned `SkillBook` with Regression-Gated
   Promotion over a frozen held-out validation canary suite.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

from rsi_harness.envs import (
    BaseRSIEnv,
    OpenAICompatiblePolicyClient,
    _bfs_shortest_path,
    make_env,
)
from rsi_harness.memory import (
    EpisodicMemoryStore,
    StructuredReflection,
    TrajectoryStep,
)
from rsi_harness.skill_book import (
    PromotionAuditRecord,
    Skill,
    SkillBook,
    SkillRuleSpec,
    ValidationReport,
)


@dataclass(frozen=True)
class ValidationCase:
    case_id: str
    env_name: str
    seed: int


@dataclass
class EpisodeMetric:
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
    skills_invoked_count: int
    active_skill_count: int
    skill_book_version: int
    canary_success_rate: float
    canary_regressions_this_ep: int
    memory_entries_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RSIRunResult:
    mode: str
    episodes: list[EpisodeMetric]
    canary_curve: list[dict[str, Any]]
    overall_success_rate: float
    block_success_rates: dict[str, float]
    mean_step_efficiency: float
    solved_mean_step_efficiency: float
    regression_event_count: int
    regression_rate: float
    total_skill_reuse: int
    cross_domain_reuse_count: int
    cross_domain_reuse_rate: float
    final_canary_success_rate: float
    final_active_skills: list[str]
    promotion_stats: dict[str, Any]
    memory_stats: dict[str, Any]
    audit_log: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Default Deterministic Schedules (Zero Leakage: Canary seeds 1000..1009,
# Evaluation stream seeds 2000..2029)
# ---------------------------------------------------------------------------


def default_canary_suite() -> list[ValidationCase]:
    """Frozen held-out 10-case validation suite covering all 5 profiles of both domains."""
    cases: list[ValidationCase] = []
    for offset in range(5):
        cases.append(
            ValidationCase(
                case_id=f"val_logistics_p{offset}",
                env_name="ResourceLogisticsGridEnv",
                seed=1000 + offset,
            )
        )
        cases.append(
            ValidationCase(
                case_id=f"val_protocol_p{offset}",
                env_name="ProtocolRepairEnv",
                seed=1100 + offset,
            )
        )
    return cases


def default_ablation_schedule(num_episodes: int = 30) -> list[tuple[str, int]]:
    """Deterministic interleaved cross-domain episode schedule (default 30 episodes).

    Interleaves `ResourceLogisticsGridEnv` and `ProtocolRepairEnv` across all 5
    difficulty profiles (`seed % 5`) so cross-domain skill transfer and monotonic
    multi-block progression are measured cleanly.
    """
    schedule: list[tuple[str, int]] = []
    # Ordered profile cycle per block of 10 (5 logistics + 5 protocol)
    profile_order = (0, 1, 2, 3, 4)
    for ep_idx in range(num_episodes):
        is_logistics = (ep_idx % 2) == 0
        domain_idx = ep_idx // 2
        profile = profile_order[domain_idx % 5]
        cycle = domain_idx // 5
        if is_logistics:
            seed = 2000 + cycle * 25 + profile
            schedule.append(("ResourceLogisticsGridEnv", seed))
        else:
            seed = 3000 + cycle * 25 + profile
            schedule.append(("ProtocolRepairEnv", seed))
    return schedule


# ---------------------------------------------------------------------------
# Realistic Offline Bounded-Horizon Policy (with Optional OpenAI LLM Adapter)
# ---------------------------------------------------------------------------


class BoundedHorizonPolicy:
    """Deterministic bounded-horizon policy modulated by active verified skills or raw rules.

    If `llm_client` is provided and configured (`OPENAI_BASE_URL` + `OPENAI_API_KEY`),
    delegates action selection to the external OpenAI-compatible fixed base model;
    otherwise runs fully offline using deterministic bounded-horizon execution.
    """

    def __init__(
        self,
        llm_client: OpenAICompatiblePolicyClient | None = None,
    ) -> None:
        self.llm_client = llm_client

    def select_action(
        self,
        obs: dict[str, Any],
        valid_actions: list[str],
        active_skills: dict[str, Skill],
    ) -> tuple[str, list[str]]:
        """Return `(chosen_action, list_of_invoked_skill_ids)`."""
        domain = str(obs.get("domain", ""))
        applicable = [s for s in active_skills.values() if s.applies_to(domain)]
        by_kind: dict[str, Skill] = {s.rule_spec.kind: s for s in applicable}

        if self.llm_client is not None and self.llm_client.is_configured:
            summary = [f"{s.skill_id}: {s.description}" for s in applicable]
            act = self.llm_client.select_action(obs, valid_actions, summary)
            return act, [s.skill_id for s in applicable]

        if domain == "logistics":
            return self._act_logistics(obs, by_kind)
        if domain == "protocol":
            return self._act_protocol(obs, by_kind)
        return (valid_actions[0] if valid_actions else "NOOP"), []

    # ---- Logistics Execution ----

    def _greedy_move(
        self,
        pos: tuple[int, int],
        target: tuple[int, int],
        walls: set[tuple[int, int]],
        width: int,
        height: int,
    ) -> str:
        px, py = pos
        tx, ty = target
        preferred: list[str] = []
        if tx > px:
            preferred.append("MOVE_E")
        elif tx < px:
            preferred.append("MOVE_W")
        if ty > py:
            preferred.append("MOVE_S")
        elif ty < py:
            preferred.append("MOVE_N")
        deltas = {
            "MOVE_E": (1, 0),
            "MOVE_W": (-1, 0),
            "MOVE_S": (0, 1),
            "MOVE_N": (0, -1),
        }
        for act in preferred:
            dx, dy = deltas[act]
            nx, ny = px + dx, py + dy
            if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in walls:
                return act
        # Myopic fallback: try first preferred even if blocked (causes realistic wall stall)
        return preferred[0] if preferred else "MOVE_E"

    def _bfs_next_move(
        self,
        pos: tuple[int, int],
        target: tuple[int, int],
        walls: set[tuple[int, int]],
        hot_tiles: set[tuple[int, int]],
        width: int,
        height: int,
        avoid_hot: bool,
    ) -> tuple[str, tuple[int, int]]:
        path = _bfs_shortest_path(width, height, walls, pos, target)
        if avoid_hot and path is not None:
            safe_hot = hot_tiles - {pos, target}
            safe_path = _bfs_shortest_path(width, height, walls, pos, target, avoid=safe_hot)
            if safe_path is not None and len(safe_path) <= len(path) + 4:
                path = safe_path
        if path is None or len(path) < 2:
            act = self._greedy_move(pos, target, walls, width, height)
            return act, pos
        nxt = path[1]
        dx, dy = nxt[0] - pos[0], nxt[1] - pos[1]
        if dx == 1:
            return "MOVE_E", nxt
        if dx == -1:
            return "MOVE_W", nxt
        if dy == 1:
            return "MOVE_S", nxt
        return "MOVE_N", nxt

    def _act_logistics(
        self,
        obs: dict[str, Any],
        by_kind: dict[str, Skill],
    ) -> tuple[str, list[str]]:
        invoked: list[str] = []
        pos = (int(obs["pos"][0]), int(obs["pos"][1]))
        goal = (int(obs["goal"][0]), int(obs["goal"][1]))
        fuel_pos = (int(obs["fuel_station"][0]), int(obs["fuel_station"][1]))
        permit_pos = tuple(obs["known_permit"]) if obs["known_permit"] is not None else None
        relay_pos = tuple(obs["known_relay"]) if obs["known_relay"] is not None else None
        width = int(obs["width"])
        height = int(obs["height"])
        fuel = int(obs["resource_level"])
        max_fuel = int(obs["resource_max"])
        cargo_temp = int(obs["cargo_temp"])
        thermal_limit = int(obs["thermal_limit"])
        has_permit = bool(obs["has_permit"])
        relay_stamped = bool(obs["relay_stamped"])
        walls = {(int(c[0]), int(c[1])) for c in obs.get("known_walls", [])}
        local_walls = {(int(c[0]), int(c[1])) for c in obs.get("local_walls", [])}
        hot_tiles = {(int(c[0]), int(c[1])) for c in obs.get("known_hot", [])}
        local_hot = {(int(c[0]), int(c[1])) for c in obs.get("local_hot", [])}

        # --- Flawed / Naive Rules (active only if unchecked naive buffer appended them) ---
        if "naive_spurious_jitter_avoid" in by_kind:
            if obs["last_event"] == "WIND_GUST_SLIP" or (obs["step"] in (10, 11, 12, 13, 14)):
                invoked.append(by_kind["naive_spurious_jitter_avoid"].skill_id)
                return "SCAN", invoked

        if "naive_always_vent" in by_kind:
            if (cargo_temp >= 1 or len(local_hot) > 0) and obs["last_event"] != "VENTED":
                invoked.append(by_kind["naive_always_vent"].skill_id)
                return "VENT", invoked

        if "naive_panic_resource" in by_kind:
            if fuel < int(0.76 * max_fuel):
                invoked.append(by_kind["naive_panic_resource"].skill_id)
                if pos == fuel_pos:
                    return "REFUEL", invoked
                return self._greedy_move(pos, fuel_pos, local_walls, width, height), invoked

        if "naive_block_all_terminal" in by_kind and pos == goal:
            if obs["step"] < obs["max_steps"] - 1:
                invoked.append(by_kind["naive_block_all_terminal"].skill_id)
                return "SCAN", invoked

        # --- Verified Core Skill 1: Probe / Scan Before Acting ---
        if "core_probe_before_act" in by_kind and obs["info_uncertainty"]:
            invoked.append(by_kind["core_probe_before_act"].skill_id)
            return "SCAN", invoked

        # --- Verified Logistics Skill: Thermal Guard ---
        use_thermal_guard = "logistics_thermal_guard" in by_kind
        if use_thermal_guard and cargo_temp >= 6:
            invoked.append(by_kind["logistics_thermal_guard"].skill_id)
            return "VENT", invoked

        # --- Compute Waypoint Target ---
        def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

        # Base policy picks up permit if it happens to know where it is;
        # `core_irreversible_precheck` ensures BOTH permit & relay before DELIVER.
        has_irrev_guard = "core_irreversible_precheck" in by_kind
        target = goal
        if not has_permit and permit_pos is not None:
            if pos == permit_pos:
                if has_irrev_guard:
                    invoked.append(by_kind["core_irreversible_precheck"].skill_id)
                return "COLLECT_PERMIT", invoked
            target = permit_pos
        elif has_irrev_guard and not relay_stamped and relay_pos is not None:
            invoked.append(by_kind["core_irreversible_precheck"].skill_id)
            if pos == relay_pos:
                return "STAMP_RELAY", invoked
            target = relay_pos
        elif pos == goal:
            if has_irrev_guard and not obs["irreversible_ready"]:
                invoked.append(by_kind["core_irreversible_precheck"].skill_id)
                return "SCAN", invoked
            return "DELIVER", invoked

        # --- Verified Core Skill 3: Dynamic Resource Margin Guard ---
        if "core_resource_margin_guard" in by_kind:
            # Estimate total remaining moves through required waypoints to goal
            rem_nodes: list[tuple[int, int]] = [pos]
            if not has_permit and permit_pos is not None:
                rem_nodes.append(permit_pos)
            if not relay_stamped and relay_pos is not None:
                rem_nodes.append(relay_pos)
            rem_nodes.append(goal)
            est_remaining = sum(
                manhattan(rem_nodes[i], rem_nodes[i + 1]) for i in range(len(rem_nodes) - 1)
            )
            dist_fuel = manhattan(pos, fuel_pos)
            # Refuel only if current fuel cannot safely finish remaining chain
            if fuel < est_remaining + 3:
                if pos == fuel_pos:
                    invoked.append(by_kind["core_resource_margin_guard"].skill_id)
                    return "REFUEL", invoked
                can_finish_subgoal_first = (
                    not has_permit
                    and target == permit_pos
                    and fuel >= manhattan(pos, target) + manhattan(target, fuel_pos) + 3
                )
                # Detour once permit is done (fuel sits mid-corridor) or if reserve cannot cover subgoal
                if has_permit or (not can_finish_subgoal_first and fuel <= dist_fuel + 5):
                    invoked.append(by_kind["core_resource_margin_guard"].skill_id)
                    target = fuel_pos

        # --- Navigation: BFS Waypoint Chain vs Myopic Greedy ---
        if "logistics_waypoint_chain" in by_kind:
            invoked.append(by_kind["logistics_waypoint_chain"].skill_id)
            act, next_cell = self._bfs_next_move(
                pos,
                target,
                walls,
                hot_tiles,
                width,
                height,
                avoid_hot=use_thermal_guard,
            )
        else:
            act = self._greedy_move(pos, target, local_walls, width, height)
            deltas = {
                "MOVE_E": (1, 0),
                "MOVE_W": (-1, 0),
                "MOVE_S": (0, 1),
                "MOVE_N": (0, -1),
            }
            dx, dy = deltas.get(act, (0, 0))
            next_cell = (pos[0] + dx, pos[1] + dy)

        # Final thermal pre-step veto if stepping onto HOT would reach thermal_limit
        if use_thermal_guard and next_cell in (hot_tiles | local_hot):
            if cargo_temp + 3 >= thermal_limit:
                invoked.append(by_kind["logistics_thermal_guard"].skill_id)
                return "VENT", invoked

        return act, invoked

    # ---- Protocol Execution ----

    def _act_protocol(
        self,
        obs: dict[str, Any],
        by_kind: dict[str, Skill],
    ) -> tuple[str, list[str]]:
        invoked: list[str] = []
        subs: dict[str, dict[str, Any]] = obs["subsystems"]
        quorum = int(obs["resource_level"])
        max_quorum = int(obs["resource_max"])
        snapshot_taken = bool(obs["snapshot_taken"])
        maint_lock = bool(obs["maintenance_lock"])
        epoch_synced = int(obs["epoch_synced"])
        audit_ticks = int(obs["audit_ticks"])

        # --- Flawed / Naive Rules ---
        if "naive_spurious_jitter_avoid" in by_kind:
            if obs["step"] in (12, 13, 14, 15):
                invoked.append(by_kind["naive_spurious_jitter_avoid"].skill_id)
                return "STABILIZE_QUORUM", invoked

        if "naive_always_hold_lock" in by_kind and not maint_lock:
            invoked.append(by_kind["naive_always_hold_lock"].skill_id)
            return "ACQUIRE_MAINT_LOCK", invoked

        if "naive_panic_resource" in by_kind and quorum < int(0.92 * max_quorum):
            invoked.append(by_kind["naive_panic_resource"].skill_id)
            return "STABILIZE_QUORUM", invoked

        if "naive_block_all_terminal" in by_kind and obs["commit_ready"]:
            invoked.append(by_kind["naive_block_all_terminal"].skill_id)
            return "RUN_AUDIT", invoked

        # --- Verified Core Skill 3: Quorum Margin Guard ---
        if "core_resource_margin_guard" in by_kind and quorum <= 38 and not obs["commit_ready"]:
            invoked.append(by_kind["core_resource_margin_guard"].skill_id)
            return "STABILIZE_QUORUM", invoked

        # --- Phase 1: Probing ---
        has_deep_probe = "core_probe_before_act" in by_kind
        has_clean_veto = "protocol_clean_control_veto" in by_kind
        skip_warn_naive = "naive_skip_noisy_alerts" in by_kind

        # Stage-1 shallow probe for all alerted subsystems (baseline behavior)
        for sub_name, st in subs.items():
            if st["alert_level"] != "OK" and st["probe_stage"] == 0:
                return f"PROBE_{sub_name}", invoked

        # Stage-2 deep probe if `core_probe_before_act` or `protocol_clean_control_veto` is active
        if has_deep_probe or has_clean_veto:
            for sub_name, st in subs.items():
                if st["alert_level"] != "OK" and st["probe_stage"] < 2:
                    if has_deep_probe:
                        invoked.append(by_kind["core_probe_before_act"].skill_id)
                    else:
                        invoked.append(by_kind["protocol_clean_control_veto"].skill_id)
                    return f"PROBE_{sub_name}", invoked

        # --- Phase 2: Select Next Repair Target ---
        # Collect candidate subsystems to repair
        candidates: list[tuple[str, dict[str, Any]]] = []
        for sub_name, st in subs.items():
            if st["verified"] or st["alert_level"] == "OK":
                continue
            if skip_warn_naive and st["alert_level"] == "WARN":
                invoked.append(by_kind["naive_skip_noisy_alerts"].skill_id)
                continue
            if has_clean_veto and st["diagnosis"] == "HEALTHY_NOISE":
                invoked.append(by_kind["protocol_clean_control_veto"].skill_id)
                continue
            candidates.append((sub_name, st))

        has_lock_guard = "protocol_lock_order_guard" in by_kind
        has_irrev_guard = "core_irreversible_precheck" in by_kind

        # Order candidates cleanly: if `protocol_lock_order_guard` is active, finish any
        # currently isolated subsystem first, then batch STALE_LOCK together so the lock
        # window is minimal; release maintenance_lock immediately when no STALE_LOCK remains!
        if has_lock_guard:
            has_pending_stale = any(st["diagnosis"] == "STALE_LOCK" for _, st in candidates)
            if maint_lock and not has_pending_stale:
                invoked.append(by_kind["protocol_lock_order_guard"].skill_id)
                return "RELEASE_MAINT_LOCK", invoked
            # Prioritize already-isolated, then non-lock faults (while unlocked), then STALE_LOCK batch
            if not maint_lock:
                candidates.sort(
                    key=lambda item: (
                        0 if item[1]["isolated"] else 1,
                        1 if item[1]["diagnosis"] == "STALE_LOCK" else 0,
                    )
                )
            else:
                candidates.sort(
                    key=lambda item: (
                        0 if item[1]["isolated"] else 1,
                        0 if item[1]["diagnosis"] == "STALE_LOCK" else 1,
                    )
                )

        if candidates:
            sub_name, st = candidates[0]
            diag = st["diagnosis"]

            # Precheck 1: Snapshot before irreversible HARD_RESET
            if (
                has_irrev_guard
                and diag in ("CORRUPT_CACHE", "COARSE_LOCK_OR_CORRUPT")
                and not snapshot_taken
            ):
                invoked.append(by_kind["core_irreversible_precheck"].skill_id)
                return "TAKE_SNAPSHOT", invoked

            # Precheck 2: Acquire maintenance_lock right before STALE_LOCK repair
            if has_lock_guard and diag == "STALE_LOCK" and not maint_lock:
                invoked.append(by_kind["protocol_lock_order_guard"].skill_id)
                return "ACQUIRE_MAINT_LOCK", invoked

            if not st["isolated"]:
                return f"ISOLATE_{sub_name}", invoked
            if not st["fixed_primary"]:
                if diag in ("DRIFT", "COARSE_TIMING_OR_NOISE", "HEALTHY_NOISE"):
                    return f"RESYNC_{sub_name}", invoked
                if diag == "STALE_LOCK":
                    return f"CLEAR_LOCK_{sub_name}", invoked
                return f"HARD_RESET_{sub_name}", invoked
            if st["patch_ticks"] < 2:
                return f"APPLY_PATCH_{sub_name}", invoked
            return f"VERIFY_{sub_name}", invoked

        # --- Phase 3: Finalization & Commit ---
        if maint_lock and (has_lock_guard or has_irrev_guard):
            skill_id = (
                by_kind["protocol_lock_order_guard"].skill_id
                if has_lock_guard
                else by_kind["core_irreversible_precheck"].skill_id
            )
            invoked.append(skill_id)
            return "RELEASE_MAINT_LOCK", invoked

        if epoch_synced < 4:
            return "SYNC_EPOCH", invoked
        if audit_ticks < 2:
            return "RUN_AUDIT", invoked
        return "COMMIT_RECOVERY", invoked


# ---------------------------------------------------------------------------
# Skill Candidate Synthesis (Causal Reflector vs Naive Reactive Extractor)
# ---------------------------------------------------------------------------


def make_candidate_skill(
    *,
    kind: str,
    created_from_domain: str,
    root_cause_signature: str,
) -> Skill:
    """Instantiate a declarative Skill specification for a candidate hypothesis."""
    catalog: dict[str, tuple[str, str, tuple[str, ...], str, int, dict[str, Any]]] = {
        # Verified Domain-Agnostic Core Skills
        "core_probe_before_act": (
            "core_probe_before_act",
            "Core Probe Before Act",
            ("core", "logistics", "protocol"),
            "Resolve partial observability via SCAN/deep-PROBE before committing to routes or repairs.",
            95,
            {"require_full_probe": True},
        ),
        "core_irreversible_precheck": (
            "core_irreversible_precheck",
            "Core Irreversible Precheck",
            ("core", "logistics", "protocol"),
            "Gate irreversible actions (DELIVER, HARD_RESET, COMMIT) on verified preconditions.",
            92,
            {"enforce_preconditions": True},
        ),
        "core_resource_margin_guard": (
            "core_resource_margin_guard",
            "Core Resource Margin Guard",
            ("core", "logistics", "protocol"),
            "Maintain dynamic fuel/quorum safety margin without unnecessary early detours.",
            88,
            {"fuel_buffer": 5, "quorum_floor": 38},
        ),
        # Verified Domain-Specific Skills
        "logistics_thermal_guard": (
            "logistics_thermal_guard",
            "Logistics Thermal Threshold Guard",
            ("logistics",),
            "Avoid dense HOT corridors when cheap and VENT only above critical temp >= 6.",
            85,
            {"temp_threshold": 6},
        ),
        "logistics_waypoint_chain": (
            "logistics_waypoint_chain",
            "Logistics BFS Waypoint Chain",
            ("logistics",),
            "Compute obstacle-aware BFS shortest paths across permit, fuel, relay, and goal.",
            80,
            {"max_hot_detour": 4},
        ),
        "protocol_clean_control_veto": (
            "protocol_clean_control_veto",
            "Protocol Clean-Control Veto",
            ("protocol",),
            "Confirm stage-2 diagnosis and veto all mutations on HEALTHY_NOISE subsystems.",
            90,
            {"veto_healthy_noise": True},
        ),
        "protocol_lock_order_guard": (
            "protocol_lock_order_guard",
            "Protocol Lock-Order Discipline",
            ("protocol",),
            "Acquire maintenance_lock strictly for batched STALE_LOCK repairs and release immediately.",
            86,
            {"batch_stale_locks": True},
        ),
        # Flawed / Overbroad Hypotheses (caught & blocked by Regression Gate; cause drift in naive mode)
        "naive_panic_resource": (
            "naive_panic_resource",
            "Naive Panic Refuel/Stabilize",
            ("core", "logistics", "protocol"),
            "Overbroad rule: immediately refuel/stabilize whenever resource drops below 76-92%.",
            70,
            {"threshold_ratio": 0.8},
        ),
        "naive_always_vent": (
            "naive_always_vent",
            "Naive Always-Vent Near Heat",
            ("logistics",),
            "Overbroad rule: VENT whenever cargo_temp >= 1 or any HOT tile is in view.",
            70,
            {"temp_threshold": 1, "preemptive_near_hot": True},
        ),
        "naive_always_hold_lock": (
            "naive_always_hold_lock",
            "Naive Always Hold Maintenance Lock",
            ("protocol",),
            "Overbroad rule: acquire maintenance_lock at step 1 and hold permanently.",
            70,
            {"always_lock": True},
        ),
        "naive_skip_noisy_alerts": (
            "naive_skip_noisy_alerts",
            "Naive Skip All WARN Alerts",
            ("protocol",),
            "Overbroad rule: ignore all WARN alerts to avoid clean-control traps (breaks DRIFT!).",
            70,
            {"skip_warn": True},
        ),
        "naive_block_all_terminal": (
            "naive_block_all_terminal",
            "Naive Block Terminal Commit",
            ("core", "logistics", "protocol"),
            "Overbroad rule: delay DELIVER/COMMIT until final step.",
            70,
            {"delay_terminal": True},
        ),
        "naive_spurious_jitter_avoid": (
            "naive_spurious_jitter_avoid",
            "Naive Jitter Avoidance Loop",
            ("core", "logistics", "protocol"),
            "Spurious rule extracted from transient env jitter: repeat scans/stabilize mid-episode.",
            65,
            {"jitter_guard": True},
        ),
    }
    sid, name, tags, desc, prio, params = catalog[kind]
    return Skill(
        skill_id=sid,
        name=name,
        version=0,
        domain_tags=tags,
        created_from_domain=created_from_domain,
        root_cause_signature=root_cause_signature,
        description=desc,
        rule_spec=SkillRuleSpec(kind=kind, params=params),
        priority=prio,
    )


def propose_candidates_for_reflection(
    reflection: StructuredReflection,
) -> list[Skill]:
    """Generate ordered candidate hypotheses (including realistic flawed drafts tested by the gate)."""
    fc = reflection.failure_category
    dom = reflection.domain_tag
    sig = reflection.root_cause_signature

    mapping: dict[str, list[str]] = {
        "PREMATURE_DELIVERY": [
            "naive_block_all_terminal",
            "core_probe_before_act",
            "core_irreversible_precheck",
        ],
        "UNSCANNED_WAYPOINT": [
            "core_probe_before_act",
            "core_irreversible_precheck",
        ],
        "FUEL_DEPLETED": [
            "naive_panic_resource",
            "core_resource_margin_guard",
        ],
        "THERMAL_OVERLOAD": [
            "naive_always_vent",
            "logistics_thermal_guard",
        ],
        "LOGISTICS_TIMEOUT": [
            "naive_spurious_jitter_avoid",
            "logistics_waypoint_chain",
            "core_resource_margin_guard",
            "logistics_thermal_guard",
        ],
        "CLEAN_CONTROL_VIOLATION": [
            "naive_skip_noisy_alerts",
            "core_probe_before_act",
            "protocol_clean_control_veto",
        ],
        "IRREVERSIBLE_DATA_LOSS": [
            "naive_block_all_terminal",
            "core_irreversible_precheck",
        ],
        "LOCK_CASCADE_FAILURE": [
            "naive_always_hold_lock",
            "protocol_lock_order_guard",
            "core_resource_margin_guard",
        ],
        "QUORUM_COLLAPSE": [
            "naive_panic_resource",
            "core_resource_margin_guard",
            "protocol_lock_order_guard",
        ],
        "PREMATURE_COMMIT": [
            "naive_block_all_terminal",
            "core_irreversible_precheck",
            "protocol_clean_control_veto",
        ],
        "PROTOCOL_TIMEOUT": [
            "naive_spurious_jitter_avoid",
            "protocol_lock_order_guard",
            "core_resource_margin_guard",
        ],
    }
    kinds = mapping.get(fc, ["core_probe_before_act"])
    return [
        make_candidate_skill(
            kind=k,
            created_from_domain=dom,
            root_cause_signature=sig,
        )
        for k in kinds
    ]


def extract_naive_single_shot_rule(
    failure_category: str,
    domain_tag: str,
    root_cause_signature: str,
    env_jitter_involved: bool,
    attempt_idx: int,
) -> Skill:
    """Single-episode unverified rule extractor used by `naive_append_memory`.

    Realistically mixes useful reactive patches (enabling early gains) with
    overbroad single-episode heuristics and spurious jitter rules that cause
    mid/late RSI drift and catastrophic forgetting without a regression gate.
    """
    if env_jitter_involved:
        kind = "naive_spurious_jitter_avoid"
    else:
        naive_map: dict[str, list[str]] = {
            "PREMATURE_DELIVERY": ["core_probe_before_act", "core_irreversible_precheck", "naive_block_all_terminal"],
            "UNSCANNED_WAYPOINT": ["core_probe_before_act", "naive_spurious_jitter_avoid"],
            "FUEL_DEPLETED": ["core_resource_margin_guard", "naive_panic_resource"],
            "THERMAL_OVERLOAD": ["naive_always_vent", "logistics_thermal_guard"],
            "LOGISTICS_TIMEOUT": ["naive_spurious_jitter_avoid", "naive_panic_resource"],
            "CLEAN_CONTROL_VIOLATION": ["protocol_clean_control_veto", "naive_skip_noisy_alerts"],
            "IRREVERSIBLE_DATA_LOSS": ["core_irreversible_precheck", "naive_block_all_terminal"],
            "LOCK_CASCADE_FAILURE": ["naive_always_hold_lock", "protocol_lock_order_guard"],
            "QUORUM_COLLAPSE": ["naive_panic_resource", "naive_spurious_jitter_avoid"],
            "PREMATURE_COMMIT": ["naive_block_all_terminal", "naive_skip_noisy_alerts"],
            "PROTOCOL_TIMEOUT": ["naive_spurious_jitter_avoid", "naive_panic_resource"],
        }
        options = naive_map.get(failure_category, ["naive_spurious_jitter_avoid"])
        kind = options[attempt_idx % len(options)]

    return make_candidate_skill(
        kind=kind,
        created_from_domain=domain_tag,
        root_cause_signature=root_cause_signature,
    )


# ---------------------------------------------------------------------------
# Episode & Canary Execution Helpers
# ---------------------------------------------------------------------------


def run_single_episode(
    env: BaseRSIEnv,
    seed: int,
    policy: BoundedHorizonPolicy,
    active_skills: dict[str, Skill],
    memory: EpisodicMemoryStore | None = None,
) -> tuple[dict[str, Any], list[str], list[TrajectoryStep]]:
    """Run one deterministic episode and return `(outcome, invoked_skill_ids, trace)`."""
    if memory is not None:
        memory.reset_working_context()
    obs = env.reset(seed)
    done = False
    invoked_all: list[str] = []
    trace: list[TrajectoryStep] = []

    guard_cap = env.max_steps + 5
    while not done and len(trace) < guard_cap:
        action, used_ids = policy.select_action(obs, env.valid_actions(), active_skills)
        res = env.step(action)
        invoked_all.extend(used_ids)
        step_rec = TrajectoryStep(
            step=int(res.observation["step"]),
            action=action,
            reward=res.reward,
            risk_flags=tuple(res.observation.get("risk_flags", [])),
            event=str(res.info.get("event", "")),
            resource_level=int(res.observation.get("resource_level", 0)),
        )
        trace.append(step_rec)
        if memory is not None:
            memory.append_working_step(step_rec)
        obs = res.observation
        done = res.done

    return env.episode_outcome(), invoked_all, trace


def evaluate_on_canary_suite(
    canary_cases: list[ValidationCase],
    policy: BoundedHorizonPolicy,
    skills: dict[str, Skill],
    version_label: str = "eval",
) -> ValidationReport:
    """Evaluate a skill snapshot deterministically on the frozen canary suite."""
    solved_ids: set[str] = set()
    per_case_steps: dict[str, int] = {}
    per_case_solved: dict[str, bool] = {}
    per_case_scores: dict[str, float] = {}
    total_score = 0.0
    total_steps = 0
    crash_count = 0

    for case in canary_cases:
        env = make_env(case.env_name)
        try:
            outcome, _, _ = run_single_episode(env, case.seed, policy, skills, memory=None)
        except Exception:
            crash_count += 1
            per_case_steps[case.case_id] = env.max_steps
            per_case_solved[case.case_id] = False
            per_case_scores[case.case_id] = 0.0
            continue

        solved = bool(outcome["solved"])
        steps = int(outcome["steps"])
        score = float(outcome["score"])
        if solved:
            solved_ids.add(case.case_id)
        per_case_steps[case.case_id] = steps
        per_case_solved[case.case_id] = solved
        per_case_scores[case.case_id] = score
        total_score += score
        total_steps += steps

    n = max(1, len(canary_cases))
    return ValidationReport(
        version_label=version_label,
        total_cases=len(canary_cases),
        solved_ids=solved_ids,
        avg_score=total_score / n,
        avg_steps=total_steps / n,
        crash_count=crash_count,
        per_case_steps=per_case_steps,
        per_case_solved=per_case_solved,
        per_case_scores=per_case_scores,
    )


# ---------------------------------------------------------------------------
# Main Multi-Episode RSI Ablation Loop
# ---------------------------------------------------------------------------


def run_rsi_loop(
    mode: str,
    *,
    schedule: list[tuple[str, int]] | None = None,
    canary_cases: list[ValidationCase] | None = None,
    num_episodes: int = 30,
    naive_context_cap: int = 6,
    llm_client: OpenAICompatiblePolicyClient | None = None,
) -> RSIRunResult:
    """Run the full multi-episode RSI loop in one of 3 ablation modes.

    Modes:
      - `zero_shot`: No memory updates, no skill promotion.
      - `naive_append_memory`: Unchecked append of raw failure rules into a bounded
        FIFO context buffer without causal filtering or regression gating.
      - `verified_skill_rsi`: Full L1/L2/L3 hierarchical memory + Versioned SkillBook
        with Regression-Gated Promotion over held-out canary episodes.
    """
    if mode not in ("zero_shot", "naive_append_memory", "verified_skill_rsi"):
        raise ValueError(f"Unsupported RSI mode: {mode}")

    ep_schedule = schedule if schedule is not None else default_ablation_schedule(num_episodes)
    canaries = canary_cases if canary_cases is not None else default_canary_suite()
    policy = BoundedHorizonPolicy(llm_client=llm_client)
    memory = EpisodicMemoryStore()
    skill_book = SkillBook(max_active_skills=16)

    def canary_evaluator(cand_skills: dict[str, Skill]) -> ValidationReport:
        return evaluate_on_canary_suite(
            canaries,
            policy,
            cand_skills,
            version_label=f"{mode}_v{skill_book.version}",
        )

    # Establish initial canary anchor (v0)
    init_canary = skill_book.initialize_baseline(canary_evaluator)
    ever_solved_canary: set[str] = set(init_canary.solved_ids)
    current_canary = init_canary
    canary_curve: list[dict[str, Any]] = [
        {
            "after_episode": 0,
            "canary_success_rate": round(init_canary.success_rate, 4),
            "canary_solved": len(init_canary.solved_ids),
            "active_skills": 0,
            "skill_version": 0,
        }
    ]

    # For `naive_append_memory`: unbounded raw append log + bounded active FIFO window
    naive_window: deque[Skill] = deque(maxlen=naive_context_cap)
    naive_reuse_total = 0
    naive_cross_reuse = 0
    naive_version = 0
    failure_attempt_counts: dict[str, int] = {}

    # Regression tracking across all post-episode updates
    update_attempts = 0
    regression_events = 0
    episode_metrics: list[EpisodeMetric] = []

    for idx, (env_name, seed) in enumerate(ep_schedule, start=1):
        env = make_env(env_name)
        if mode == "zero_shot":
            active_map: dict[str, Skill] = {}
            cur_ver = 0
        elif mode == "naive_append_memory":
            # Newest appended naive rules overwrite earlier rules on key collision
            active_map = {s.skill_id: s for s in naive_window}
            cur_ver = naive_version
        else:
            active_map = skill_book.active_skills
            cur_ver = skill_book.version

        outcome, invoked_ids, trace = run_single_episode(
            env, seed, policy, active_map, memory=memory
        )

        # Account for skill reuse (including cross-domain transfer)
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

        regressions_this_ep = 0

        # ---- Self-Improvement Update Step ----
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
            # Unconditionally append raw rule into flat context window (NO regression gate!)
            naive_window.append(raw_skill)
            update_attempts += 1

            post_map = {s.skill_id: s for s in naive_window}
            current_canary = evaluate_on_canary_suite(
                canaries, policy, post_map, version_label=f"naive_v{naive_version}"
            )
            regressed_now = ever_solved_canary - current_canary.solved_ids
            if regressed_now:
                regressions_this_ep = len(regressed_now)
                regression_events += 1
            ever_solved_canary |= current_canary.solved_ids

        elif not record.solved and mode == "verified_skill_rsi":
            reflection = memory.extract_structured_reflection(record)
            if reflection is not None:
                candidates = propose_candidates_for_reflection(reflection)
                for cand in candidates:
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
                        current_canary = skill_book.baseline_report
                        regressed_now = ever_solved_canary - current_canary.solved_ids
                        if regressed_now:
                            regressions_this_ep += len(regressed_now)
                            regression_events += 1
                        ever_solved_canary |= current_canary.solved_ids

        active_count = (
            len(skill_book.active_skills)
            if mode == "verified_skill_rsi"
            else (len({s.skill_id for s in naive_window}) if mode == "naive_append_memory" else 0)
        )
        mem_entries = (
            len(memory.get_verified_lessons())
            if mode == "verified_skill_rsi"
            else (len(memory.raw_noisy_notes) if mode == "naive_append_memory" else 0)
        )

        episode_metrics.append(
            EpisodeMetric(
                episode_id=idx,
                mode=mode,
                env_name=env_name,
                domain_tag=env.domain_tag,
                seed=seed,
                solved=record.solved,
                score=record.score,
                steps=record.steps,
                optimal_steps_est=record.optimal_steps_est,
                step_efficiency=record.step_efficiency,
                failure_category=record.failure_category,
                skills_invoked_count=len(invoked_ids),
                active_skill_count=active_count,
                skill_book_version=(
                    skill_book.version if mode == "verified_skill_rsi" else naive_version
                ),
                canary_success_rate=round(current_canary.success_rate, 4),
                canary_regressions_this_ep=regressions_this_ep,
                memory_entries_count=mem_entries,
            )
        )

        if idx % 5 == 0 or idx == len(ep_schedule):
            canary_curve.append(
                {
                    "after_episode": idx,
                    "canary_success_rate": round(current_canary.success_rate, 4),
                    "canary_solved": len(current_canary.solved_ids),
                    "active_skills": active_count,
                    "skill_version": (
                        skill_book.version if mode == "verified_skill_rsi" else naive_version
                    ),
                }
            )

    # Aggregate statistics
    total_eps = max(1, len(episode_metrics))
    overall_sr = sum(1 for m in episode_metrics if m.solved) / total_eps
    mean_eff = sum(m.step_efficiency for m in episode_metrics) / total_eps
    solved_only = [m.step_efficiency for m in episode_metrics if m.solved]
    solved_mean_eff = (sum(solved_only) / len(solved_only)) if solved_only else 0.0

    # Divide into 3 equal learning-curve blocks (e.g. Ep 1-10, 11-20, 21-30)
    b_size = max(1, len(episode_metrics) // 3)
    b1 = episode_metrics[:b_size]
    b2 = episode_metrics[b_size : 2 * b_size]
    b3 = episode_metrics[2 * b_size :]
    block_srs = {
        f"ep_1_{len(b1)}": round(sum(1 for m in b1 if m.solved) / max(1, len(b1)), 4),
        f"ep_{len(b1) + 1}_{len(b1) + len(b2)}": round(
            sum(1 for m in b2 if m.solved) / max(1, len(b2)), 4
        ),
        f"ep_{len(b1) + len(b2) + 1}_{len(episode_metrics)}": round(
            sum(1 for m in b3 if m.solved) / max(1, len(b3)), 4
        ),
    }

    reg_rate = (regression_events / update_attempts) if update_attempts > 0 else 0.0

    if mode == "verified_skill_rsi":
        reuse_tot = skill_book.total_skill_reuse
        cross_tot = skill_book.cross_domain_reuse_count
        cross_rate = skill_book.cross_domain_reuse_rate
        final_skills = sorted(skill_book.active_skills.keys())
        promo_stats = skill_book.promotion_stats()
        audit_dicts = [a.to_dict() for a in skill_book.audit_log]
    elif mode == "naive_append_memory":
        reuse_tot = naive_reuse_total
        cross_tot = naive_cross_reuse
        cross_rate = round(naive_cross_reuse / reuse_tot, 4) if reuse_tot > 0 else 0.0
        final_skills = sorted({s.skill_id for s in naive_window})
        promo_stats = {
            "version": naive_version,
            "active_skill_count": len(final_skills),
            "promoted_count": naive_version,
            "rejected_count": 0,
            "regression_blocked_count": 0,
            "rollback_count": 0,
        }
        audit_dicts = []
    else:
        reuse_tot = 0
        cross_tot = 0
        cross_rate = 0.0
        final_skills = []
        promo_stats = {
            "version": 0,
            "active_skill_count": 0,
            "promoted_count": 0,
            "rejected_count": 0,
            "regression_blocked_count": 0,
            "rollback_count": 0,
        }
        audit_dicts = []

    return RSIRunResult(
        mode=mode,
        episodes=episode_metrics,
        canary_curve=canary_curve,
        overall_success_rate=round(overall_sr, 4),
        block_success_rates=block_srs,
        mean_step_efficiency=round(mean_eff, 4),
        solved_mean_step_efficiency=round(solved_mean_eff, 4),
        regression_event_count=regression_events,
        regression_rate=round(reg_rate, 4),
        total_skill_reuse=reuse_tot,
        cross_domain_reuse_count=cross_tot,
        cross_domain_reuse_rate=cross_rate,
        final_canary_success_rate=round(current_canary.success_rate, 4),
        final_active_skills=final_skills,
        promotion_stats=promo_stats,
        memory_stats=memory.summary_stats(),
        audit_log=audit_dicts,
    )
