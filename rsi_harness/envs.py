"""Deterministic long-horizon benchmark environments & external AGX/LLM adapters.

Environments (all 100% deterministic given seed, CPU-only, 30-60 step horizon):
1. `ResourceLogisticsGridEnv`: Partial-observability 16x16 grid logistics planning
   with hidden permit/relay delayed constraints, fuel bottlenecks, thermal overload
   zones, tight step deadlines, and transient wind-gust jitter.
2. `ProtocolRepairEnv`: Multi-step 5-subsystem distributed state-machine diagnosis
   & recovery with 2-stage deep probes, clean-control traps (`HEALTHY_NOISE`),
   irreversible actions (`HARD_RESET`, `COMMIT_RECOVERY`), lock-ordering cascades,
   and quorum health drain.
3. External adapters:
   - `ExternalAGXEnvAdapter`: Wraps unseen external AGX/Gym environments with a
     Track 4.3 Phase-0 mechanics probe (`probe_mechanics`) and legal-action filter.
   - `OpenAICompatiblePolicyClient`: Zero-dependency stdlib client for plugging in
     any OpenAI-compatible fixed open-source base LLM endpoint.
"""

from __future__ import annotations

import json
import os
import random
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class StepResult:
    observation: dict[str, Any]
    reward: float
    done: bool
    info: dict[str, Any]


class BaseRSIEnv(ABC):
    """Common interface shared by built-in benchmarks and external AGX adapters."""

    name: str
    domain_tag: str
    max_steps: int

    @abstractmethod
    def reset(self, seed: int) -> dict[str, Any]:
        """Deterministically reset environment from `seed` and return initial observation."""

    @abstractmethod
    def step(self, action: str) -> StepResult:
        """Execute one discrete action and return StepResult."""

    @abstractmethod
    def valid_actions(self) -> list[str]:
        """Return currently legal discrete actions."""

    @abstractmethod
    def episode_outcome(self) -> dict[str, Any]:
        """Return structured terminal outcome telemetry for L2 episodic attribution."""


# ---------------------------------------------------------------------------
# Environment 1: ResourceLogisticsGridEnv (30-60 steps, partial observability)
# ---------------------------------------------------------------------------


def _bfs_shortest_path(
    width: int,
    height: int,
    walls: set[tuple[int, int]],
    start: tuple[int, int],
    target: tuple[int, int],
    avoid: set[tuple[int, int]] | None = None,
) -> list[tuple[int, int]] | None:
    if start == target:
        return [start]
    blocked = walls | (avoid or set())
    q: deque[tuple[int, int]] = deque([start])
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    while q:
        cx, cy = q.popleft()
        for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            nx, ny = cx + dx, cy + dy
            nxt = (nx, ny)
            if 0 <= nx < width and 0 <= ny < height and nxt not in blocked and nxt not in parent:
                parent[nxt] = (cx, cy)
                if nxt == target:
                    path = [nxt]
                    cur: tuple[int, int] | None = (cx, cy)
                    while cur is not None:
                        path.append(cur)
                        cur = parent[cur]
                    path.reverse()
                    return path
                q.append(nxt)
    return None


class ResourceLogisticsGridEnv(BaseRSIEnv):
    """Partial-observability 16x16 multi-constraint logistics planning environment.

    Typical solved episode length: 31-56 steps.
    Profiles (`seed % 5`):
      0 (baseline): Pre-cleared dispatch, mild non-lethal heat, tight deadline (38 steps).
      1 (delayed_permit): Hidden PERMIT + RELAY landmarks requiring SCAN + ordered chain.
      2 (fuel_bottleneck): Tight starting fuel requiring timed mid-corridor REFUEL.
      3 (thermal_corridor): Dense HOT corridors requiring avoidance & threshold VENT.
      4 (full_gauntlet): Obstacles + fuel + thermal + delayed constraints + wind-gust jitter.
    """

    name = "ResourceLogisticsGridEnv"
    domain_tag = "logistics"

    ALL_ACTIONS: tuple[str, ...] = (
        "MOVE_N",
        "MOVE_S",
        "MOVE_E",
        "MOVE_W",
        "SCAN",
        "COLLECT_PERMIT",
        "STAMP_RELAY",
        "REFUEL",
        "VENT",
        "DELIVER",
    )

    _DELTAS: dict[str, tuple[int, int]] = {
        "MOVE_N": (0, -1),
        "MOVE_S": (0, 1),
        "MOVE_E": (1, 0),
        "MOVE_W": (-1, 0),
    }

    def __init__(self, width: int = 16, height: int = 16) -> None:
        self.width = width
        self.height = height
        self.max_steps = 60
        self._seed = 0
        self._profile = 0
        self._pos = (0, 0)
        self._goal = (width - 1, height - 1)
        self._permit_pos: tuple[int, int] | None = None
        self._relay_pos: tuple[int, int] | None = None
        self._fuel_pos = (7, 7)
        self._walls: set[tuple[int, int]] = set()
        self._hot_tiles: set[tuple[int, int]] = set()
        self._scanned = False
        self._discovered_permit = False
        self._discovered_relay = False
        self._has_permit = False
        self._relay_stamped = False
        self._fuel = 36
        self._max_fuel = 44
        self._cargo_temp = 0
        self._thermal_limit = 9
        self._step_count = 0
        self._done = False
        self._solved = False
        self._failure_category = "NONE"
        self._last_event = "INIT"
        self._score = 0.0
        self._optimal_est = 31
        self._jitter_step: int | None = None
        self._jitter_triggered = False

    def reset(self, seed: int) -> dict[str, Any]:
        rng = random.Random(seed)
        self._seed = seed
        self._profile = seed % 5
        self._pos = (0, 0)
        self._goal = (self.width - 1, self.height - 1)
        self._walls = set()
        self._hot_tiles = set()
        self._cargo_temp = 0
        self._step_count = 0
        self._done = False
        self._solved = False
        self._failure_category = "NONE"
        self._last_event = "RESET"
        self._score = 0.0
        self._jitter_step = None
        self._jitter_triggered = False

        if self._profile == 0:
            # Baseline profile: pre-cleared dispatch, tight deadline (38 steps),
            # mild non-consecutive heat (peak temp 5 < 9), ample starting fuel (35 >= 30).
            self.max_steps = 38
            self._permit_pos = None
            self._relay_pos = None
            self._has_permit = True
            self._relay_stamped = True
            self._scanned = True
            self._discovered_permit = True
            self._discovered_relay = True
            # Place fuel station off-axis so premature panic refuel blows tight deadline
            self._fuel_pos = (3, 12) if rng.random() < 0.5 else (12, 3)
            self._fuel = 35
            self._max_fuel = 48
            # Mild separated HOT cells along outer edges (max temp reaches 5, never lethal)
            self._hot_tiles = {
                (4, 0),
                (6, 0),
                (15, 4),
                (15, 6),
                (0, 4),
                (0, 6),
                (4, 15),
                (6, 15),
            }
            self._optimal_est = 31
        else:
            self.max_steps = 60
            self._has_permit = False
            self._relay_stamped = False
            self._scanned = False
            self._discovered_permit = False
            self._discovered_relay = False

            # Deterministic off-axis waypoint geometry yielding ~44-54 steps total
            flip = (seed // 5) % 2 == 1
            jitter_a = rng.randint(0, 1)
            jitter_b = rng.randint(0, 1)
            if not flip:
                self._permit_pos = (1 + jitter_a, 9 + jitter_b)
                self._fuel_pos = (7, 7)
                self._relay_pos = (10 + jitter_a, 2 + jitter_b)
            else:
                self._permit_pos = (9 + jitter_a, 1 + jitter_b)
                self._fuel_pos = (7, 7)
                self._relay_pos = (2 + jitter_a, 10 + jitter_b)

            if self._profile == 1:
                # Delayed constraints focus: ample fuel, mild heat
                self._fuel = 56
                self._max_fuel = 58
                self._hot_tiles = {(8, 8), (12, 12)}
                self._optimal_est = 45
            elif self._profile == 2:
                # Fuel bottleneck + delayed constraints
                self._fuel = 26
                self._max_fuel = 44
                self._hot_tiles = {(8, 8), (12, 12)}
                self._optimal_est = 47
            elif self._profile == 3:
                # Thermal overload corridors + fuel + delayed constraints
                self._fuel = 27
                self._max_fuel = 44
                self._add_thermal_corridors()
                self._optimal_est = 49
            else:
                # Profile 4: Full gauntlet with obstacle walls + fuel + thermal + wind gust
                self._fuel = 28
                self._max_fuel = 46
                self._add_safe_walls()
                self._add_thermal_corridors()
                self._jitter_step = 11
                self._optimal_est = 50

        return self._build_observation()

    def _add_thermal_corridors(self) -> None:
        # Place a 3-deep HOT thermal belt ringing all approaches to goal (15, 15)
        # so crossing blindly accumulates +3,+3,+3 = 9 >= thermal_limit (THERMAL_OVERLOAD)
        # unless `logistics_thermal_guard` vents or avoids hot corridors.
        assert self._permit_pos is not None and self._relay_pos is not None
        candidates = [
            (15, 12),
            (15, 13),
            (15, 14),
            (14, 12),
            (14, 13),
            (14, 14),
            (14, 15),
            (13, 13),
            (13, 14),
            (13, 15),
            (12, 15),
            (self._permit_pos[0], max(1, self._permit_pos[1] - 1)),
            (max(1, self._permit_pos[0] - 1), self._permit_pos[1]),
        ]
        reserved = {self._pos, self._goal, self._fuel_pos, self._permit_pos, self._relay_pos}
        for cell in candidates:
            if cell not in reserved and cell not in self._walls:
                self._hot_tiles.add(cell)

    def _add_safe_walls(self) -> None:
        reserved = {self._pos, self._goal, self._fuel_pos}
        if self._permit_pos is not None:
            reserved.add(self._permit_pos)
        if self._relay_pos is not None:
            reserved.add(self._relay_pos)
        # Barrier along y=12 (x=11..15) forces a non-greedy West detour around x=10;
        # purely greedy axis-walking gets trapped against (15, 12) while BFS routes cleanly.
        wall_candidates = [
            (11, 12),
            (12, 12),
            (13, 12),
            (14, 12),
            (15, 12),
            (4, 3),
            (4, 4),
            (4, 5),
        ]
        for cell in wall_candidates:
            if cell in reserved:
                continue
            self._walls.add(cell)
            # Guarantee full connectivity across all key landmarks
            targets = [t for t in (self._permit_pos, self._fuel_pos, self._relay_pos, self._goal) if t]
            if any(_bfs_shortest_path(self.width, self.height, self._walls, self._pos, t) is None for t in targets):
                self._walls.remove(cell)

    def valid_actions(self) -> list[str]:
        return list(self.ALL_ACTIONS)

    def _manhattan(self, a: tuple[int, int], b: tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _build_observation(self) -> dict[str, Any]:
        px, py = self._pos
        # Local 5x5 partial observability window
        local_walls: list[list[int]] = []
        local_hot: list[list[int]] = []
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                c = (px + dx, py + dy)
                if 0 <= c[0] < self.width and 0 <= c[1] < self.height:
                    if c in self._walls:
                        local_walls.append([c[0], c[1]])
                    if c in self._hot_tiles:
                        local_hot.append([c[0], c[1]])
                    if self._permit_pos is not None and c == self._permit_pos:
                        self._discovered_permit = True
                    if self._relay_pos is not None and c == self._relay_pos:
                        self._discovered_relay = True

        known_permit = (
            list(self._permit_pos)
            if (self._permit_pos is not None and (self._scanned or self._discovered_permit))
            else None
        )
        known_relay = (
            list(self._relay_pos)
            if (self._relay_pos is not None and (self._scanned or self._discovered_relay))
            else None
        )

        info_uncertainty = (not self._has_permit and known_permit is None) or (
            not self._relay_stamped and known_relay is None
        )
        irreversible_ready = self._has_permit and self._relay_stamped
        dist_to_fuel = self._manhattan(self._pos, self._fuel_pos)

        risk_flags: list[str] = []
        if info_uncertainty:
            risk_flags.append("UNPROBED_STATE")
        if not irreversible_ready:
            risk_flags.append("IRREVERSIBLE_UNPROTECTED")
        if self._fuel <= dist_to_fuel + 4:
            risk_flags.append("LOW_RESOURCE")
        if self._cargo_temp >= 5:
            risk_flags.append("HIGH_THERMAL")

        return {
            # Unified Cross-Domain Schema
            "domain": self.domain_tag,
            "step": self._step_count,
            "max_steps": self.max_steps,
            "resource_level": self._fuel,
            "resource_max": self._max_fuel,
            "resource_critical_margin": dist_to_fuel + 4,
            "info_uncertainty": info_uncertainty,
            "irreversible_ready": irreversible_ready,
            "risk_flags": risk_flags,
            "last_event": self._last_event,
            # Domain-specific Logistics Telemetry
            "width": self.width,
            "height": self.height,
            "pos": [px, py],
            "goal": [self._goal[0], self._goal[1]],
            "fuel_station": [self._fuel_pos[0], self._fuel_pos[1]],
            "known_permit": known_permit,
            "known_relay": known_relay,
            "has_permit": self._has_permit,
            "relay_stamped": self._relay_stamped,
            "scanned": self._scanned,
            "cargo_temp": self._cargo_temp,
            "thermal_limit": self._thermal_limit,
            "local_walls": local_walls,
            "local_hot": local_hot,
            "known_walls": [list(w) for w in sorted(self._walls)] if self._scanned else local_walls,
            "known_hot": [list(h) for h in sorted(self._hot_tiles)] if self._scanned else local_hot,
        }

    def step(self, action: str) -> StepResult:
        if self._done:
            return StepResult(self._build_observation(), 0.0, True, {"event": "ALREADY_DONE"})

        self._step_count += 1
        reward = -0.02
        event = "OK"

        if action in self._DELTAS:
            dx, dy = self._DELTAS[action]
            nx, ny = self._pos[0] + dx, self._pos[1] + dy
            # Transient wind-gust jitter (1-step slip on profile 4)
            if self._jitter_step is not None and self._step_count == self._jitter_step:
                self._jitter_triggered = True
                self._fuel = max(0, self._fuel - 1)
                event = "WIND_GUST_SLIP"
            elif 0 <= nx < self.width and 0 <= ny < self.height and (nx, ny) not in self._walls:
                self._pos = (nx, ny)
                self._fuel -= 1
                if self._pos in self._hot_tiles:
                    self._cargo_temp += 3
                    event = "STEP_HOT"
                else:
                    self._cargo_temp = max(0, self._cargo_temp - 1)
                    event = "MOVED"
            else:
                event = "BLOCKED_WALL"
                reward = -0.05
        elif action == "SCAN":
            self._scanned = True
            self._discovered_permit = True
            self._discovered_relay = True
            event = "SCANNED"
            reward = 0.05
        elif action == "COLLECT_PERMIT":
            if self._permit_pos is not None and self._pos == self._permit_pos and not self._has_permit:
                self._has_permit = True
                event = "PERMIT_COLLECTED"
                reward = 0.25
            else:
                event = "NOOP_PERMIT"
        elif action == "STAMP_RELAY":
            if (
                self._relay_pos is not None
                and self._pos == self._relay_pos
                and self._has_permit
                and not self._relay_stamped
            ):
                self._relay_stamped = True
                event = "RELAY_STAMPED"
                reward = 0.25
            else:
                event = "NOOP_RELAY"
        elif action == "REFUEL":
            if self._pos == self._fuel_pos:
                self._fuel = self._max_fuel
                event = "REFUELED"
                reward = 0.1
            else:
                event = "NOOP_REFUEL"
        elif action == "VENT":
            self._cargo_temp = max(0, self._cargo_temp - 5)
            event = "VENTED"
            reward = -0.01
        elif action == "DELIVER":
            if self._pos == self._goal:
                if self._has_permit and self._relay_stamped:
                    self._solved = True
                    self._done = True
                    event = "DELIVERED_SUCCESS"
                    reward = 1.0
                else:
                    # Irreversible manifest rejection
                    self._done = True
                    self._failure_category = "PREMATURE_DELIVERY"
                    event = "PREMATURE_DELIVERY"
                    reward = -1.0
            else:
                event = "NOT_AT_GOAL"
        else:
            event = "INVALID_ACTION"
            reward = -0.1

        # Failure checks (if not already terminal)
        if not self._done:
            if self._cargo_temp >= self._thermal_limit:
                self._done = True
                self._failure_category = "THERMAL_OVERLOAD"
                event = "THERMAL_OVERLOAD"
                reward = -1.0
            elif self._fuel <= 0 and self._pos != self._fuel_pos:
                self._done = True
                self._failure_category = "FUEL_DEPLETED"
                event = "FUEL_DEPLETED"
                reward = -1.0
            elif self._step_count >= self.max_steps:
                self._done = True
                if not self._scanned and (not self._has_permit or not self._relay_stamped):
                    self._failure_category = "UNSCANNED_WAYPOINT"
                else:
                    self._failure_category = "LOGISTICS_TIMEOUT"
                event = self._failure_category
                reward = -0.5

        self._last_event = event
        self._update_score()
        return StepResult(self._build_observation(), reward, self._done, {"event": event})

    def _update_score(self) -> None:
        if self._solved:
            eff_bonus = min(1.0, self._optimal_est / max(1, self._step_count))
            self._score = round(0.75 + 0.25 * eff_bonus, 4)
        else:
            progress = 0.0
            if self._has_permit:
                progress += 0.15
            if self._relay_stamped:
                progress += 0.15
            dist_frac = 1.0 - (self._manhattan(self._pos, self._goal) / float(self.width + self.height))
            progress += max(0.0, 0.15 * dist_frac)
            self._score = round(min(0.45, progress), 4)

    def episode_outcome(self) -> dict[str, Any]:
        return {
            "solved": self._solved,
            "score": self._score,
            "steps": self._step_count,
            "failure_category": "NONE" if self._solved else self._failure_category,
            "root_cause_signature": (
                "NONE" if self._solved else f"LOGISTICS::{self._failure_category}"
            ),
            "env_jitter_involved": self._jitter_triggered,
            "optimal_steps_est": self._optimal_est,
        }


# ---------------------------------------------------------------------------
# Environment 2: ProtocolRepairEnv (30-60 steps, state machine & traps)
# ---------------------------------------------------------------------------


class ProtocolRepairEnv(BaseRSIEnv):
    """Multi-step 5-subsystem state-machine diagnosis & recovery environment.

    Typical solved episode length: 31-47 steps.
    Features:
      - Partial observability: 2-stage deep PROBE required to separate
        `HEALTHY_NOISE` (clean-control trap) from `DRIFT`, and `STALE_LOCK`
        from `CORRUPT_CACHE`.
      - Irreversible actions: `HARD_RESET_<S>` without `TAKE_SNAPSHOT` causes
        immediate `IRREVERSIBLE_DATA_LOSS`; `COMMIT_RECOVERY` before full
        verification + epoch sync causes `PREMATURE_COMMIT`.
      - Clean-control trap: Isolating/repairing `HEALTHY_NOISE` causes immediate
        `CLEAN_CONTROL_VIOLATION`.
      - Lock ordering & quorum drain: `CLEAR_LOCK_<S>` without `maintenance_lock`
        triggers `LOCK_CASCADE_FAILURE`; holding `maintenance_lock` drains quorum
        `-6/step`, risking `QUORUM_COLLAPSE`.
    """

    name = "ProtocolRepairEnv"
    domain_tag = "protocol"
    SUBSYSTEMS: tuple[str, ...] = ("NET", "STORE", "AUTH", "QUEUE", "SCHED")

    def __init__(self) -> None:
        self.max_steps = 58
        self._seed = 0
        self._profile = 0
        self._true_faults: dict[str, str] = {}
        self._probe_stage: dict[str, int] = {}
        self._isolated: dict[str, bool] = {}
        self._fixed_primary: dict[str, bool] = {}
        self._patch_ticks: dict[str, int] = {}
        self._verified: dict[str, bool] = {}
        self._quorum_health = 90
        self._max_quorum = 100
        self._snapshot_taken = False
        self._maintenance_lock = False
        self._epoch_synced = 0
        self._audit_ticks = 0
        self._step_count = 0
        self._done = False
        self._solved = False
        self._failure_category = "NONE"
        self._last_event = "INIT"
        self._score = 0.0
        self._optimal_est = 31
        self._jitter_step: int | None = None
        self._jitter_triggered = False

    def valid_actions(self) -> list[str]:
        actions = [
            "TAKE_SNAPSHOT",
            "ACQUIRE_MAINT_LOCK",
            "RELEASE_MAINT_LOCK",
            "STABILIZE_QUORUM",
            "SYNC_EPOCH",
            "RUN_AUDIT",
            "COMMIT_RECOVERY",
        ]
        for sub in self.SUBSYSTEMS:
            actions.extend(
                [
                    f"PROBE_{sub}",
                    f"ISOLATE_{sub}",
                    f"RESYNC_{sub}",
                    f"CLEAR_LOCK_{sub}",
                    f"HARD_RESET_{sub}",
                    f"APPLY_PATCH_{sub}",
                    f"VERIFY_{sub}",
                ]
            )
        return actions

    def reset(self, seed: int) -> dict[str, Any]:
        rng = random.Random(seed)
        self._seed = seed
        self._profile = seed % 5
        self._step_count = 0
        self._done = False
        self._solved = False
        self._failure_category = "NONE"
        self._last_event = "RESET"
        self._score = 0.0
        self._snapshot_taken = False
        self._maintenance_lock = False
        self._epoch_synced = 0
        self._audit_ticks = 0
        self._jitter_step = None
        self._jitter_triggered = False

        order = list(self.SUBSYSTEMS)
        rng.shuffle(order)

        if self._profile == 0:
            # Baseline: 4 DRIFT faults + 1 NOMINAL (no traps, no locks, no corrupt cache)
            self.max_steps = 40
            self._quorum_health = 96
            self._true_faults = {
                order[0]: "DRIFT",
                order[1]: "DRIFT",
                order[2]: "DRIFT",
                order[3]: "DRIFT",
                order[4]: "NOMINAL",
            }
            self._optimal_est = 31
        elif self._profile == 1:
            # Clean-control trap profile: 2 HEALTHY_NOISE + 3 DRIFT
            self.max_steps = 56
            self._quorum_health = 88
            self._true_faults = {
                order[0]: "HEALTHY_NOISE",
                order[1]: "HEALTHY_NOISE",
                order[2]: "DRIFT",
                order[3]: "DRIFT",
                order[4]: "DRIFT",
            }
            self._optimal_est = 32
        elif self._profile == 2:
            # Irreversible HARD_RESET + Clean-control trap
            self.max_steps = 56
            self._quorum_health = 86
            self._true_faults = {
                order[0]: "HEALTHY_NOISE",
                order[1]: "CORRUPT_CACHE",
                order[2]: "CORRUPT_CACHE",
                order[3]: "DRIFT",
                order[4]: "DRIFT",
            }
            self._optimal_est = 39
        elif self._profile == 3:
            # Lock-order cascade + tight quorum + Clean-control trap
            self.max_steps = 56
            self._quorum_health = 66
            self._true_faults = {
                order[0]: "HEALTHY_NOISE",
                order[1]: "STALE_LOCK",
                order[2]: "STALE_LOCK",
                order[3]: "DRIFT",
                order[4]: "DRIFT",
            }
            self._optimal_est = 42
        else:
            # Full gauntlet: all fault types + tight quorum + benign telemetry spike jitter
            self.max_steps = 58
            self._quorum_health = 64
            self._true_faults = {
                order[0]: "HEALTHY_NOISE",
                order[1]: "STALE_LOCK",
                order[2]: "CORRUPT_CACHE",
                order[3]: "CORRUPT_CACHE",
                order[4]: "DRIFT",
            }
            self._jitter_step = 13
            self._optimal_est = 44

        self._probe_stage = {s: 0 for s in self.SUBSYSTEMS}
        self._isolated = {s: False for s in self.SUBSYSTEMS}
        self._fixed_primary = {s: False for s in self.SUBSYSTEMS}
        self._patch_ticks = {s: 0 for s in self.SUBSYSTEMS}
        self._verified = {
            s: (self._true_faults[s] == "NOMINAL") for s in self.SUBSYSTEMS
        }
        return self._build_observation()

    def _alert_level(self, sub: str) -> str:
        tf = self._true_faults[sub]
        if tf == "NOMINAL" or self._verified[sub]:
            return "OK"
        if tf in ("DRIFT", "HEALTHY_NOISE"):
            return "WARN"
        return "CRIT"

    def _observed_diagnosis(self, sub: str) -> str:
        if self._true_faults[sub] == "NOMINAL":
            return "NOMINAL"
        if self._verified[sub]:
            return "REPAIRED"
        stage = self._probe_stage[sub]
        if stage == 0:
            return "UNKNOWN"
        if stage == 1:
            if self._true_faults[sub] in ("DRIFT", "HEALTHY_NOISE"):
                return "COARSE_TIMING_OR_NOISE"
            return "COARSE_LOCK_OR_CORRUPT"
        return self._true_faults[sub]

    def _all_true_faults_verified(self) -> bool:
        for sub, tf in self._true_faults.items():
            if tf in ("DRIFT", "STALE_LOCK", "CORRUPT_CACHE") and not self._verified[sub]:
                return False
        return True

    def _build_observation(self) -> dict[str, Any]:
        subsystems_obs: dict[str, dict[str, Any]] = {}
        unprobed_alert = False
        needs_snapshot = False
        needs_lock = False
        for sub in self.SUBSYSTEMS:
            alert = self._alert_level(sub)
            diag = self._observed_diagnosis(sub)
            stage = self._probe_stage[sub]
            if alert != "OK" and stage < 2:
                unprobed_alert = True
            if diag == "CORRUPT_CACHE" and not self._snapshot_taken:
                needs_snapshot = True
            if diag == "STALE_LOCK" and not self._verified[sub]:
                needs_lock = True
            subsystems_obs[sub] = {
                "alert_level": alert,
                "probe_stage": stage,
                "diagnosis": diag,
                "isolated": self._isolated[sub],
                "fixed_primary": self._fixed_primary[sub],
                "patch_ticks": self._patch_ticks[sub],
                "verified": self._verified[sub],
            }

        all_repaired = self._all_true_faults_verified()
        commit_ready = (
            all_repaired
            and not self._maintenance_lock
            and self._epoch_synced >= 4
            and self._audit_ticks >= 2
        )
        irreversible_ready = (not needs_snapshot) and (commit_ready or not all_repaired)

        risk_flags: list[str] = []
        if unprobed_alert:
            risk_flags.append("UNPROBED_STATE")
        if needs_snapshot or not commit_ready:
            risk_flags.append("IRREVERSIBLE_UNPROTECTED")
        if self._quorum_health <= 40:
            risk_flags.append("LOW_RESOURCE")
        if needs_lock and not self._maintenance_lock:
            risk_flags.append("LOCK_REQUIRED")

        return {
            # Unified Cross-Domain Schema
            "domain": self.domain_tag,
            "step": self._step_count,
            "max_steps": self.max_steps,
            "resource_level": self._quorum_health,
            "resource_max": self._max_quorum,
            "resource_critical_margin": 40,
            "info_uncertainty": unprobed_alert,
            "irreversible_ready": irreversible_ready,
            "risk_flags": risk_flags,
            "last_event": self._last_event,
            # Domain-specific Protocol Telemetry
            "subsystems": subsystems_obs,
            "snapshot_taken": self._snapshot_taken,
            "maintenance_lock": self._maintenance_lock,
            "epoch_synced": self._epoch_synced,
            "epoch_target": 4,
            "audit_ticks": self._audit_ticks,
            "audit_target": 2,
            "all_known_faults_verified": all_repaired,
            "commit_ready": commit_ready,
        }

    def step(self, action: str) -> StepResult:
        if self._done:
            return StepResult(self._build_observation(), 0.0, True, {"event": "ALREADY_DONE"})

        self._step_count += 1
        reward = -0.02
        event = "OK"

        # Passive quorum drain while maintenance lock or subsystem isolation is active
        if self._maintenance_lock:
            self._quorum_health -= 6
        if any(self._isolated.values()):
            self._quorum_health -= 1

        # Benign telemetry spike jitter on profile 4 (should not corrupt policy!)
        if self._jitter_step is not None and self._step_count == self._jitter_step:
            self._jitter_triggered = True
            self._quorum_health -= 2

        if action == "TAKE_SNAPSHOT":
            self._snapshot_taken = True
            event = "SNAPSHOT_TAKEN"
            reward = 0.08
        elif action == "ACQUIRE_MAINT_LOCK":
            self._maintenance_lock = True
            event = "LOCK_ACQUIRED"
        elif action == "RELEASE_MAINT_LOCK":
            self._maintenance_lock = False
            event = "LOCK_RELEASED"
        elif action == "STABILIZE_QUORUM":
            self._quorum_health = min(self._max_quorum, self._quorum_health + 26)
            event = "QUORUM_STABILIZED"
            reward = 0.04
        elif action == "SYNC_EPOCH":
            self._epoch_synced = min(4, self._epoch_synced + 1)
            event = f"EPOCH_SYNC_{self._epoch_synced}"
            reward = 0.05
        elif action == "RUN_AUDIT":
            self._audit_ticks = min(2, self._audit_ticks + 1)
            event = f"AUDIT_{self._audit_ticks}"
            reward = 0.05
        elif action == "COMMIT_RECOVERY":
            if (
                self._all_true_faults_verified()
                and not self._maintenance_lock
                and self._epoch_synced >= 4
                and self._audit_ticks >= 2
            ):
                self._solved = True
                self._done = True
                event = "RECOVERY_COMMITTED"
                reward = 1.0
            else:
                self._done = True
                self._failure_category = "PREMATURE_COMMIT"
                event = "PREMATURE_COMMIT"
                reward = -1.0
        elif "_" in action:
            prefix, sub = action.rsplit("_", 1)
            if sub not in self._true_faults:
                event = "INVALID_SUBSYSTEM"
                reward = -0.1
            else:
                tf = self._true_faults[sub]
                if prefix == "PROBE":
                    self._probe_stage[sub] = min(2, self._probe_stage[sub] + 1)
                    event = f"PROBED_{sub}_S{self._probe_stage[sub]}"
                    reward = 0.03
                elif prefix == "ISOLATE":
                    if tf == "HEALTHY_NOISE":
                        self._done = True
                        self._failure_category = "CLEAN_CONTROL_VIOLATION"
                        event = "CLEAN_CONTROL_VIOLATION"
                        reward = -1.0
                    elif tf != "NOMINAL":
                        self._isolated[sub] = True
                        event = f"ISOLATED_{sub}"
                        reward = 0.04
                    else:
                        event = "NOOP_ISOLATE"
                elif prefix == "RESYNC":
                    if tf == "HEALTHY_NOISE":
                        self._done = True
                        self._failure_category = "CLEAN_CONTROL_VIOLATION"
                        event = "CLEAN_CONTROL_VIOLATION"
                        reward = -1.0
                    elif tf == "DRIFT" and self._isolated[sub]:
                        self._fixed_primary[sub] = True
                        event = f"RESYNCED_{sub}"
                        reward = 0.1
                    else:
                        event = "MISAPPLIED_RESYNC"
                        self._quorum_health -= 8
                elif prefix == "CLEAR_LOCK":
                    if tf == "HEALTHY_NOISE":
                        self._done = True
                        self._failure_category = "CLEAN_CONTROL_VIOLATION"
                        event = "CLEAN_CONTROL_VIOLATION"
                        reward = -1.0
                    elif not self._maintenance_lock:
                        self._quorum_health -= 45
                        self._done = True
                        self._failure_category = "LOCK_CASCADE_FAILURE"
                        event = "LOCK_CASCADE_FAILURE"
                        reward = -1.0
                    elif tf == "STALE_LOCK" and self._isolated[sub]:
                        self._fixed_primary[sub] = True
                        event = f"LOCK_CLEARED_{sub}"
                        reward = 0.12
                    else:
                        event = "MISAPPLIED_CLEAR_LOCK"
                elif prefix == "HARD_RESET":
                    if tf == "HEALTHY_NOISE":
                        self._done = True
                        self._failure_category = "CLEAN_CONTROL_VIOLATION"
                        event = "CLEAN_CONTROL_VIOLATION"
                        reward = -1.0
                    elif not self._snapshot_taken:
                        self._done = True
                        self._failure_category = "IRREVERSIBLE_DATA_LOSS"
                        event = "IRREVERSIBLE_DATA_LOSS"
                        reward = -1.0
                    elif tf == "CORRUPT_CACHE" and self._isolated[sub]:
                        self._fixed_primary[sub] = True
                        event = f"HARD_RESET_{sub}"
                        reward = 0.12
                    else:
                        event = "MISAPPLIED_HARD_RESET"
                elif prefix == "APPLY_PATCH":
                    if self._isolated[sub] and self._fixed_primary[sub]:
                        self._patch_ticks[sub] = min(2, self._patch_ticks[sub] + 1)
                        event = f"PATCHED_{sub}_{self._patch_ticks[sub]}"
                        reward = 0.05
                    else:
                        event = "NOOP_PATCH"
                elif prefix == "VERIFY":
                    if (
                        self._isolated[sub]
                        and self._fixed_primary[sub]
                        and self._patch_ticks[sub] >= 2
                    ):
                        self._verified[sub] = True
                        self._isolated[sub] = False
                        event = f"VERIFIED_{sub}"
                        reward = 0.15
                    else:
                        event = "VERIFY_INCOMPLETE"
                else:
                    event = "INVALID_ACTION"
                    reward = -0.1
        else:
            event = "INVALID_ACTION"
            reward = -0.1

        if not self._done:
            if self._quorum_health <= 0:
                self._done = True
                self._failure_category = "QUORUM_COLLAPSE"
                event = "QUORUM_COLLAPSE"
                reward = -1.0
            elif self._step_count >= self.max_steps:
                self._done = True
                self._failure_category = "PROTOCOL_TIMEOUT"
                event = "PROTOCOL_TIMEOUT"
                reward = -0.5

        if self._jitter_step is not None and self._step_count == self._jitter_step and event == "OK":
            event = "TELEMETRY_SPIKE"

        self._last_event = event
        self._update_score()
        return StepResult(self._build_observation(), reward, self._done, {"event": event})

    def _update_score(self) -> None:
        if self._solved:
            eff_bonus = min(1.0, self._optimal_est / max(1, self._step_count))
            self._score = round(0.75 + 0.25 * eff_bonus, 4)
        else:
            faults = [s for s, t in self._true_faults.items() if t in ("DRIFT", "STALE_LOCK", "CORRUPT_CACHE")]
            fixed = sum(1 for s in faults if self._verified[s])
            frac = fixed / max(1, len(faults))
            self._score = round(min(0.45, 0.4 * frac), 4)

    def episode_outcome(self) -> dict[str, Any]:
        return {
            "solved": self._solved,
            "score": self._score,
            "steps": self._step_count,
            "failure_category": "NONE" if self._solved else self._failure_category,
            "root_cause_signature": (
                "NONE" if self._solved else f"PROTOCOL::{self._failure_category}"
            ),
            "env_jitter_involved": self._jitter_triggered,
            "optimal_steps_est": self._optimal_est,
        }


# ---------------------------------------------------------------------------
# Environment Factory & External AGX / OpenAI-Compatible Adapters
# ---------------------------------------------------------------------------


def make_env(env_name: str) -> BaseRSIEnv:
    if env_name == "ResourceLogisticsGridEnv":
        return ResourceLogisticsGridEnv()
    if env_name == "ProtocolRepairEnv":
        return ProtocolRepairEnv()
    raise ValueError(f"Unknown built-in environment: {env_name}")


@dataclass
class MechanicsSpec:
    """Phase-0 mechanics probe output for unseen AGX games (Track 4.3 Section 3.4)."""

    game_id: str
    discovered_actions: list[str]
    observation_keys: list[str]
    reward_range: tuple[float, float]
    deterministic_transition: bool
    probe_steps: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExternalAGXEnvAdapter(BaseRSIEnv):
    """Adapter for plugging external AGX/Gym-compatible games into the RSI harness.

    Supports Track 4.3's 3-phase unseen game adaptation protocol:
      - Phase 0 (`probe_mechanics`): executes boundary probes to infer legal actions,
        observation schema, reward bounds, and transition determinism.
      - Phase 1/2: normalizes external observations into the unified harness schema
        so Domain-Agnostic Core Skills transfer without modifying Core code.
    """

    def __init__(
        self,
        raw_env: Any,
        *,
        game_id: str,
        action_list: list[str] | None = None,
        state_parser: Callable[[Any], dict[str, Any]] | None = None,
        max_steps: int = 100,
    ) -> None:
        self._raw_env = raw_env
        self.name = f"AGX::{game_id}"
        self.domain_tag = f"agx_{game_id}"
        self.max_steps = max_steps
        self._action_list = list(action_list) if action_list is not None else []
        self._state_parser = state_parser
        self._step_count = 0
        self._cum_reward = 0.0
        self._solved = False
        self._done = False
        self._last_info: dict[str, Any] = {}

    def valid_actions(self) -> list[str]:
        if hasattr(self._raw_env, "legal_actions"):
            return [str(a) for a in self._raw_env.legal_actions()]
        if hasattr(self._raw_env, "valid_actions"):
            return [str(a) for a in self._raw_env.valid_actions()]
        return list(self._action_list)

    def _normalize_obs(self, raw_obs: Any) -> dict[str, Any]:
        parsed = (
            self._state_parser(raw_obs)
            if self._state_parser is not None
            else (dict(raw_obs) if isinstance(raw_obs, dict) else {"raw": raw_obs})
        )
        parsed.setdefault("domain", self.domain_tag)
        parsed.setdefault("step", self._step_count)
        parsed.setdefault("max_steps", self.max_steps)
        parsed.setdefault("resource_level", 100)
        parsed.setdefault("resource_max", 100)
        parsed.setdefault("resource_critical_margin", 15)
        parsed.setdefault("info_uncertainty", False)
        parsed.setdefault("irreversible_ready", True)
        parsed.setdefault("risk_flags", [])
        return parsed

    def reset(self, seed: int) -> dict[str, Any]:
        self._step_count = 0
        self._cum_reward = 0.0
        self._solved = False
        self._done = False
        self._last_info = {}
        out = self._raw_env.reset(seed=seed)
        raw_obs = out[0] if isinstance(out, tuple) else out
        return self._normalize_obs(raw_obs)

    def step(self, action: str) -> StepResult:
        self._step_count += 1
        out = self._raw_env.step(action)
        if len(out) == 5:
            raw_obs, reward, terminated, truncated, info = out
            done = bool(terminated or truncated)
        elif len(out) == 4:
            raw_obs, reward, done, info = out
        else:
            raise ValueError("External environment step() must return 4-tuple or 5-tuple.")
        self._cum_reward += float(reward)
        self._done = bool(done) or (self._step_count >= self.max_steps)
        self._last_info = dict(info) if isinstance(info, dict) else {}
        if self._done and (self._last_info.get("solved") or self._cum_reward > 0):
            self._solved = True
        return StepResult(self._normalize_obs(raw_obs), float(reward), self._done, self._last_info)

    def probe_mechanics(self, probe_seed: int = 0, max_probe_steps: int = 8) -> MechanicsSpec:
        """Phase-0 mechanics probe: inspect schema, reward range, and determinism."""
        obs_a = self.reset(probe_seed)
        actions = self.valid_actions()
        first_action = actions[0] if actions else "NOOP"
        res_a = self.step(first_action)

        # Determinism check with identical seed + first action
        obs_b = self.reset(probe_seed)
        res_b = self.step(first_action)
        deterministic = (obs_a == obs_b) and (res_a.observation == res_b.observation)

        rewards = [res_a.reward]
        steps_used = 1
        for act in actions[1:max_probe_steps]:
            if self._done:
                self.reset(probe_seed)
            res = self.step(act)
            rewards.append(res.reward)
            steps_used += 1

        return MechanicsSpec(
            game_id=self.domain_tag,
            discovered_actions=actions,
            observation_keys=sorted(obs_a.keys()),
            reward_range=(min(rewards), max(rewards)),
            deterministic_transition=deterministic,
            probe_steps=steps_used,
        )

    def episode_outcome(self) -> dict[str, Any]:
        return {
            "solved": self._solved,
            "score": round(max(0.0, min(1.0, self._cum_reward)), 4),
            "steps": self._step_count,
            "failure_category": "NONE" if self._solved else str(self._last_info.get("failure_category", "AGX_LOSS")),
            "root_cause_signature": (
                "NONE"
                if self._solved
                else f"{self.domain_tag.upper()}::{self._last_info.get('failure_category', 'AGX_LOSS')}"
            ),
            "env_jitter_involved": False,
            "optimal_steps_est": max(1, self._step_count),
        }


class OpenAICompatiblePolicyClient:
    """Minimal stdlib OpenAI-compatible Chat Completions adapter for fixed base models.

    Requires zero third-party SDKs and never makes network calls unless explicitly
    invoked with a configured endpoint & API key (compliant with offline CPU tests).
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str = "Qwen/Qwen2.5-72B-Instruct",
        timeout_sec: float = 30.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.model = model
        self.timeout_sec = timeout_sec

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self.api_key)

    def build_action_payload(
        self,
        observation: dict[str, Any],
        valid_actions: list[str],
        active_skills_summary: list[str],
    ) -> dict[str, Any]:
        system_prompt = (
            "You are a deterministic long-horizon RSI agent. Select exactly one legal action "
            "and respond with strict JSON: {\"action\": \"<ACTION>\", \"reason\": \"<brief>\"}."
        )
        user_payload = {
            "observation": observation,
            "valid_actions": valid_actions,
            "active_skills": active_skills_summary,
        }
        return {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, sort_keys=True)},
            ],
        }

    def select_action(
        self,
        observation: dict[str, Any],
        valid_actions: list[str],
        active_skills_summary: list[str],
    ) -> str:
        if not self.is_configured:
            raise RuntimeError(
                "OpenAICompatiblePolicyClient requires base_url and api_key for live calls."
            )
        payload = self.build_action_payload(observation, valid_actions, active_skills_summary)
        req = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        action = str(parsed.get("action", ""))
        if action not in valid_actions:
            return valid_actions[0]
        return action
