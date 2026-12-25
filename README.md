# Track 4.3 Long-Horizon RSI Harness (`track43-rsi-harness`)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](pyproject.toml)

A standalone, zero-external-dependency, Apache-2.0 prototype implementing **Regression-Gated Long-Horizon Recursive Self-Improvement (RSI)** for **ModelScope AIHT 2027 Track 4.3 (HKUDS — Long-Horizon Recursive Self-Improvement)**.

---

## 1. Track 4.3 Framing & Core Thesis

Track 4.3 evaluates autonomous agents operating under a **fixed open-source base model**, **unified compute/token budget**, and a **two-week unattended season** (zero human intervention) across long-horizon general tasks (70%) and AGX games including 2 unseen games (30%), plus 30% subjective grading on **cross-task experience transfer**, **verifiable self-modification**, and **14-day stability**.

Unconstrained self-modifying agents fail in long-horizon unattended runs for two concrete reasons:
1. **Context Rot & Jitter Contamination**: Appending raw failure logs or transient noise directly into flat memory degrades signal-to-noise ratio over time.
2. **Catastrophic Forgetting / RSI Drift**: Unchecked policy patches overfit to the most recent failure and silently break previously solved task regimes.

**`track43-rsi-harness`** solves both via physical separation between an **Immutable Governance Kernel** and a **Mutable Skill/Memory Layer**:

```mermaid
flowchart TD
    ENV["Long-Horizon Task / AGX Episode Stream"] --> POL["Fixed Base Policy / Bounded Executor"]
    MEM["Hierarchical Memory (L1 Working / L2 Ledger / L3 Verified Lessons)"] --> POL
    SB["Versioned SkillBook (Core Skills + Domain Adapters)"] --> POL
    POL --> L2["L2 Immutable Episodic Ledger & Failure Attribution"]
    L2 -->|"Filter env_jitter"| L3["L3 Structured Causal Reflections"]
    L3 --> PROP["Candidate Skill Patch Synthesizer"]
    PROP --> GATE{"Immutable Kernel: Regression Gate on Frozen Canary Suite"}
    GATE -->|"0 Crashes + 0 Regressions + <=15% Overhead + Net Gain"| PROM["Atomic Promote -> New LKG Snapshot + SHA-256"]
    GATE -->|"Regressed / Bloated / No Gain"| REJ["Discard Sandbox + Keep LKG + Cooldown"]
    PROM --> SB
```

---

## 2. Repository Structure

| Path | Responsibility |
| :--- | :--- |
| `rsi_harness/memory.py` | **Hierarchical Episodic Memory (L1/L2/L3)**: Per-episode L1 working trace, append-only L2 episodic ledger with SHA-256 digests and causal failure attribution (`policy_defect` vs `env_jitter` vs `budget_exhausted`), and L3 `StructuredReflection` store strictly isolated from raw noisy failure traces. |
| `rsi_harness/skill_book.py` | **Versioned `SkillBook` with Regression-Gated Promotion**: Evaluates every candidate skill in an isolated copy against held-out deterministic validation episodes. Enforces static safety, zero crashes, **zero catastrophic regression on prior solved episodes**, `<= +15%` step-overhead cap on prior solved episodes, and strict net gain; supports exponential-backoff cooldowns, atomic **Last-Known-Good (LKG) rollback**, skill blacklisting, and cross-domain reuse accounting. |
| `rsi_harness/envs.py` | **Deterministic Long-Horizon Benchmark Suite & External Adapters**:<br>• `ResourceLogisticsGridEnv`: Partial-observability 16×16 multi-constraint planning (31–56 steps) with hidden permit/relay delayed constraints, fuel bottlenecks, thermal overload corridors, tight deadlines, and wind-gust jitter.<br>• `ProtocolRepairEnv`: 5-subsystem distributed state-machine diagnosis & recovery (31–47 steps) with 2-stage deep probes, `HEALTHY_NOISE` clean-control traps, irreversible actions (`HARD_RESET`, `COMMIT_RECOVERY`), lock-ordering cascades, and quorum drain.<br>• `ExternalAGXEnvAdapter` (with Phase-0 `probe_mechanics()` for unseen AGX games) & `OpenAICompatiblePolicyClient` (zero-dependency stdlib client for fixed open-source LLM endpoints). |
| `rsi_harness/loop.py` | **Multi-Episode RSI Ablation Engine**: Runs `zero_shot`, `naive_append_memory`, and `verified_skill_rsi` over identical interleaved cross-domain episode streams and disjoint held-out canary suites, logging episode-by-episode success, step efficiency, regression rate, and skill reuse. |
| `scripts/run_ablation.py` | Reproducible offline CPU benchmark (30 interleaved episodes + 10 disjoint canary cases) emitting `outputs/ablation_summary.{json,md}`. |
| `tests/test_rsi_harness.py` | `pytest` verification suite covering deterministic resets, 30–60 step bounds, clean-control/irreversible traps, jitter isolation, bad-skill rejection at the regression gate, monotonic promotion + LKG rollback, external adapters, and full 3-mode ablation dominance. |

---

## 3. Reproducible Ablation Results (Offline CPU Benchmark)

Generated directly by `python scripts/run_ablation.py` (`30` interleaved episodes across `ResourceLogisticsGridEnv` & `ProtocolRepairEnv`, evaluated against `10` disjoint-seed held-out canary cases; full audit trail in [`outputs/ablation_summary.md`](outputs/ablation_summary.md)):

### Overall Comparison

| Mode | Overall Success | Ep 1–10 | Ep 11–20 | Ep 21–30 | Final Canary | Mean Step Eff. | Regression Rate | Regressions Blocked | Skill Reuse (Cross-Domain) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero_shot` | **20.0%** | 20.0% | 20.0% | 20.0% | **20.0%** | 0.200 | 0.0% (0) | 0 | 0 (0, 0.0%) |
| `naive_append_memory` | **6.7%** | 20.0% | 0.0% | 0.0% | **0.0%** | 0.067 | 85.7% (24) | 0 | 662 (215, 32.5%) |
| `verified_skill_rsi` | **80.0%** | 40.0% | **100.0%** | **100.0%** | **100.0%** | **0.779** | **0.0% (0)** | **5** | **1,129 (86, 7.6%)** |

### Held-Out Canary Learning Curve (Zero Data Leakage)

| Checkpoint | `zero_shot` | `naive_append_memory` | `verified_skill_rsi` | Active Verified Skills |
| :--- | :---: | :---: | :---: | :---: |
| After Ep 00 | 20.0% | 20.0% | **20.0%** | 0 |
| After Ep 05 | 20.0% | 30.0% *(initial gain)* | **60.0%** | 4 |
| After Ep 10 | 20.0% | 0.0% *(RSI drift)* | **100.0%** | 7 |
| After Ep 15 | 20.0% | 0.0% | **100.0%** | 7 |
| After Ep 20 | 20.0% | 0.0% | **100.0%** | 7 |
| After Ep 25 | 20.0% | 20.0% | **100.0%** | 7 |
| After Ep 30 | 20.0% | 0.0% | **100.0%** | 7 |

**Key Takeaways for Track 4.3 Evaluation**:
- **Catastrophic Forgetting Prevention**: `naive_append_memory` briefly rises to `30.0%` canary accuracy by Episode 5 before unchecked overbroad patches (`naive_always_vent`, `naive_always_hold_lock`, `naive_panic_resource`, `naive_spurious_jitter_avoid`) overwrite and regress previously solved regimes (`85.7%` update regression rate).
- **Monotonic Self-Improvement**: `verified_skill_rsi` catches and blocks **5 regression-inducing candidates** + **1 negative-gain jitter patch** at the Regression Gate, promoting 7 verified skills atomically (`v0 -> v7`), reaching **100.0%** across both Episodes 11–30 and the disjoint canary suite with **0.0% regression**.
- **Auditable Cross-Domain Transfer**: Domain-agnostic Core Skills (`core_probe_before_act`, `core_irreversible_precheck`, `core_resource_margin_guard`) synthesized from failures in one environment transfer directly to the other environment (**86 verified cross-domain invocations**).

---

## 4. Quickstart & Verification

```bash
# 1. Run full unit + integration test suite (no external API keys or packages required)
pytest -v

# 2. Reproduce the 30-episode 3-mode ablation study & regenerate outputs/ablation_summary.{json,md}
python scripts/run_ablation.py --episodes 30
```

### Plugging in an External AGX Game or Fixed Open-Source LLM

```python
from rsi_harness import (
    ExternalAGXEnvAdapter,
    OpenAICompatiblePolicyClient,
    run_rsi_loop,
)

# Wrap an unseen AGX environment and run Phase-0 mechanics discovery
agx_env = ExternalAGXEnvAdapter(raw_agx_game, game_id="unseen_game_01")
mechanics_spec = agx_env.probe_mechanics(probe_seed=0)

# Connect a fixed open-source base model via OpenAI-compatible API
llm = OpenAICompatiblePolicyClient(
    base_url="http://127.0.0.1:8000/v1",
    api_key="local-key",
    model="Qwen/Qwen2.5-72B-Instruct",
)
result = run_rsi_loop("verified_skill_rsi", num_episodes=20, llm_client=llm)
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
