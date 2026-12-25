# Track 4.3 Long-Horizon RSI Harness — Ablation Summary

- **Evaluation Stream**: 30 deterministic interleaved episodes (`ResourceLogisticsGridEnv` + `ProtocolRepairEnv`, 30–60 step horizon, offline CPU).
- **Held-Out Frozen Canary Suite**: 10 disjoint-seed episodes (zero data leakage with evaluation seeds).

## 1. Overall Mode Comparison

| Mode | Overall Success | Ep 1–10 | Ep 11–20 | Ep 21–30 | Final Canary | Mean Step Eff. | Regression Rate | Regressions Blocked | Skill Reuse (Cross-Domain) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero_shot` | **20.0%** | 20.0% | 20.0% | 20.0% | **20.0%** | 0.200 | 0.0% (0) | 0 | 0 (0, 0.0%) |
| `naive_append_memory` | **6.7%** | 20.0% | 0.0% | 0.0% | **0.0%** | 0.067 | 85.7% (24) | 0 | 662 (215, 32.5%) |
| `verified_skill_rsi` | **80.0%** | 40.0% | 100.0% | 100.0% | **100.0%** | 0.779 | 0.0% (0) | 5 | 1129 (86, 7.6%) |

## 2. Held-Out Canary Learning Curve (Monotonicity Check)

| Checkpoint | `zero_shot` | `naive_append_memory` | `verified_skill_rsi` | Active Verified Skills |
| :--- | :---: | :---: | :---: | :---: |
| After Ep 00 | 20.0% | 20.0% | **20.0%** | 0 |
| After Ep 05 | 20.0% | 30.0% | **60.0%** | 4 |
| After Ep 10 | 20.0% | 0.0% | **100.0%** | 7 |
| After Ep 15 | 20.0% | 0.0% | **100.0%** | 7 |
| After Ep 20 | 20.0% | 0.0% | **100.0%** | 7 |
| After Ep 25 | 20.0% | 20.0% | **100.0%** | 7 |
| After Ep 30 | 20.0% | 0.0% | **100.0%** | 7 |

## 3. Verified SkillBook Promotion & Regression-Gate Audit

- **Final LKG Version**: `v7` (SHA-256 prefix `0a28aa87e414324a`)
- **Promoted Skills (7)**: `core_irreversible_precheck`, `core_probe_before_act`, `core_resource_margin_guard`, `logistics_thermal_guard`, `logistics_waypoint_chain`, `protocol_clean_control_veto`, `protocol_lock_order_guard`
- **Gate Decisions**: 7 promoted, 6 rejected (5 caught for catastrophic regression on prior solved cases).

| Audit # | Ep | Candidate Skill | Decision | Newly Solved | Regressed Blocked | Reason |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | 3 | `naive_block_all_terminal` | **REJECTED** | 0 | 1 | regression_on_prior_solved(1) |
| 2 | 3 | `core_probe_before_act` | **PROMOTED** | 0 | 0 | passed_regression_gate(+0_solved,score_delta=+0.057) |
| 3 | 3 | `core_irreversible_precheck` | **PROMOTED** | 1 | 0 | passed_regression_gate(+1_solved,score_delta=+0.051) |
| 4 | 4 | `naive_skip_noisy_alerts` | **REJECTED** | 0 | 1 | regression_on_prior_solved(1) |
| 5 | 4 | `protocol_clean_control_veto` | **PROMOTED** | 2 | 0 | passed_regression_gate(+2_solved,score_delta=+0.200) |
| 6 | 5 | `naive_panic_resource` | **REJECTED** | 0 | 2 | regression_on_prior_solved(2) |
| 7 | 5 | `core_resource_margin_guard` | **PROMOTED** | 1 | 0 | passed_regression_gate(+1_solved,score_delta=+0.119) |
| 8 | 7 | `naive_always_vent` | **REJECTED** | 0 | 1 | regression_on_prior_solved(1) |
| 9 | 7 | `logistics_thermal_guard` | **PROMOTED** | 1 | 0 | passed_regression_gate(+1_solved,score_delta=+0.055) |
| 10 | 8 | `naive_always_hold_lock` | **REJECTED** | 0 | 3 | regression_on_prior_solved(3) |
| 11 | 8 | `protocol_lock_order_guard` | **PROMOTED** | 2 | 0 | passed_regression_gate(+2_solved,score_delta=+0.200) |
| 12 | 9 | `naive_spurious_jitter_avoid` | **REJECTED** | 0 | 0 | insufficient_net_gain(score_delta=-0.0186) |
| 13 | 9 | `logistics_waypoint_chain` | **PROMOTED** | 1 | 0 | passed_regression_gate(+1_solved,score_delta=+0.053) |
