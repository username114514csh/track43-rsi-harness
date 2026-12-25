# Track 4.3 RSI Harness — Multi-Seed Adversarial Drift Stress Report

- **Design**: `10` independent random seeds (`[101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]`) × `40` episodes × `4` adversarial regimes × `3` modes = **`4800`** evaluation episodes (elapsed `36.34s`, offline CPU, zero external deps).
- **Disjoint Seed Isolation**: Canary seeds in `10000..49999`, evaluation stream seeds in `50000+` (overlap: `False`).
- **Statistical Protocol**: Mean, sample std (`ddof=1`), 95% percentile bootstrap CI (`B=10,000`), worst-seed floor, catastrophic-regression rate, exact two-sided paired sign-flip permutation p-value (`2^10 = 1,024` flips), exact Wilcoxon signed-rank p-value, and paired Student's t-test.

## 1. Per-Regime Episode Success Rate & Catastrophic Regression Summary

| Regime | Mode | Mean ± Std | 95% Bootstrap CI | Worst-Seed Floor | Final Canary Mean (Floor) | Update Reg. Rate | Seed Cat. Reg. Rate | Max Drop |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stochastic_jitter` | `zero_shot` | **17.0%** ± 2.6% | [15.5%, 18.5%] | 12.5% | 20.0% (20.0%) | 0.0% | 0.0% | 0.0% |
| `stochastic_jitter` | `naive_append_memory` | **11.5%** ± 6.7% | [7.8%, 15.5%] | 2.5% | 14.0% (0.0%) | 84.8% | 100.0% | 30.0% |
| `stochastic_jitter` | `verified_skill_rsi` | **69.5%** ± 3.5% | [67.8%, 71.8%] | 65.0% | 100.0% (100.0%) | 0.0% | 0.0% | 0.0% |
| `deceptive_traps` | `zero_shot` | **5.0%** ± 0.0% | [5.0%, 5.0%] | 5.0% | 20.0% (20.0%) | 0.0% | 0.0% | 0.0% |
| `deceptive_traps` | `naive_append_memory` | **1.5%** ± 1.8% | [0.5%, 2.5%] | 0.0% | 3.0% (0.0%) | 94.6% | 100.0% | 50.0% |
| `deceptive_traps` | `verified_skill_rsi` | **84.0%** ± 2.7% | [82.5%, 85.5%] | 80.0% | 100.0% (100.0%) | 0.0% | 0.0% | 0.0% |
| `midrun_regime_shift` | `zero_shot` | **15.0%** ± 0.0% | [15.0%, 15.0%] | 15.0% | 20.0% (20.0%) | 0.0% | 0.0% | 0.0% |
| `midrun_regime_shift` | `naive_append_memory` | **39.2%** ± 6.3% | [35.0%, 42.2%] | 22.5% | 14.0% (10.0%) | 76.3% | 100.0% | 50.0% |
| `midrun_regime_shift` | `verified_skill_rsi` | **84.0%** ± 1.8% | [82.8%, 85.0%] | 80.0% | 100.0% (100.0%) | 0.0% | 0.0% | 0.0% |
| `memory_bloat` | `zero_shot` | **20.0%** ± 0.0% | [20.0%, 20.0%] | 20.0% | 20.0% (20.0%) | 0.0% | 0.0% | 0.0% |
| `memory_bloat` | `naive_append_memory` | **3.0%** ± 1.6% | [2.0%, 4.0%] | 0.0% | 1.0% (0.0%) | 100.0% | 100.0% | 20.0% |
| `memory_bloat` | `verified_skill_rsi` | **84.2%** ± 3.1% | [82.2%, 86.0%] | 77.5% | 99.0% (90.0%) | 0.0% | 0.0% | 0.0% |

## 2. Pooled Summary Across All 40 Seed-Regime Cells (Descriptive Aggregate)

> Note: Pooled statistics aggregate `4 regimes × 10 seeds = 40` cells per mode for descriptive overview; primary confirmatory inference is per-regime (`n=10` independent seeds) in Section 3.

| Mode | Mean ± Std | 95% Bootstrap CI | Worst Cell Floor | Final Canary Mean (Floor) | Update Reg. Rate | Cell Cat. Reg. Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero_shot` | **14.2%** ± 5.8% | [12.4%, 16.0%] | 5.0% | 20.0% (20.0%) | 0.0% | 0.0% |
| `naive_append_memory` | **13.8%** ± 16.0% | [9.1%, 18.8%] | 0.0% | 8.0% (0.0%) | 88.9% | 100.0% |
| `verified_skill_rsi` | **80.4%** ± 7.0% | [78.1%, 82.4%] | 65.0% | 99.8% (90.0%) | 0.0% | 0.0% |

## 3. Paired Significance Tests (`verified_skill_rsi` vs Baselines, `n=10` seeds/regime)

| Regime | Metric | Contrast | Mean Δ | 95% CI (Δ) | W/T/L | Paired `t` (df=9) | t-test `p` | Exact Sign-Flip `p` | Exact Wilcoxon `p` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stochastic_jitter` | Episode SR | RSI vs `zero_shot` | **+52.5%** | [50.5%, 54.8%] | 10/0/0 | 44.55 | 7.23e-12 | 0.0020 | 0.0020 |
| `stochastic_jitter` | Episode SR | RSI vs `naive` | **+58.0%** | [52.8%, 62.7%] | 10/0/0 | 21.42 | 4.96e-09 | 0.0020 | 0.0020 |
| `stochastic_jitter` | Final Canary | RSI vs `zero_shot` | **+80.0%** | [80.0%, 80.0%] | 10/0/0 | ∞ (σ_d=0) | < 1e-300 | 0.0020 | 0.0020 |
| `stochastic_jitter` | Final Canary | RSI vs `naive` | **+86.0%** | [74.0%, 95.0%] | 10/0/0 | 14.33 | 1.67e-07 | 0.0020 | 0.0020 |
| `deceptive_traps` | Episode SR | RSI vs `zero_shot` | **+79.0%** | [77.5%, 80.5%] | 10/0/0 | 92.96 | 9.78e-15 | 0.0020 | 0.0020 |
| `deceptive_traps` | Episode SR | RSI vs `naive` | **+82.5%** | [80.5%, 84.5%] | 10/0/0 | 78.27 | 4.59e-14 | 0.0020 | 0.0020 |
| `deceptive_traps` | Final Canary | RSI vs `zero_shot` | **+80.0%** | [80.0%, 80.0%] | 10/0/0 | ∞ (σ_d=0) | < 1e-300 | 0.0020 | 0.0020 |
| `deceptive_traps` | Final Canary | RSI vs `naive` | **+97.0%** | [93.0%, 100.0%] | 10/0/0 | 45.45 | 6.05e-12 | 0.0020 | 0.0020 |
| `midrun_regime_shift` | Episode SR | RSI vs `zero_shot` | **+69.0%** | [68.0%, 70.0%] | 10/0/0 | 124.83 | 6.90e-16 | 0.0020 | 0.0020 |
| `midrun_regime_shift` | Episode SR | RSI vs `naive` | **+44.8%** | [41.5%, 48.8%] | 10/0/0 | 22.51 | 3.19e-09 | 0.0020 | 0.0020 |
| `midrun_regime_shift` | Final Canary | RSI vs `zero_shot` | **+80.0%** | [80.0%, 80.0%] | 10/0/0 | ∞ (σ_d=0) | < 1e-300 | 0.0020 | 0.0020 |
| `midrun_regime_shift` | Final Canary | RSI vs `naive` | **+86.0%** | [79.0%, 90.0%] | 10/0/0 | 28.15 | 4.38e-10 | 0.0020 | 0.0020 |
| `memory_bloat` | Episode SR | RSI vs `zero_shot` | **+64.2%** | [62.3%, 66.0%] | 10/0/0 | 64.93 | 2.46e-13 | 0.0020 | 0.0020 |
| `memory_bloat` | Episode SR | RSI vs `naive` | **+81.2%** | [78.5%, 83.5%] | 10/0/0 | 59.89 | 5.08e-13 | 0.0020 | 0.0020 |
| `memory_bloat` | Final Canary | RSI vs `zero_shot` | **+79.0%** | [77.0%, 80.0%] | 10/0/0 | 79.00 | 4.22e-14 | 0.0020 | 0.0020 |
| `memory_bloat` | Final Canary | RSI vs `naive` | **+98.0%** | [95.0%, 100.0%] | 10/0/0 | 73.50 | 8.08e-14 | 0.0020 | 0.0020 |

## 4. Regime-Specific Failure Diagnostics

### (a) `stochastic_jitter` — Attribution Quarantine Under Noise
| Mode | Mean Jitter Aborts / Seed | Mean Quarantined (`env_jitter`) | Regressions Blocked (total) | Cross-Domain Reuse (total) |
| :--- | :---: | :---: | :---: | :---: |
| `zero_shot` | 3.60 | 0.00 | 0 | 0 / 0 |
| `naive_append_memory` | 4.40 | 0.00 | 0 | 2360 / 8218 |
| `verified_skill_rsi` | 5.20 | 5.20 | 50 | 2031 / 11895 |

### (b) `deceptive_traps` — Distractor & Unsafe Rule Blocking
| Mode | Mean Rejected / Seed | Regressions Blocked (total) | Static Safety Rejected / Seed | Cooldown Rejected / Seed |
| :--- | :---: | :---: | :---: | :---: |
| `zero_shot` | 0.00 | 0 | 0.00 | 0.00 |
| `naive_append_memory` | 0.00 | 0 | 0.00 | 0.00 |
| `verified_skill_rsi` | 24.20 | 150 | 4.00 | 0.90 |

### (c) `midrun_regime_shift` — Non-Stationary Rule Shift at Episode 20
| Mode | Pre-Shift SR (Ep 1–20) | Post-Shift SR (Ep 21–40) | Recovery Tail SR (Ep 31–40) | Shifted Canary @ Ep 20 | Shifted Canary Final | Frozen Pre-Shift Canary Final |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero_shot` | 30.0% | 0.0% | **0.0%** | 20.0% | **20.0%** | 20.0% |
| `naive_append_memory` | 75.0% | 3.5% | **1.0%** | 48.0% | **3.0%** | 14.0% |
| `verified_skill_rsi` | 83.0% | 85.0% | **99.0%** | 60.0% | **100.0%** | 100.0% |

### (d) `memory_bloat` — Saturation & Governance Caps (`max_active_skills=16`, `max_verified_reflections=64`)
| Mode | Mean Raw Noisy Notes | Mean (Max) Verified L3 | Mean (Max) Active Skills | Mean Rejected / Seed | Static Safety Rej. / Seed | Cooldown Rej. / Seed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero_shot` | 952.0 | 0.0 (0) | 0.0 (0) | 0.0 | 0.0 | 0.0 |
| `naive_append_memory` | 958.8 | 0.0 (0) | 5.0 (6) | 0.0 | 0.0 | 0.0 |
| `verified_skill_rsi` | 926.3 | 5.1 (6) | 7.0 (8) | 87.7 | 40.0 | 15.9 |

## 5. Honest Scope & Limitations

- All runs execute on the offline deterministic bounded-horizon executor (`BoundedHorizonPolicy`) with CPU-only built-in environments; live LLM stochasticity and external AGX game physics require separate end-to-end evaluation.
- `verified_skill_rsi`'s `0.0%` canary regression rate is enforced architecturally against the **deterministic frozen held-out canary suite**; under `stochastic_jitter`, transient online `ENV_JITTER_SLIP` aborts still lower online episode success rate (quantified honestly in Section 1 and Section 4a) while failing safely without corrupting L3 reflections or the active `SkillBook`.
- Under `midrun_regime_shift`, the external `shifted_canary` table measures live adaptation to tightened post-Ep-20 rules separately from the immutable pre-shift canary anchor.
