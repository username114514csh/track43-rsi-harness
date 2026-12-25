#!/usr/bin/env python3
"""Reproducible CPU ablation benchmark for Track 4.3 Long-Horizon RSI Harness.

Runs 30 deterministic long-horizon episodes (15 ResourceLogisticsGridEnv +
15 ProtocolRepairEnv, interleaved) across all 3 modes:
  - zero_shot
  - naive_append_memory
  - verified_skill_rsi

Writes structured JSON + Markdown tables to `outputs/ablation_summary.{json,md}`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rsi_harness.loop import (  # noqa: E402
    RSIRunResult,
    default_ablation_schedule,
    default_canary_suite,
    run_rsi_loop,
)


def _pct(val: float) -> str:
    return f"{val * 100.0:.1f}%"


def build_markdown_report(
    results: dict[str, RSIRunResult],
    num_episodes: int,
    num_canaries: int,
) -> str:
    modes = ("zero_shot", "naive_append_memory", "verified_skill_rsi")
    block_keys = list(results["verified_skill_rsi"].block_success_rates.keys())

    lines: list[str] = [
        "# Track 4.3 Long-Horizon RSI Harness — Ablation Summary",
        "",
        f"- **Evaluation Stream**: {num_episodes} deterministic interleaved episodes "
        f"(`ResourceLogisticsGridEnv` + `ProtocolRepairEnv`, 30–60 step horizon, offline CPU).",
        f"- **Held-Out Frozen Canary Suite**: {num_canaries} disjoint-seed episodes "
        "(zero data leakage with evaluation seeds).",
        "",
        "## 1. Overall Mode Comparison",
        "",
        "| Mode | Overall Success | "
        + " | ".join(k.replace("ep_", "Ep ").replace("_", "–") for k in block_keys)
        + " | Final Canary | Mean Step Eff. | Regression Rate | Regressions Blocked | Skill Reuse (Cross-Domain) |",
        "| :--- | :---: | "
        + " | ".join(":---:" for _ in block_keys)
        + " | :---: | :---: | :---: | :---: | :---: |",
    ]

    for m in modes:
        r = results[m]
        blocks = " | ".join(_pct(r.block_success_rates[k]) for k in block_keys)
        blocked = int(r.promotion_stats.get("regression_blocked_count", 0))
        reuse_str = f"{r.total_skill_reuse} ({r.cross_domain_reuse_count}, {_pct(r.cross_domain_reuse_rate)})"
        lines.append(
            f"| `{m}` | **{_pct(r.overall_success_rate)}** | {blocks} | "
            f"**{_pct(r.final_canary_success_rate)}** | {r.mean_step_efficiency:.3f} | "
            f"{_pct(r.regression_rate)} ({r.regression_event_count}) | {blocked} | {reuse_str} |"
        )

    lines.extend(
        [
            "",
            "## 2. Held-Out Canary Learning Curve (Monotonicity Check)",
            "",
            "| Checkpoint | `zero_shot` | `naive_append_memory` | `verified_skill_rsi` | Active Verified Skills |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )

    curve_len = len(results["verified_skill_rsi"].canary_curve)
    for i in range(curve_len):
        ep_tag = results["verified_skill_rsi"].canary_curve[i]["after_episode"]
        zs = _pct(results["zero_shot"].canary_curve[i]["canary_success_rate"])
        na = _pct(results["naive_append_memory"].canary_curve[i]["canary_success_rate"])
        vr = _pct(results["verified_skill_rsi"].canary_curve[i]["canary_success_rate"])
        sk = results["verified_skill_rsi"].canary_curve[i]["active_skills"]
        lines.append(f"| After Ep {ep_tag:02d} | {zs} | {na} | **{vr}** | {sk} |")

    v_res = results["verified_skill_rsi"]
    lines.extend(
        [
            "",
            "## 3. Verified SkillBook Promotion & Regression-Gate Audit",
            "",
            f"- **Final LKG Version**: `v{v_res.promotion_stats['lkg_version']}` "
            f"(SHA-256 prefix `{v_res.promotion_stats['lkg_hash']}`)",
            f"- **Promoted Skills ({len(v_res.final_active_skills)})**: "
            + ", ".join(f"`{s}`" for s in v_res.final_active_skills),
            f"- **Gate Decisions**: {v_res.promotion_stats['promoted_count']} promoted, "
            f"{v_res.promotion_stats['rejected_count']} rejected "
            f"({v_res.promotion_stats['regression_blocked_count']} caught for catastrophic regression on prior solved cases).",
            "",
            "| Audit # | Ep | Candidate Skill | Decision | Newly Solved | Regressed Blocked | Reason |",
            "| :---: | :---: | :--- | :---: | :---: | :---: | :--- |",
        ]
    )

    for a in v_res.audit_log:
        lines.append(
            f"| {a['audit_id']} | {a['episode_id']} | `{a['candidate_skill_id']}` | "
            f"**{a['decision']}** | {len(a['newly_solved_cases'])} | "
            f"{len(a['regressed_cases'])} | {a['reason']} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Track 4.3 RSI Harness ablation benchmark.")
    parser.add_argument("--episodes", type=int, default=30, help="Number of evaluation episodes (>=20).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "outputs",
        help="Directory to write ablation_summary.{json,md}.",
    )
    args = parser.parse_args()

    schedule = default_ablation_schedule(args.episodes)
    canaries = default_canary_suite()

    results: dict[str, RSIRunResult] = {}
    for mode in ("zero_shot", "naive_append_memory", "verified_skill_rsi"):
        results[mode] = run_rsi_loop(mode, schedule=schedule, canary_cases=canaries)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "ablation_summary.json"
    md_path = args.out_dir / "ablation_summary.md"

    payload = {
        "config": {
            "num_episodes": len(schedule),
            "num_canary_cases": len(canaries),
            "modes": ["zero_shot", "naive_append_memory", "verified_skill_rsi"],
        },
        "results": {m: r.to_dict() for m, r in results.items()},
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_text = build_markdown_report(results, len(schedule), len(canaries))
    md_path.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Saved JSON summary to: {json_path}")
    print(f"Saved Markdown summary to: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
