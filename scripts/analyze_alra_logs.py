#!/usr/bin/env python3
"""Local M5 analysis of upstream ALRA 80-run logs (refs/alra/logs/).

Zero third-party dependencies — runs on stock Python 3 to verify:
1. Official 5-seed and locked 3-seed (53, 59, 61) success rates.
2. Per-iteration timing (t_plan_s, t_adajepa_s) to budget Colab A100 hours.
3. Preliminary failure signature: on failed episodes in density_x10 / damping_x50,
   does executed 1-step pred_loss still drop while planning fails?
"""

import json
import math
import statistics
from pathlib import Path

LOGS_ROOT = Path(__file__).resolve().parent.parent / "refs" / "alra" / "logs"
SHIFTS = ["no_shift", "damping_x50", "density_x0.2", "density_x10"]
METHODS = ["frozen", "predlast", "predfirst", "alra"]
ALL_SEEDS = [53, 59, 61, 101, 103]
LOCKED_3_SEEDS = [53, 59, 61]


def load_final_success(run_dir: Path) -> float:
    recs = load_per_iter(run_dir)
    episodes = set()
    succeeded = set()
    for r in recs:
        episodes.add(r["sample_idx"])
        if r.get("success", False):
            succeeded.add(r["sample_idx"])
    return (len(succeeded) / len(episodes)) * 100.0 if episodes else 0.0


def load_per_iter(run_dir: Path):
    p = run_dir / "per_iter_logs.json"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def summarize_table(seeds, title):
    print(f"\n=== {title} (seeds={seeds}) ===")
    header = f"{'Condition':<14}" + "".join(f"{m:<18}" for m in METHODS)
    print(header)
    print("-" * len(header))
    for shift in SHIFTS:
        row = f"{shift:<14}"
        for method in METHODS:
            vals = [load_final_success(LOGS_ROOT / shift / method / f"seed{s}") for s in seeds]
            mean = statistics.mean(vals)
            std = statistics.stdev(vals) if len(vals) > 1 else 0.0
            row += f"{mean:5.1f} ± {std:4.1f}      "
        print(row)


def summarize_timing_and_loss_paradox():
    print("\n=== Timing & Executed-Loss Paradox Check (seed=53, 100 episodes) ===")
    for shift in ["damping_x50", "density_x10"]:
        for method in ["predlast", "predfirst", "alra"]:
            recs = load_per_iter(LOGS_ROOT / shift / method / "seed53")
            if not recs:
                continue
            by_ep = {}
            t_plan, t_ada = [], []
            for r in recs:
                by_ep.setdefault(r["sample_idx"], []).append(r)
                if "t_plan_s" in r:
                    t_plan.append(r["t_plan_s"])
                if "t_adajepa_s" in r:
                    t_ada.append(r["t_adajepa_s"])

            total_s = sum(t_plan) + sum(t_ada)
            # Compare early vs late 1-step pred_loss on FAILED episodes
            failed_early, failed_late, failed_drop = [], [], 0
            n_failed = 0
            for ep_id, steps in by_ep.items():
                steps.sort(key=lambda x: x["step"])
                succeeded = any(s.get("success", False) for s in steps)
                losses = [s["adajepa/pred_loss"] for s in steps if "adajepa/pred_loss" in s]
                if not succeeded and len(losses) >= 6:
                    n_failed += 1
                    early = statistics.mean(losses[:3])
                    late = statistics.mean(losses[-3:])
                    failed_early.append(early)
                    failed_late.append(late)
                    if late < early:
                        failed_drop += 1

            print(
                f"{shift:<12} | {method:<10} | total_100ep={total_s/60:5.1f} min "
                f"(plan={statistics.median(t_plan):.3f}s, ada={statistics.median(t_ada):.3f}s) | "
                f"failed_eps={n_failed:2d}, loss_dropped_despite_fail={failed_drop}/{n_failed} "
                f"(early={statistics.mean(failed_early):.3f} -> late={statistics.mean(failed_late):.3f})"
            )


if __name__ == "__main__":
    summarize_table(ALL_SEEDS, "Upstream 5-Seed Success Rate (%)")
    summarize_table(LOCKED_3_SEEDS, "Locked 3-Seed Success Rate (%)")
    summarize_timing_and_loss_paradox()
