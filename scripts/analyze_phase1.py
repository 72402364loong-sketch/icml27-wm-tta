#!/usr/bin/env python3
"""Phase 1 Kill-Gate Analyzer (zero third-party deps — runs on local M5 stock Python 3).

Computes:
1. Per-shift, per-method success rates with paired bootstrap 95% CIs vs. Frozen.
2. Kill-Gate Signal 1 (Tier 1): Shift-Online vs. gradient TTT (AdaJEPA/ALRA).
3. Kill-Gate Signal 2 (Prediction-Planning Paradox):
   - Executed 1-step MSE drop vs. Counterfactual Action-Fan Spearman rho (latent & phys)
   - Counterfactual Warping Ratio (out-of-cone MSE / in-cone MSE)
   - Disentanglement of Stuck-State Collapse (disp < 0.05) vs. Active Motion Warping (disp >= 0.05)
   - 10x Mass SNR Cliff (cf/phys_disp_mean & cf/true_latent_cost_std)
4. Kill-Gate Signal 3 (Tier 3 non-stationary stream): sft-JEPA Slow LoRA negative transfer.

Usage:
    python3 scripts/analyze_phase1.py /path/to/runs/phase1_kg
"""

import json
import random
import statistics
import sys
from pathlib import Path


def load_records(run_dir: Path):
    p = run_dir / "per_iter_logs.json"
    if not p.exists():
        return []
    recs = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return recs


def episode_outcomes(recs):
    """Return dict sample_idx -> (succeeded: bool, sorted_steps: list[dict])."""
    by_ep = {}
    for r in recs:
        by_ep.setdefault(int(r["sample_idx"]), []).append(r)
    out = {}
    for ep_id, steps in by_ep.items():
        steps.sort(key=lambda x: x["step"])
        succ = any(s.get("success", False) for s in steps)
        out[ep_id] = (succ, steps)
    return out


def paired_bootstrap_ci(vals_a, vals_b, n_boot=2000, seed=0):
    """Return (mean_diff_pct, lo_95, hi_95) for paired binary/float episode outcomes (a - b)."""
    assert len(vals_a) == len(vals_b) and len(vals_a) > 0
    rng = random.Random(seed)
    n = len(vals_a)
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    obs = statistics.mean(diffs) * 100.0
    boots = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n * 100.0
        boots.append(s)
    boots.sort()
    return obs, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def safe_mean(xs):
    return statistics.mean(xs) if xs else float("nan")


def summarize_run(recs):
    eps = episode_outcomes(recs)
    n = len(eps)
    if n == 0:
        return None
    succ_vec = {k: (1.0 if v[0] else 0.0) for k, v in eps.items()}
    sr = sum(succ_vec.values()) / n * 100.0

    # Diagnostic means across active vs stuck iterations
    rho_lat_all, rho_phys_all = [], []
    rho_lat_active, rho_lat_stuck = [], []
    mse_in, mse_out, mse_all = [], [], []
    erank_2d, erank_net2d, erank_chunk, cos_conc = [], [], [], []
    cf_disp, lat_std = [], []
    ghc_gates, ghc_sens, ghc_resets = [], [], 0
    stuck_frac_num, stuck_frac_den = 0, 0
    fail_loss_drop, fail_total = 0, 0
    by_regime = {}

    for ep_id, (succ, steps) in eps.items():
        reg = steps[0].get("shift_regime") if steps else None
        if reg is not None:
            by_regime.setdefault(reg, []).append(1.0 if succ else 0.0)
        losses = [s["adajepa/pred_loss"] for s in steps if "adajepa/pred_loss" in s]
        if not succ and len(losses) >= 6:
            fail_total += 1
            if statistics.mean(losses[-3:]) < statistics.mean(losses[:3]):
                fail_loss_drop += 1

        for s in steps:
            disp = s.get("phys/displacement_norm", None)
            if disp is not None:
                stuck_frac_den += 1
                if disp < 0.05:
                    stuck_frac_num += 1
            if "cf/spearman_latent" in s:
                v = s["cf/spearman_latent"]
                rho_lat_all.append(v)
                if disp is not None:
                    (rho_lat_stuck if disp < 0.05 else rho_lat_active).append(v)
            if "cf/spearman_phys" in s:
                rho_phys_all.append(s["cf/spearman_phys"])
            if "cf/mse_vis_in_cone" in s:
                mse_in.append(s["cf/mse_vis_in_cone"])
            if "cf/mse_vis_out_of_cone" in s:
                mse_out.append(s["cf/mse_vis_out_of_cone"])
            if "cf/mse_vis_all" in s:
                mse_all.append(s["cf/mse_vis_all"])
            if "exc/eff_rank_2d" in s:
                erank_2d.append(s["exc/eff_rank_2d"])
            if "exc/eff_rank_net2d" in s:
                erank_net2d.append(s["exc/eff_rank_net2d"])
            if "exc/eff_rank_chunk" in s:
                erank_chunk.append(s["exc/eff_rank_chunk"])
            if "exc/cos_conc" in s:
                cos_conc.append(s["exc/cos_conc"])
            if "cf/phys_disp_mean" in s:
                cf_disp.append(s["cf/phys_disp_mean"])
            if "cf/true_latent_cost_std" in s:
                lat_std.append(s["cf/true_latent_cost_std"])
            if "ghc/l0_gate" in s:
                ghc_gates.append(s["ghc/l0_gate"])
            if "ghc/act_sens_ratio" in s:
                ghc_sens.append(s["ghc/act_sens_ratio"])
            if s.get("ghc/reset_triggered", 0):
                ghc_resets += int(s["ghc/reset_triggered"])

    warp_ratio = (safe_mean(mse_out) / safe_mean(mse_in)) if (mse_in and mse_out and safe_mean(mse_in) > 1e-9) else float("nan")
    return {
        "n_eps": n,
        "sr": sr,
        "succ_map": succ_vec,
        "rho_lat": safe_mean(rho_lat_all),
        "rho_lat_active": safe_mean(rho_lat_active),
        "rho_lat_stuck": safe_mean(rho_lat_stuck),
        "rho_phys": safe_mean(rho_phys_all),
        "mse_all": safe_mean(mse_all),
        "warp_ratio": warp_ratio,
        "erank_2d": safe_mean(erank_2d),
        "erank_net2d": safe_mean(erank_net2d) if erank_net2d else safe_mean(erank_2d),
        "erank_chunk": safe_mean(erank_chunk),
        "cos_conc": safe_mean(cos_conc),
        "cf_disp": safe_mean(cf_disp),
        "lat_std": safe_mean(lat_std),
        "stuck_pct": (100.0 * stuck_frac_num / stuck_frac_den) if stuck_frac_den else float("nan"),
        "fail_loss_drop": f"{fail_loss_drop}/{fail_total}",
        "by_regime": {k: statistics.mean(v) * 100.0 for k, v in by_regime.items()},
        "ghc_gate": safe_mean(ghc_gates),
        "ghc_sens": safe_mean(ghc_sens),
        "ghc_resets": ghc_resets,
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 scripts/analyze_phase1.py <phase1_runs_dir>")
        sys.exit(1)
    root = Path(sys.argv[1])
    if not root.exists():
        print(f"Directory not found: {root}")
        sys.exit(1)

    shifts = sorted([p.name for p in root.iterdir() if p.is_dir()])
    all_shift_summaries = {}
    for shift in shifts:
        print(f"\n==================== SHIFT: {shift} ====================")
        shift_dir = root / shift
        methods = sorted([p.name for p in shift_dir.iterdir() if p.is_dir()])
        summaries = {}
        for m in methods:
            # Aggregate across all seed* directories under shift/method
            all_recs = []
            for sd in sorted((shift_dir / m).glob("seed*")):
                seed_tag = sd.name
                for r in load_records(sd):
                    r = dict(r)
                    r["sample_idx"] = f"{seed_tag}_{r['sample_idx']}"
                    all_recs.append(r)
            if all_recs:
                # Re-index unique string episode keys to ints for summarize_run
                key_map = {}
                for r in all_recs:
                    k = r["sample_idx"]
                    if k not in key_map:
                        key_map[k] = len(key_map)
                    r["sample_idx"] = key_map[k]
                summaries[m] = summarize_run(all_recs)
        all_shift_summaries[shift] = summaries

        frozen = summaries.get("frozen")
        header = (
            f"{'Method':<15} {'N':>4} {'SR(%)':>6} {'ΔFrozen [95% CI]':>22} "
            f"{'ρ_lat':>6} {'ρ_phys':>6} {'cfMSE':>6} {'Warp':>6} {'eRkN':>5} {'Stuck%':>6} {'FailDrop':>9} {'g0':>5} {'sR':>5} {'Rst':>4}"
        )
        print(header)
        print("-" * len(header))
        for m, st in summaries.items():
            if st is None:
                continue
            ci_str = "baseline"
            if frozen is not None and m != "frozen":
                common = sorted(set(st["succ_map"]) & set(frozen["succ_map"]))
                if common:
                    d, lo, hi = paired_bootstrap_ci(
                        [st["succ_map"][k] for k in common],
                        [frozen["succ_map"][k] for k in common],
                    )
                    ci_str = f"{d:+5.1f} [{lo:+5.1f},{hi:+5.1f}]"
            g0_str = f"{st['ghc_gate']:5.2f}" if st["ghc_gate"] == st["ghc_gate"] else "    -"
            sr_str = f"{st['ghc_sens']:5.2f}" if st["ghc_sens"] == st["ghc_sens"] else "    -"
            rst_str = f"{st['ghc_resets']:4d}" if st["ghc_gate"] == st["ghc_gate"] else "   -"
            print(
                f"{m:<15} {st['n_eps']:>4d} {st['sr']:>6.1f} {ci_str:>22} "
                f"{st['rho_lat']:>6.3f} {st['rho_phys']:>6.3f} {st['mse_all']:>6.3f} "
                f"{st['warp_ratio']:>6.2f} {st['erank_net2d']:>5.2f} "
                f"{st['stuck_pct']:>6.1f} {st['fail_loss_drop']:>9} {g0_str} {sr_str} {rst_str}"
            )
        # Optional per-regime breakdown (for tier3_stream)
        regimes = sorted({reg for st in summaries.values() if st for reg in st["by_regime"]})
        if regimes:
            print("  Per-regime SR(%): " + " | ".join(regimes))
            for m, st in summaries.items():
                if st and st["by_regime"]:
                    vals = " | ".join(f"{st['by_regime'].get(r, float('nan')):5.1f}" for r in regimes)
                    print(f"    {m:<15}: {vals}")

    # Cross-shift aggregate summary across all shifts with data
    all_methods = sorted({m for sm in all_shift_summaries.values() for m in sm})
    if len(shifts) >= 2 and all_methods:
        print(f"\n==================== AGGREGATE ACROSS {len(shifts)} SHIFTS ====================")
        agg_hdr = f"{'Method':<15} {'Shifts':>6} {'MeanSR':>7} {'Mean_ρL':>8} {'MeanMSE':>8} {'MeanWarp':>9}"
        print(agg_hdr)
        print("-" * len(agg_hdr))
        for m in all_methods:
            sts = [all_shift_summaries[s][m] for s in shifts if m in all_shift_summaries[s] and all_shift_summaries[s][m]]
            if not sts:
                continue
            mean_sr = safe_mean([x["sr"] for x in sts])
            mean_rl = safe_mean([x["rho_lat"] for x in sts if x["rho_lat"] == x["rho_lat"]])
            mean_mse = safe_mean([x["mse_all"] for x in sts if x["mse_all"] == x["mse_all"]])
            mean_warp = safe_mean([x["warp_ratio"] for x in sts if x["warp_ratio"] == x["warp_ratio"]])
            print(f"{m:<15} {len(sts):>6d} {mean_sr:>7.1f} {mean_rl:>8.3f} {mean_mse:>8.3f} {mean_warp:>9.2f}")


if __name__ == "__main__":
    main()
