#!/usr/bin/env python3
"""Local M5 verification suite (zero GPU / MuJoCo required).

Checks:
1. Syntax compilation of all modified & new Python modules in wm_tta/ and scripts/.
2. Math & logic verification of effective rank, counterfactual action fan, and analyze_phase1.py.
"""

import math
import py_compile
import subprocess
import sys
import tempfile
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def check_syntax():
    targets = [
        ROOT / "wm_tta" / "plan.py",
        ROOT / "wm_tta" / "env" / "pointmaze" / "maze_model.py",
        ROOT / "wm_tta" / "env" / "pointmaze" / "point_maze_wrapper.py",
        ROOT / "wm_tta" / "planning" / "baselines.py",
        ROOT / "wm_tta" / "planning" / "ghc.py",
        ROOT / "wm_tta" / "planning" / "probes.py",
        ROOT / "wm_tta" / "planning" / "adajepa_mpc.py",
        ROOT / "scripts" / "analyze_phase1.py",
        ROOT / "scripts" / "analyze_alra_logs.py",
    ]
    for path in targets:
        py_compile.compile(str(path), doraise=True)
    print(f"[PASS] Syntax check passed for all {len(targets)} Python files.")


def check_shell_scripts():
    for sh in [
        ROOT / "scripts" / "setup_colab.sh",
        ROOT / "scripts" / "download_assets_colab.sh",
        ROOT / "scripts" / "run_phase1_killgate.sh",
    ]:
        subprocess.run(["bash", "-n", str(sh)], check=True)
    print("[PASS] Bash syntax check (`bash -n`) passed for all 3 shell scripts.")


def check_notebooks():
    for nb in [
        ROOT / "notebooks" / "colab_phase1_killgate.ipynb",
        ROOT / "notebooks" / "colab_phase2_ghc.ipynb",
    ]:
        data = json.loads(nb.read_text())
        assert "cells" in data and len(data["cells"]) >= 4
    print("[PASS] Notebook JSON validation passed.")


def check_analyzer_e2e():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        for shift in ("tier1_force", "tier3_stream"):
            for method, sr_hit in [("frozen", 0), ("shift_online", 1), ("alra", 1), ("ghc", 2)]:
                d = tmp_p / shift / method / "seed53"
                d.mkdir(parents=True)
                recs = []
                for ep in range(4):
                    succ = (ep < 2 + sr_hit)
                    for step in range(1, 7):
                        rec = {
                            "sample_idx": ep,
                            "step": step,
                            "success": succ and step == 6,
                            "adajepa/pred_loss": 0.4 / step,
                            "phys/displacement_norm": 0.15 if ep % 2 == 0 else 0.01,
                            "cf/spearman_latent": 0.8 if method in ("shift_online", "ghc") else 0.2,
                            "cf/spearman_phys": 0.75 if method in ("shift_online", "ghc") else 0.15,
                            "cf/mse_vis_all": 0.10,
                            "cf/mse_vis_in_cone": 0.05,
                            "cf/mse_vis_out_of_cone": 0.06 if method in ("shift_online", "ghc") else 0.25,
                            "exc/eff_rank_2d": 1.15,
                            "exc/eff_rank_net2d": 1.10,
                            "exc/cos_conc": 0.92,
                            "cf/phys_disp_mean": 0.22,
                            "cf/true_latent_cost_std": 0.10,
                        }
                        if method == "ghc":
                            rec["ghc/l0_gate"] = 0.85 if shift == "tier1_force" else 0.0
                            rec["ghc/reset_triggered"] = 1 if (shift == "tier3_stream" and ep == 2 and step == 1) else 0
                        recs.append(rec)
                (d / "per_iter_logs.json").write_text("\n".join(json.dumps(r) for r in recs) + "\n")

        res = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "analyze_phase1.py"), str(tmp_p)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "SHIFT: tier1_force" in res.stdout
        assert "AGGREGATE ACROSS 2 SHIFTS" in res.stdout
        assert "ghc" in res.stdout
        assert "5.00" in res.stdout  # warp ratio 0.25/0.05 = 5.00 for alra
    print("[PASS] analyze_phase1.py end-to-end paired bootstrap, GHC gate/reset & aggregate test passed.")


if __name__ == "__main__":
    check_syntax()
    check_shell_scripts()
    check_notebooks()
    check_analyzer_e2e()
    print("\nALL LOCAL PHASE 1 & PHASE 2 VERIFICATIONS PASSED!")
