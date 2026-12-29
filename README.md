# ICML 2027 — Failure Geometry of Test-Time Adaptation in Latent World Models

Working workspace for the 24-day sprint (Dec 29, 2026 – Jan 22, 2027).

## Deadlines & Milestones
- **Dec 31, 2026**: OpenReview non-institutional account registration deadline.
- **Phase 0 (Dec 29 – Dec 31)**: Lock codebase (`alra` fork), verify Colab A100 setup & headless MuJoCo, reproduce Frozen / ALRA / AdaJEPA on `PointMaze-Medium` (seed 53), lock 3 evaluation seeds (`53, 59, 61` — matching ALRA's official logs).
- **Phase 1 (Jan 1 – Jan 4, Kill-Gate)**: Inject Tier 1–3 physical shifts + Counterfactual Action-Fan Spearman ρ & Excitation Effective Rank probes; run Frozen / Shift-Online / AdaJEPA / ALRA / sft-JEPA; make go/pivot/abort decision on Jan 4 evening.
- **Phase 2 (Jan 5 – Jan 14)**: Minimalist gated calibration (L0/L1/L2), multi-seed paired bootstrap CIs, cross-env validation (PushT/PushObj or LeWM Reacher); **Jan 14 (AoE) Abstract submission**.
- **Phase 3 (Jan 15 – Jan 22)**: Theory / error decomposition + ablations + Two-Stage Reviewing polish (first 2 pages & Figure 1); **Jan 22 (AoE) Full Paper submission**.

## Directory Layout
```text
icml27-wm-tta/
├── refs/                      # Read-only upstream reference repos (alra, adajepa, le-wm)
├── scripts/
│   ├── setup_colab.sh         # Fast (~2 min) Linux/CUDA + MuJoCo 2.10 + uv env setup for Colab
│   ├── download_assets_colab.sh # One-time checkpoint/data download to Google Drive
│   └── analyze_alra_logs.py   # Local M5 analysis of upstream ALRA 80-run logs
├── notebooks/
│   └── colab_phase0_runner.ipynb # Ready-to-run Colab notebook (Drive mount + smoke test)
└── README.md
```

## Compute Discipline (M5 Local + Colab A100)
1. **Never debug on A100**: develop and unit-test locally on M5; smoke-test Colab installation and 5-episode runs on **T4 / L4**; switch to **A100** only for full multi-seed sweeps (~7.5 min per 100 episodes on PointMaze-Medium).
2. **Drive-backed persistence**: checkpoints & eval data live in `/content/drive/MyDrive/icml27_wm_tta/assets` (downloaded once). Every run writes incremental per-episode `.jsonl` directly to Drive so disconnections never lose progress.
3. **Seed Alignment**: We use seeds `53, 59, 61` (first 3 of ALRA's 5 seeds `53, 59, 61, 101, 103`) so our frozen/AdaJEPA/ALRA baselines align 1-to-1 with upstream logs.
