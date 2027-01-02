"""GHC: Gated Hierarchical Calibration for Test-Time World Model Adaptation.

Three minimalist, theory-grounded mechanisms mapped 1-to-1 to Phase 1 failure laws:
  1. Action-Orthogonal Gated L0 Fast Shift (Theorem 1):
     Collects all T step-aligned residuals from the recent buffer (T=5 on recent5)
     and runs a closed-form (d_a+1)x(d_a+1) ridge F-test on the spatially invariant
     proprioceptive residual channel (falling back to full obs if no proprio) to
     separate 0th-order constant drift c from 1st-order action-proportional error W*u.
     Gates the full-obs EMA offset delta_fast by partial intercept R^2 and directional
     diversity d_u — active on Tier 1 (force), attenuated on Tier 2/3 (zero Warp explosion).
  2. Decoupled & Null-Space Anchored Slow LoRA (Theorem 2a):
     Matches sft-JEPA's fast per-iter Adam adaptation speed while decoupling Slow
     gradients from delta_fast and applying gentle L2 shrinkage toward the frozen base
     (anchor_decay=1e-3) to prevent unexcited null-space drift.
  3. Dual-Condition Neutral-Anchor Reset Gate (Theorem 2b + Proposition 3):
     Zero-extra-memory, zero-extra-env-call safety gate that resets Slow LoRA to the
     frozen base (after warmup_updates=25) under EITHER failure mode:
       (a) Negative Transfer (Winsorized Prequential CUSUM): multi-chunk out-of-sample
           log(avg(e_slow) / avg(e_base)) exceeds threshold (catches regime switches
           with zero false triggers in stationary shifts);
       (b) Lazy Identity Collapse (Interventional Action-Sensitivity Floor): EMA of
           1-step interventional ratio ||f_theta(h, do(a)) - f_theta(h, do(-a))|| /
           ||f_0(h, do(a)) - f_0(h, do(-a))|| drops below sens_collapse_thresh (catches
           action-Jacobian erasure under high inertia where e_slow < e_base hides collapse).
"""

import logging
import math

import torch
import torch.nn as nn

from .adajepa import AdaJEPATrainer
from .baselines import _add_obs_delta, _obs_slice, inject_predictor_lora

log = logging.getLogger(__name__)


def _proprio_slice(wm, z: torch.Tensor) -> torch.Tensor:
    """Extract spatially invariant proprioceptive token slice (or full obs if no proprio)."""
    if getattr(wm, "proprio_dim", 0) <= 0:
        return _obs_slice(wm, z)
    if wm.concat_dim == 0:
        return z[:, :, -2:-1, :]
    # concat_dim == 1: proprio is tiled identically across all patches; take patch 0
    return z[:, :, 0:1, -(wm.proprio_dim + wm.action_dim) : -wm.action_dim]


def _act_slice(wm, z: torch.Tensor) -> torch.Tensor:
    """Extract per-(batch, time) action embedding slice from encoded latent z -> (B, T, D_act)."""
    if wm.concat_dim == 0:
        return z[:, :, -1, :]
    return z[:, :, 0, -wm.action_dim :]


def _replace_action_emb(wm, z: torch.Tensor, act_cf: torch.Tensor) -> torch.Tensor:
    """Swap action embedding slice inside encoded latent z without re-encoding images."""
    act_emb = wm.encode_act(act_cf)
    z_cf = z.clone()
    if wm.concat_dim == 0:
        z_cf[:, :, -1, :] = act_emb
    else:
        act_tiled = act_emb.unsqueeze(2).expand(-1, -1, z.shape[2], -1)
        if getattr(wm, "num_action_repeat", 1) > 1:
            act_tiled = act_tiled.repeat(1, 1, 1, wm.num_action_repeat)
        z_cf[:, :, :, -wm.action_dim :] = act_tiled
    return z_cf


def compute_orthogonal_l0_gate(
    u_net: torch.Tensor,
    residuals: torch.Tensor,
    ridge_u: float = 1e-2,
    ridge_c: float = 1e-3,
    min_windows: int = 3,
    min_div_u: float = 0.15,
    r2_thresh: float = 0.30,
) -> tuple:
    """Closed-form action-orthogonal F-test gating 0th-order vs. 1st-order shifts.

    Args:
        u_net: (N, d_a) net action vectors per transition step (float32).
        residuals: (N, D) flattened residuals (proprio channel when available) (float32).
    Returns:
        (gate: float, diag: dict)
    """
    N, d_a = u_net.shape
    device = residuals.device

    u_f = u_net.float()
    r_f = residuals.float()

    # Directional excitation diversity d_u = 1 - ||mean(u)||^2 / mean(||u||^2) in [0, 1]
    u_mean_sq = float((u_f.mean(dim=0) ** 2).sum().item())
    u_sq_mean = float((u_f ** 2).sum(dim=-1).mean().item())
    div_u = 0.0 if u_sq_mean < 1e-8 else max(0.0, min(1.0, 1.0 - u_mean_sq / (u_sq_mean + 1e-8)))

    if N < min_windows:
        return 0.0, {"ghc/l0_div_u": div_u, "ghc/l0_r2_int": 0.0, "ghc/l0_gate": 0.0}

    # 1) Pure 1st-order zero-intercept ridge fit: R ~ U @ W1
    UtU = u_f.t() @ u_f + ridge_u * torch.eye(d_a, device=device)
    W1 = torch.linalg.solve(UtU, u_f.t() @ r_f)  # (d_a, D)
    err_no_int = float(((r_f - u_f @ W1) ** 2).sum().item())

    # 2) Joint 0th + 1st-order ridge fit: R ~ [U, 1] @ [W; c^T]
    ones = torch.ones((N, 1), device=device, dtype=torch.float32)
    X = torch.cat([u_f, ones], dim=1)  # (N, d_a + 1)
    reg = torch.diag(
        torch.tensor([ridge_u] * d_a + [ridge_c], device=device, dtype=torch.float32)
    )
    XtX = X.t() @ X + reg
    theta = torch.linalg.solve(XtX, X.t() @ r_f)  # (d_a + 1, D)
    err_with_int = float(((r_f - X @ theta) ** 2).sum().item())

    # Partial R^2 of the action-orthogonal intercept
    r2_int = max(0.0, min(1.0, (err_no_int - err_with_int) / (err_no_int + 1e-8)))

    if div_u < min_div_u or r2_int <= r2_thresh:
        gate = 0.0
    else:
        gate = max(0.0, min(1.0, (r2_int - r2_thresh) / max(1.0 - r2_thresh, 1e-6)))

    return float(gate), {
        "ghc/l0_div_u": float(div_u),
        "ghc/l0_r2_int": float(r2_int),
        "ghc/l0_gate": float(gate),
    }


class NeutralAnchorCUSUM:
    """Robust (Winsorized) one-sided Page-Hinkley / CUSUM negative-transfer detector.

    Caps single-window log-error ratio at `max_step` and uses noise floor `eps` so
    no single-window outlier (e.g., wall collision or near-zero loss) can cause a
    false reset, while any persistent regime switch triggers within <= 2 windows.
    """

    def __init__(
        self,
        drift: float = 0.10,
        threshold: float = 0.80,
        eps: float = 0.02,
        max_step: float = 0.60,
    ):
        self.drift = float(drift)
        self.threshold = float(threshold)
        self.eps = float(eps)
        self.max_step = float(max_step)
        self.stat = 0.0

    def reset(self):
        self.stat = 0.0

    def update(self, e_slow: float, e_base: float) -> tuple:
        """Update statistic with prequential errors; returns (triggered: bool, log_ratio: float, stat: float)."""
        raw_lr = math.log((max(e_slow, 0.0) + self.eps) / (max(e_base, 0.0) + self.eps))
        clipped_lr = max(-1.0, min(self.max_step, raw_lr))
        self.stat = max(0.0, self.stat + clipped_lr - self.drift)
        triggered = self.stat > self.threshold
        return triggered, float(raw_lr), float(self.stat)


class GHCTrainer(AdaJEPATrainer):
    """Gated Hierarchical Calibration (GHC v2) trainer with clean ablation switches."""

    def __init__(
        self,
        wm,
        lr: float = 5e-4,
        steps: int = 1,
        optimizer_name: str = "adam",
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        frameskip: int = 5,
        # Mechanism 1: Orthogonalized Gated + Rank-1 Action-Projected L0 Fast Shift
        enable_l0: bool = True,
        use_l0_gate: bool = True,
        use_dir_proj: bool = False,
        couple_slow_fast: bool = False,
        fast_ema_beta: float = 0.7,
        l0_r2_thresh: float = 0.30,
        l0_min_div: float = 0.15,
        l0_min_windows: int = 3,
        # Mechanism 2: Null-Space Anchored Slow LoRA
        use_anchor: bool = True,
        anchor_decay: float = 1e-3,
        grad_clip: float = 0.0,
        persistent_optim: bool = False,
        # Mechanism 3: Dual-Condition Neutral-Anchor Reset Gate (CUSUM + Action-Sensitivity Collapse)
        use_reset_gate: bool = True,
        cusum_drift: float = 0.10,
        cusum_threshold: float = 0.80,
        cusum_eps: float = 0.02,
        cusum_max_step: float = 0.60,
        cusum_window: int = 3,
        cusum_warmup: int = 25,
        use_sens_gate: bool = False,
        sens_collapse_thresh: float = 0.55,
        sens_ema_beta: float = 0.10,
        reset_slow_each_episode: bool = False,
    ):
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.frameskip = max(1, int(frameskip))

        self.enable_l0 = bool(enable_l0)
        self.use_l0_gate = bool(use_l0_gate)
        self.use_dir_proj = bool(use_dir_proj)
        self.couple_slow_fast = bool(couple_slow_fast)
        self.fast_ema_beta = float(fast_ema_beta)
        self.l0_r2_thresh = float(l0_r2_thresh)
        self.l0_min_div = float(l0_min_div)
        self.l0_min_windows = int(l0_min_windows)

        self.use_anchor = bool(use_anchor)
        self.anchor_decay = float(anchor_decay)
        self.grad_clip = float(grad_clip)
        self.persistent_optim = bool(persistent_optim)

        self.use_reset_gate = bool(use_reset_gate)
        self.cusum = NeutralAnchorCUSUM(
            drift=cusum_drift,
            threshold=cusum_threshold,
            eps=cusum_eps,
            max_step=cusum_max_step,
        )
        self.cusum_window = max(1, int(cusum_window))
        self.cusum_warmup = max(0, int(cusum_warmup))
        self.use_sens_gate = bool(use_sens_gate)
        self.sens_collapse_thresh = float(sens_collapse_thresh)
        self.sens_ema_beta = float(sens_ema_beta)
        self.reset_slow_each_episode = bool(reset_slow_each_episode)

        self.lora_modules = inject_predictor_lora(wm.predictor, rank=self.lora_rank, alpha=self.lora_alpha)
        self.delta_fast = None
        self._l0_gate = 0.0
        self._act_mid = None
        self._act_dir = None
        self._apply_fast = True
        self._orig_predict = wm.predict
        self._persistent_optimizer = None
        self._slow_updates = 0
        self._preq_slow_sum = 0.0
        self._preq_base_sum = 0.0
        self._preq_count = 0
        self._sens_ema = 1.0
        self.last_diag = {}

        def predict_ghc(z):
            out = self._orig_predict(z)
            if self._apply_fast and self.delta_fast is not None:
                delta = self.delta_fast.to(out.device, out.dtype)
                if self.use_dir_proj and self._act_mid is not None and self._act_dir is not None:
                    e_a = _act_slice(wm, z).to(out.dtype)  # (B, T, D_act)
                    mid = self._act_mid.to(out.device, out.dtype)
                    d_dir = self._act_dir.to(out.device, out.dtype)
                    denom = d_dir.pow(2).sum() + 1e-6
                    alpha = ((e_a - mid) * d_dir).sum(dim=-1).div(denom).clamp(-1.0, 1.0)  # (B, T)
                    w_bt = self._l0_gate + (1.0 - self._l0_gate) * alpha  # (B, T)
                    delta = w_bt.unsqueeze(-1).unsqueeze(-1) * delta
                out = _add_obs_delta(wm, out, delta)
            return out

        wm.predict = predict_ghc
        super().__init__(
            wm=wm,
            lr=lr,
            steps=steps,
            optimizer_name=optimizer_name,
            finetune_encoder=False,
        )
        self._persistent_optimizer = self._make_optimizer() if self.persistent_optim else None
        n_params = sum(p.numel() for p in self._ada_predictor_params)
        log.info(
            "GHCTrainer initialized: %d LoRA modules (%d params, r=%d) | "
            "L0=%s(gated=%s, r2=%.2f, minN=%d) | Anchor=%s(decay=%.1e, clip=%.1f, persist_opt=%s) | "
            "ResetGate=%s(drift=%.2f, thresh=%.2f, win=%d, warmup=%d) | "
            "SensGate=%s(thresh=%.2f, ema=%.2f)",
            len(self.lora_modules),
            n_params,
            self.lora_rank,
            self.enable_l0,
            self.use_l0_gate,
            self.l0_r2_thresh,
            self.l0_min_windows,
            self.use_anchor,
            self.anchor_decay,
            self.grad_clip,
            self.persistent_optim,
            self.use_reset_gate,
            cusum_drift,
            cusum_threshold,
            self.cusum_window,
            self.cusum_warmup,
            self.use_sens_gate,
            self.sens_collapse_thresh,
            self.sens_ema_beta,
        )

    def _select_predictor_params(self):
        params = []
        for m in self.lora_modules:
            params.extend([m.lora_A, m.lora_B])
        return params

    def _set_train_mode(self, mode: bool):
        pass  # keep frozen backbone/layernorm in eval mode

    def _set_lora_enabled(self, enabled: bool):
        for m in self.lora_modules:
            m.enabled = bool(enabled)

    def _lora_frobenius_norm(self) -> float:
        with torch.no_grad():
            sq = sum(float((m.lora_B @ m.lora_A).pow(2).sum().item()) * (m.scaling ** 2) for m in self.lora_modules)
            return math.sqrt(max(sq, 0.0))

    @torch.no_grad()
    def reset(self):
        """Episode boundary reset: reset episode-local Fast offset & prequential window."""
        self.delta_fast = None
        self._l0_gate = 0.0
        self._act_mid = None
        self._act_dir = None
        self._preq_slow_sum = 0.0
        self._preq_base_sum = 0.0
        self._preq_count = 0
        if self.reset_slow_each_episode:
            self.reset_slow()

    @torch.no_grad()
    def reset_slow(self):
        """Cleanly reset Slow LoRA weights, persistent optimizer, CUSUM, sensitivity EMA, and Fast offset."""
        for m in self.lora_modules:
            m.reset_lora()
        self.delta_fast = None
        self._l0_gate = 0.0
        self._act_mid = None
        self._act_dir = None
        self.cusum.reset()
        self._slow_updates = 0
        self._preq_slow_sum = 0.0
        self._preq_base_sum = 0.0
        self._preq_count = 0
        self._sens_ema = 1.0
        if self.persistent_optim:
            self._persistent_optimizer = self._make_optimizer()

    @torch.no_grad()
    def _eval_action_sensitivity(self, z: torch.Tensor, z_cf: torch.Tensor) -> float:
        """Compute 1-step interventional action sensitivity ratio ||Delta_theta|| / ||Delta_0||."""
        T_last = z.shape[1] - 1
        if T_last < 1:
            return 1.0
        w = min(self.wm.num_hist, T_last)
        z_src = z[:, T_last - w : T_last]
        z_src_cf = z_cf[:, T_last - w : T_last]
        prev_fast = self._apply_fast
        self._apply_fast = False
        try:
            self._set_lora_enabled(False)
            p0_pos = _obs_slice(self.wm, self._orig_predict(z_src))[:, -1]
            p0_neg = _obs_slice(self.wm, self._orig_predict(z_src_cf))[:, -1]
            delta_0 = float((p0_pos - p0_neg).pow(2).mean().sqrt().item())
            if delta_0 <= 1e-3:
                return 1.0
            self._set_lora_enabled(True)
            pt_pos = _obs_slice(self.wm, self._orig_predict(z_src))[:, -1]
            pt_neg = _obs_slice(self.wm, self._orig_predict(z_src_cf))[:, -1]
            delta_t = float((pt_pos - pt_neg).pow(2).mean().sqrt().item())
            return float(delta_t / (delta_0 + 1e-8))
        finally:
            self._set_lora_enabled(True)
            self._apply_fast = prev_fast

    @torch.no_grad()
    def _eval_prequential_losses(self, obs_newest, act_newest) -> tuple:
        """Compute out-of-sample 1-step MSE on the newest segment for Slow LoRA vs. Frozen Base."""
        o_d, a_d = self._prepare_segment(obs_newest, act_newest)
        z = self.wm.encode(o_d, a_d)
        prev_fast = self._apply_fast
        self._apply_fast = False
        try:
            self._set_lora_enabled(True)
            e_slow = float(self._prediction_loss(z, detach_src=True, detach_tgt=True).item())
            self._set_lora_enabled(False)
            e_base = float(self._prediction_loss(z, detach_src=True, detach_tgt=True).item())
        finally:
            self._set_lora_enabled(True)
            self._apply_fast = prev_fast
        return e_slow, e_base

    def _slow_lora_step(self, all_z: list) -> list:
        """Run anchored Slow LoRA gradient update (decoupled or coupled with detached Fast offset)."""
        prev_fast = self._apply_fast
        self._apply_fast = bool(self.couple_slow_fast)
        self._set_lora_enabled(True)
        self._set_requires_grad(self.wm.predictor, self._ada_predictor_params, True)
        optimizer = self._persistent_optimizer if self.persistent_optim else self._make_optimizer()
        step_losses = []
        try:
            for step in range(self.steps):
                optimizer.zero_grad()
                loss = torch.stack(
                    [self._prediction_loss(z, detach_src=True, detach_tgt=True) for z in all_z]
                ).mean()
                loss.backward()
                if self.use_anchor and self.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(self._ada_predictor_params, self.grad_clip)
                optimizer.step()
                self._slow_updates += 1
                if self.use_anchor and self.anchor_decay > 0.0:
                    with torch.no_grad():
                        # Gentle decoupled null-space shrinkage pulling unexcited LoRA weights to frozen base
                        shrink = max(0.0, 1.0 - self.anchor_decay)
                        for m in self.lora_modules:
                            m.lora_B.mul_(shrink)
                step_losses.append(float(loss.item()))
                log.info("GHC slow step %d/%d  pred_loss=%.6f", step + 1, self.steps, step_losses[-1])
        finally:
            self._set_requires_grad(self.wm.predictor, self._ada_predictor_params, False)
            self._apply_fast = prev_fast
        return step_losses

    @torch.no_grad()
    def _update_fast_l0(self, segments_z: list, act_seqs: list) -> dict:
        """Compute either orthogonalized gated L0 shift (GHC) or naive EMA shift (ablation)."""
        if not self.enable_l0:
            self.delta_fast = None
            return {"ghc/l0_gate": 0.0, "ghc/l0_norm": 0.0, "ghc/l0_r2_int": 0.0, "ghc/l0_div_u": 0.0}

        prev_fast = self._apply_fast
        self._apply_fast = False
        self._set_lora_enabled(True)
        u_list, r_prop_list, mean_errs = [], [], []
        try:
            for z, act_raw in zip(segments_z, act_seqs):
                T = z.shape[1] - 1
                if T < 1:
                    continue
                window = min(self.wm.num_hist, T)
                a_np = act_raw[0].to(self.device).float()
                if a_np.shape[-1] % self.frameskip == 0:
                    d_a = a_np.shape[-1] // self.frameskip
                    u_chunk = a_np.reshape(T, self.frameskip, d_a).mean(dim=1)
                else:
                    u_chunk = a_np

                for t in range(T - window + 1):
                    z_src = z[:, t : t + window]
                    z_tgt = z[:, t + 1 : t + 1 + window]
                    z_slow = self._orig_predict(z_src)
                    err_obs = _obs_slice(self.wm, z_tgt) - _obs_slice(self.wm, z_slow)
                    err_prop = _proprio_slice(self.wm, z_tgt) - _proprio_slice(self.wm, z_slow)
                    mean_errs.append(err_obs.mean(dim=(0, 1), keepdim=True))

                    # Collect ALL T distinct step-aligned transitions (not just T-window+1!)
                    if t == 0:
                        for j in range(window):
                            r_prop_list.append(err_prop[0, j].reshape(-1))
                            u_list.append(u_chunk[j])
                    else:
                        r_prop_list.append(err_prop[0, -1].reshape(-1))
                        u_list.append(u_chunk[t + window - 1])
        finally:
            self._apply_fast = prev_fast

        if not mean_errs:
            return {"ghc/l0_gate": 0.0, "ghc/l0_norm": 0.0, "ghc/l0_r2_int": 0.0, "ghc/l0_div_u": 0.0}

        mean_err = torch.stack(mean_errs, dim=0).mean(dim=0)

        if not self.use_l0_gate:
            # Ablation: un-gated naive EMA shift (matches sft-JEPA Fast branch)
            if self.delta_fast is None:
                self.delta_fast = mean_err.detach().clone()
            else:
                self.delta_fast = (1.0 - self.fast_ema_beta) * self.delta_fast + self.fast_ema_beta * mean_err.detach()
            return {
                "ghc/l0_gate": 1.0,
                "ghc/l0_norm": float(self.delta_fast.norm().item()),
                "ghc/l0_r2_int": 1.0,
                "ghc/l0_div_u": 1.0,
            }

        U = torch.stack(u_list, dim=0)  # (T, d_a)
        R_prop = torch.stack(r_prop_list, dim=0)  # (T, D_prop)
        gate, diag = compute_orthogonal_l0_gate(
            u_net=U,
            residuals=R_prop,
            min_windows=self.l0_min_windows,
            min_div_u=self.l0_min_div,
            r2_thresh=self.l0_r2_thresh,
        )
        self._l0_gate = float(gate)

        if self.use_dir_proj:
            # Rank-1 Action-Projected Fast Shift: preserve 100% on-cone Integral feedback
            # while projecting the (1 - g0) 1st-order residual along the exact (+u_bar, -u_bar) axis!
            if self.delta_fast is None:
                self.delta_fast = mean_err.detach().clone()
            else:
                self.delta_fast = (1.0 - self.fast_ema_beta) * self.delta_fast + self.fast_ema_beta * mean_err.detach()
            raw_acts = [a[0].to(self.device).float() for a in act_seqs if a.shape[1] >= 1]
            if raw_acts:
                act_dtype = next(self.wm.action_encoder.parameters()).dtype
                a_mean = torch.cat(raw_acts, dim=0).mean(dim=0, keepdim=True).unsqueeze(0).to(act_dtype)  # (1, 1, F*d_a)
                e_pos = self.wm.encode_act(a_mean)[0, 0]
                e_neg = self.wm.encode_act(-a_mean)[0, 0]
                if self.wm.concat_dim == 1 and getattr(self.wm, "num_action_repeat", 1) > 1:
                    e_pos = e_pos.repeat(self.wm.num_action_repeat)
                    e_neg = e_neg.repeat(self.wm.num_action_repeat)
                self._act_mid = (0.5 * (e_pos + e_neg)).detach()
                self._act_dir = (0.5 * (e_pos - e_neg)).detach()
            diag["ghc/l0_norm"] = float(self.delta_fast.norm().item())
            return diag

        if gate <= 0.0:
            self.delta_fast = None
            diag["ghc/l0_norm"] = 0.0
            return diag

        gated_target = (gate * mean_err).detach()
        if self.delta_fast is None:
            self.delta_fast = gated_target.clone()
        else:
            self.delta_fast = (1.0 - self.fast_ema_beta) * self.delta_fast + self.fast_ema_beta * gated_target
        diag["ghc/l0_norm"] = float(self.delta_fast.norm().item())
        return diag

    def finetune(self, obs_seqs: list, act_seqs: list, merge: bool = True) -> list:
        if not obs_seqs or self.steps <= 0:
            self.last_diag = {}
            return []

        # Merge contiguous buffer segments once and encode once (encoder is frozen)
        if merge and len(obs_seqs) > 1:
            obs_merged, act_merged = self._merge_segments(obs_seqs, act_seqs)
        else:
            obs_merged, act_merged = obs_seqs, act_seqs

        with torch.no_grad():
            all_z, all_z_cf = [], []
            for o, a in zip(obs_merged, act_merged):
                obs_d, act_d = self._prepare_segment(o, a)
                z = self.wm.encode(obs_d, act_d).detach()
                all_z.append(z)
                if self.use_sens_gate:
                    # Interventional counterfactual: negate ONLY the final step's action (do(a_{T-1} = -a_{T-1}))
                    T_seg = z.shape[1] - 1
                    if T_seg >= 1:
                        act_cf = act_d.clone()
                        act_cf[:, T_seg - 1 : T_seg] = -act_d[:, T_seg - 1 : T_seg]
                        z_cf = _replace_action_emb(self.wm, z, act_cf).detach()
                    else:
                        z_cf = z
                    all_z_cf.append(z_cf)

        # Mechanism 3a: Warmup-Protected Multi-Chunk Prequential Neutral-Anchor CUSUM
        e_slow, e_base = self._eval_prequential_losses(obs_seqs[-1], act_seqs[-1])
        self._preq_slow_sum += e_slow
        self._preq_base_sum += e_base
        self._preq_count += 1

        # Mechanism 3b (optional diagnostic): Interventional Action-Sensitivity Monitor
        sens_ratio = 1.0
        if self.use_sens_gate and all_z_cf:
            sens_ratio = self._eval_action_sensitivity(all_z[-1], all_z_cf[-1])
            self._sens_ema = (1.0 - self.sens_ema_beta) * self._sens_ema + self.sens_ema_beta * min(sens_ratio, 1.5)

        log_ratio = math.log((max(e_slow, 0.0) + 1e-6) / (max(e_base, 0.0) + 1e-6))
        reset_fired = False
        reset_reason = 0  # 0=none, 1=cusum_neg_transfer, 2=sens_collapse
        if self._preq_count >= self.cusum_window:
            avg_slow = self._preq_slow_sum / self._preq_count
            avg_base = self._preq_base_sum / self._preq_count
            self._preq_slow_sum = 0.0
            self._preq_base_sum = 0.0
            self._preq_count = 0
            if self._slow_updates >= self.cusum_warmup:
                triggered, log_ratio, cusum_s = self.cusum.update(avg_slow, avg_base)
                if self.use_reset_gate and triggered:
                    log.info(
                        "GHC Reset [CUSUM Negative Transfer]: avg_slow=%.5f > avg_base=%.5f "
                        "(log_ratio=%.3f, S=%.3f, updates=%d)",
                        avg_slow,
                        avg_base,
                        log_ratio,
                        cusum_s,
                        self._slow_updates,
                    )
                    self.reset_slow()
                    reset_fired = True
                    reset_reason = 1

        if (
            not reset_fired
            and self.use_reset_gate
            and self.use_sens_gate
            and self._slow_updates >= self.cusum_warmup
            and self._sens_ema < self.sens_collapse_thresh
        ):
            log.info(
                "GHC Reset [Lazy Identity Collapse]: sens_ema=%.3f < thresh=%.2f (raw=%.3f, updates=%d)",
                self._sens_ema,
                self.sens_collapse_thresh,
                sens_ratio,
                self._slow_updates,
            )
            self.reset_slow()
            reset_fired = True
            reset_reason = 2

        # Mechanism 2: Decoupled & Null-Space Anchored Slow LoRA update (pure MSE, zero gradient interference)
        step_losses = self._slow_lora_step(all_z)

        # Mechanism 1: Orthogonalized Gated L0 Fast Shift update on post-update Slow residuals
        l0_diag = self._update_fast_l0(all_z, act_merged)

        self.last_diag = {
            "ghc/base_loss": float(e_base),
            "ghc/slow_loss": float(e_slow),
            "ghc/log_err_ratio": float(log_ratio),
            "ghc/cusum_s": float(self.cusum.stat),
            "ghc/act_sens_ratio": float(sens_ratio),
            "ghc/act_sens_ema": float(self._sens_ema),
            "ghc/reset_triggered": 1 if reset_fired else 0,
            "ghc/reset_reason": int(reset_reason),
            "ghc/lora_norm": self._lora_frobenius_norm(),
            **l0_diag,
        }
        return step_losses
