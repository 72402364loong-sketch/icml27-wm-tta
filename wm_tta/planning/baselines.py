"""Additional TTA baselines for Phase 1 Kill-Gate:
1. ShiftOnlineTrainer: zero-gradient closed-form zero-order latent offset EMA (sft-JEPA Shift-Online).
2. SftJEPATrainer: episode-resetting Fast closed-form offset + cross-episode Slow LoRA on predictor.
"""

import logging
import math

import torch
import torch.nn as nn

from .adajepa import AdaJEPATrainer

log = logging.getLogger(__name__)


def _obs_slice(wm, z: torch.Tensor) -> torch.Tensor:
    if wm.concat_dim == 0:
        return z[:, :, :-1, :]
    return z[:, :, :, :-wm.action_dim]


def _add_obs_delta(wm, z: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    z = z.clone()
    if wm.concat_dim == 0:
        z[:, :, :-1, :] = z[:, :, :-1, :] + delta
    else:
        z[:, :, :, :-wm.action_dim] = z[:, :, :, :-wm.action_dim] + delta
    return z


class ShiftOnlineTrainer:
    """Zero-order closed-form latent offset tracker (no weight gradients, zero Jacobian warping).

    Maintains an EMA offset delta_t over predicted obs tokens:
        z_pred_cal = z_pred_base + delta_t
    """

    def __init__(self, wm, ema_beta: float = 0.7, steps: int = 1):
        self.wm = wm
        self.ema_beta = float(ema_beta)
        self.steps = int(steps)
        self.device = next(wm.parameters()).device
        self.criterion = nn.MSELoss()
        self.delta = None
        self._orig_predict = wm.predict

        def predict_with_shift(z):
            out = self._orig_predict(z)
            if self.delta is not None:
                out = _add_obs_delta(self.wm, out, self.delta.to(out.device, out.dtype))
            return out

        wm.predict = predict_with_shift
        log.info("ShiftOnlineTrainer initialized: ema_beta=%.2f, 0 gradient params.", self.ema_beta)

    def reset(self):
        self.delta = None

    @torch.no_grad()
    def _prepare_segment(self, obs, act):
        from utils import move_to_device

        obs = move_to_device({k: v.clone() for k, v in obs.items()}, self.device)
        act = act.to(self.device)
        act = torch.cat([act, torch.zeros_like(act[:, :1])], dim=1)
        return obs, act

    @torch.no_grad()
    def finetune(self, obs_seqs: list, act_seqs: list, merge: bool = True) -> list:
        if not obs_seqs or self.steps <= 0:
            return []
        if merge and len(obs_seqs) > 1:
            obs_seqs, act_seqs = AdaJEPATrainer._merge_segments(obs_seqs, act_seqs)

        errs = []
        for o, a in zip(obs_seqs, act_seqs):
            obs_d, act_d = self._prepare_segment(o, a)
            z = self.wm.encode(obs_d, act_d)
            T = z.shape[1] - 1
            if T < 1:
                continue
            window = min(self.wm.num_hist, T)
            for t in range(T - window + 1):
                z_src = z[:, t : t + window]
                z_tgt = z[:, t + 1 : t + 1 + window]
                z_base = self._orig_predict(z_src)
                # (b, window, P, D_obs) -> mean over (b, window)
                err = (_obs_slice(self.wm, z_tgt) - _obs_slice(self.wm, z_base)).mean(
                    dim=(0, 1), keepdim=True
                )
                errs.append(err)

        if not errs:
            return [0.0]

        mean_err = torch.stack(errs, dim=0).mean(dim=0)
        if self.delta is None:
            self.delta = mean_err.detach().clone()
        else:
            self.delta = (1.0 - self.ema_beta) * self.delta + self.ema_beta * mean_err.detach()

        # Report post-calibration MSE on the buffer for apples-to-apples logging
        post_losses = []
        for o, a in zip(obs_seqs, act_seqs):
            obs_d, act_d = self._prepare_segment(o, a)
            z = self.wm.encode(obs_d, act_d)
            T = z.shape[1] - 1
            if T < 1:
                continue
            window = min(self.wm.num_hist, T)
            for t in range(T - window + 1):
                z_src = z[:, t : t + window]
                z_tgt = z[:, t + 1 : t + 1 + window]
                z_pred = self.wm.predict(z_src)
                post_losses.append(
                    self.criterion(_obs_slice(self.wm, z_pred), _obs_slice(self.wm, z_tgt))
                )
        loss_val = float(torch.stack(post_losses).mean().item()) if post_losses else 0.0
        return [loss_val]

    @torch.no_grad()
    def score_segments(self, obs_seqs: list, act_seqs: list) -> list:
        scores = []
        for o, a in zip(obs_seqs, act_seqs):
            obs_d, act_d = self._prepare_segment(o, a)
            z = self.wm.encode(obs_d, act_d)
            T = z.shape[1] - 1
            if T < 1:
                scores.append(0.0)
                continue
            window = min(self.wm.num_hist, T)
            losses = []
            for t in range(T - window + 1):
                z_pred = self.wm.predict(z[:, t : t + window])
                z_tgt = z[:, t + 1 : t + 1 + window]
                losses.append(self.criterion(_obs_slice(self.wm, z_pred), _obs_slice(self.wm, z_tgt)))
            scores.append(float(torch.stack(losses).mean().item()))
        return scores


class LoRALinear(nn.Module):
    """Minimal zero-dependency LoRA wrapper around an existing frozen nn.Linear."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scaling = float(alpha) / max(self.rank, 1)
        dev = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features, device=dev, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank, device=dev, dtype=dtype))
        self.enabled = True
        self.reset_lora()

    @torch.no_grad()
    def reset_lora(self):
        rng_state = torch.get_rng_state()
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        torch.set_rng_state(rng_state)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if not self.enabled:
            return base_out
        return base_out + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scaling


def inject_predictor_lora(predictor: nn.Module, rank: int = 8, alpha: float = 16.0) -> list:
    """Wrap Attention to_qkv and to_out[0] Linear layers in predictor.transformer.layers with LoRA."""
    lora_modules = []
    if not hasattr(predictor, "transformer") or not hasattr(predictor.transformer, "layers"):
        raise ValueError("Predictor does not expose transformer.layers for LoRA injection.")
    for attn, _ff in predictor.transformer.layers:
        if isinstance(attn.to_qkv, nn.Linear):
            attn.to_qkv = LoRALinear(attn.to_qkv, rank=rank, alpha=alpha)
            lora_modules.append(attn.to_qkv)
        elif isinstance(attn.to_qkv, LoRALinear):
            lora_modules.append(attn.to_qkv)
        if isinstance(attn.to_out, nn.Sequential) and len(attn.to_out) > 0:
            if isinstance(attn.to_out[0], nn.Linear):
                attn.to_out[0] = LoRALinear(attn.to_out[0], rank=rank, alpha=alpha)
                lora_modules.append(attn.to_out[0])
            elif isinstance(attn.to_out[0], LoRALinear):
                lora_modules.append(attn.to_out[0])
    return lora_modules


class SftJEPATrainer(AdaJEPATrainer):
    """Slow-Fast Test-Time Training baseline (sft-JEPA, 2026.11):
    - Fast learner: per-episode closed-form latent offset delta_fast (reset every episode).
    - Slow learner: cross-episode persistent LoRA on predictor attention (NOT reset between episodes
      unless `reset_slow_each_episode=True`).
    """

    def __init__(
        self,
        wm,
        lr: float = 5e-4,
        steps: int = 1,
        optimizer_name: str = "adam",
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        fast_ema_beta: float = 0.7,
        reset_slow_each_episode: bool = False,
    ):
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.fast_ema_beta = float(fast_ema_beta)
        self.reset_slow_each_episode = bool(reset_slow_each_episode)
        self.lora_modules = inject_predictor_lora(wm.predictor, rank=self.lora_rank, alpha=self.lora_alpha)
        self.delta_fast = None
        self._orig_predict = wm.predict

        def predict_slow_fast(z):
            out = self._orig_predict(z)
            if self.delta_fast is not None:
                out = _add_obs_delta(wm, out, self.delta_fast.to(out.device, out.dtype))
            return out

        wm.predict = predict_slow_fast
        super().__init__(
            wm=wm,
            lr=lr,
            steps=steps,
            optimizer_name=optimizer_name,
            finetune_encoder=False,
        )
        n_params = sum(p.numel() for p in self._ada_predictor_params)
        log.info(
            "SftJEPATrainer initialized: %d LoRA modules (%d slow params, r=%d), fast_ema=%.2f, reset_slow=%s",
            len(self.lora_modules),
            n_params,
            self.lora_rank,
            self.fast_ema_beta,
            self.reset_slow_each_episode,
        )

    def _select_predictor_params(self):
        params = []
        for m in self.lora_modules:
            params.extend([m.lora_A, m.lora_B])
        return params

    def _set_train_mode(self, mode: bool):
        pass  # keep frozen backbone/layernorm in eval mode

    @torch.no_grad()
    def reset(self):
        """Episode boundary reset: ALWAYS reset Fast offset; keep Slow LoRA persistent unless configured."""
        self.delta_fast = None
        if self.reset_slow_each_episode:
            self.reset_slow()

    @torch.no_grad()
    def reset_slow(self):
        """Full reset of Slow LoRA weights (used at end of an entire evaluation run)."""
        for m in self.lora_modules:
            m.reset_lora()

    def finetune(self, obs_seqs: list, act_seqs: list, merge: bool = True) -> list:
        if not obs_seqs or self.steps <= 0:
            return []
        # Step 1: Slow LoRA gradient update (with current detached delta_fast active in wm.predict)
        slow_losses = super().finetune(obs_seqs, act_seqs, merge=merge)

        # Step 2: Closed-form Fast offset update on the updated Slow predictor
        if merge and len(obs_seqs) > 1:
            obs_seqs, act_seqs = self._merge_segments(obs_seqs, act_seqs)
        with torch.no_grad():
            errs = []
            for o, a in zip(obs_seqs, act_seqs):
                obs_d, act_d = self._prepare_segment(o, a)
                z = self.wm.encode(obs_d, act_d)
                T = z.shape[1] - 1
                if T < 1:
                    continue
                window = min(self.wm.num_hist, T)
                for t in range(T - window + 1):
                    z_src = z[:, t : t + window]
                    z_tgt = z[:, t + 1 : t + 1 + window]
                    z_slow = self._orig_predict(z_src)
                    err = (_obs_slice(self.wm, z_tgt) - _obs_slice(self.wm, z_slow)).mean(
                        dim=(0, 1), keepdim=True
                    )
                    errs.append(err)
            if errs:
                mean_err = torch.stack(errs, dim=0).mean(dim=0)
                if self.delta_fast is None:
                    self.delta_fast = mean_err.detach().clone()
                else:
                    self.delta_fast = (
                        (1.0 - self.fast_ema_beta) * self.delta_fast
                        + self.fast_ema_beta * mean_err.detach()
                    )
        return slow_losses
