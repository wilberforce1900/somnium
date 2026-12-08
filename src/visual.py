"""Visual world model and parameter-matched CNN+GRU baseline for P4 (ITER19)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .core import WorldModel


class ConvEncoder(nn.Module):
    """3-layer stride-2 Conv2d encoder mapping flattened (C*H*W) -> d_h."""

    def __init__(self, d_h: int = 256, c_in: int = 3, img_size: int = 56) -> None:
        super().__init__()
        if img_size % 8 != 0:
            raise ValueError(f"img_size must be divisible by 8, got {img_size}")
        self.c_in = c_in
        self.img_size = img_size
        self.d_h = d_h
        s = img_size // 8
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, 16, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(32 * s * s, d_h),
            nn.LayerNorm(d_h),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        lead = obs.shape[:-1]
        x = obs.reshape(-1, self.c_in, self.img_size, self.img_size)
        z = self.conv(x)
        return z.reshape(*lead, self.d_h)


class ConvDecoder(nn.Module):
    """3-layer stride-2 ConvTranspose2d decoder mapping d_h -> flattened (C*H*W)."""

    def __init__(self, d_h: int = 256, c_out: int = 3, img_size: int = 56) -> None:
        super().__init__()
        if img_size % 8 != 0:
            raise ValueError(f"img_size must be divisible by 8, got {img_size}")
        self.c_out = c_out
        self.img_size = img_size
        self.d_h = d_h
        self.s = img_size // 8
        self.fc = nn.Sequential(nn.Linear(d_h, 32 * self.s * self.s), nn.GELU())
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(32, 32, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(16, c_out, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        lead = h.shape[:-1]
        x = self.fc(h.reshape(-1, self.d_h)).reshape(-1, 32, self.s, self.s)
        img = self.deconv(x)
        return img.reshape(*lead, self.c_out * self.img_size * self.img_size)


class VisualWorldModel(WorldModel):
    """Somnium WorldModel with ConvEncoder and ConvDecoder for RGB observations."""

    def __init__(
        self,
        n_actions: int = 7,
        d_h: int = 256,
        c_in: int = 3,
        img_size: int = 56,
        lam_rew: float = 1.0,
        lam_dec: float = 0.5,
        lam_ol: float = 0.0,
        cell_kind: str = "linear",
        norm_kind: str = "ln_post",
    ) -> None:
        super().__init__(
            d_obs=1,
            n_actions=n_actions,
            d_h=d_h,
            hidden=16,
            lam_rew=lam_rew,
            lam_dec=lam_dec,
            cell_kind=cell_kind,
            norm_kind=norm_kind,
        )
        self.d_obs = c_in * img_size * img_size
        self.c_in = c_in
        self.img_size = img_size
        self.lam_ol = float(lam_ol)
        self.encoder = ConvEncoder(d_h=d_h, c_in=c_in, img_size=img_size)
        self.obs_head = ConvDecoder(d_h=d_h, c_out=c_in, img_size=img_size)

    def loss_on_batch(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        obs_next: torch.Tensor,
        rew: torch.Tensor,
        input_noise: float = 0.0,
    ):
        loss, parts = super().loss_on_batch(obs, act, obs_next, rew, input_noise=input_noise)
        if self.lam_ol > 0.0 and obs.shape[1] >= 2:
            dev = next(self.substrate.cell.parameters()).device
            obs_d = obs.to(dev)
            act_d = act.to(dev)
            obs_next_d = obs_next.to(dev)
            B, T, _ = obs_d.shape
            h = self.substrate.spawn(B).h
            h, _ = self.rollout_step(h, obs_d[:, 0], act_d[:, 0])
            l_ol_jepa = obs_d.new_tensor(0.0)
            l_ol_dec = obs_d.new_tensor(0.0)
            for t in range(1, T):
                h, _ = self.rollout_step_latent(h, h, act_d[:, t])
                l_ol_jepa = l_ol_jepa + F.mse_loss(h, self.embed(obs_next_d[:, t]).detach())
                l_ol_dec = l_ol_dec + F.mse_loss(self.decode_obs(h), obs_next_d[:, t])
            l_ol = (l_ol_jepa + self.lam_dec * l_ol_dec) / (T - 1)
            loss = loss + self.lam_ol * l_ol
            parts["ol"] = float(l_ol.detach())
        return loss, parts


class VisualARBaseline(nn.Module):
    """Parameter-matched ConvEncoder + GRUCell + ConvDecoder autoregressive baseline."""

    def __init__(
        self,
        n_actions: int = 7,
        d_ar: int = 256,
        c_in: int = 3,
        img_size: int = 56,
        lam_rew: float = 1.0,
    ) -> None:
        super().__init__()
        self.n_actions = n_actions
        self.d_ar = d_ar
        self.d_obs = c_in * img_size * img_size
        self.lam_rew = lam_rew
        self.encoder = ConvEncoder(d_h=d_ar, c_in=c_in, img_size=img_size)
        self.gru = nn.GRUCell(d_ar + n_actions, d_ar)
        self.obs_head = ConvDecoder(d_h=d_ar, c_out=c_in, img_size=img_size)
        self.reward_head = nn.Linear(d_ar, 1)

    def spawn_h(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.d_ar, device=device)

    def rollout_step(
        self, h: torch.Tensor, obs: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        dev = h.device
        z = self.encoder(obs.to(dev))
        a = F.one_hot(action.to(dev).long(), self.n_actions).to(z.dtype)
        h_next = self.gru(torch.cat([z, a], dim=-1), h)
        return h_next, None

    def decode_obs(self, h: torch.Tensor) -> torch.Tensor:
        return self.obs_head(h)

    def predict_reward(self, h: torch.Tensor) -> torch.Tensor:
        return self.reward_head(h).squeeze(-1)

    def loss_on_batch(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        obs_next: torch.Tensor,
        rew: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        dev = next(self.parameters()).device
        obs = obs.to(dev)
        act = act.to(dev)
        obs_next = obs_next.to(dev)
        rew = rew.to(dev)
        B, T, _ = obs.shape
        h = self.spawn_h(B, dev)
        obs_preds, rew_preds = [], []
        for t in range(T):
            h, _ = self.rollout_step(h, obs[:, t], act[:, t])
            obs_preds.append(self.decode_obs(h))
            rew_preds.append(self.predict_reward(h))
        obs_hat = torch.stack(obs_preds, dim=1)
        rew_hat = torch.stack(rew_preds, dim=1)
        l_dec = F.mse_loss(obs_hat, obs_next)
        l_rew = F.mse_loss(rew_hat, rew)
        loss = l_dec + self.lam_rew * l_rew
        return loss, {"dec": float(l_dec.detach()), "rew": float(l_rew.detach())}


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def match_ar_width(
    som_model: VisualWorldModel,
    c_in: int = 3,
    img_size: int = 56,
    n_actions: int = 7,
) -> int:
    """Find d_ar (multiple of 4) minimizing |params(VisualARBaseline) - params(som_model)|."""
    target = count_params(som_model)
    best_d = 256
    best_diff = float("inf")
    for d_ar in range(32, 449, 4):
        ar = VisualARBaseline(n_actions=n_actions, d_ar=d_ar, c_in=c_in, img_size=img_size)
        diff = abs(count_params(ar) - target)
        if diff < best_diff:
            best_diff = diff
            best_d = d_ar
    rel = best_diff / max(target, 1)
    if rel > 0.03:
        raise AssertionError(
            f"Parameter mismatch {rel:.4f} > 0.03 (target={target}, best_d={best_d})"
        )
    return best_d
