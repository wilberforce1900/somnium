"""◇ P2 memory organ: slot memory (ITER17, FUTURE-WORK P2).

O(1)-per-step external memory attached beside the substrate latent h.
K learned slot addresses; read/write are cosine-addressed over K slots with a
learnable inverse-temperature scale, so per-step cost is O(K) and independent of
sequence length (preserving Somnium's O(1) inference property).

    addr : w = softmax(scale * norm(q(ctrl)) @ norm(keys)^T)
    read : r = sum_k w_r[k] M[k]
    write: g = sigmoid(gate(ctrl));  e = g * w_w
           M <- M * (1 - e) + e * tanh(val(v_in))

ctrl = [h, e_t] (latent + current observation embedding).
Write gate bias is initialised negative (sparse writes by default).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class SlotMemory(nn.Module):
    def __init__(self, n_slots: int, d_ctrl: int, d_val: int, d_m: int = 32,
                 gate_bias: float = -2.0, init_scale: float = 4.0) -> None:
        super().__init__()
        if n_slots <= 0:
            raise ValueError("n_slots must be > 0")
        self.n_slots = int(n_slots)
        self.d_m = int(d_m)
        keys = torch.empty(n_slots, d_m)
        nn.init.orthogonal_(keys)
        self.keys = nn.Parameter(keys)
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))
        self.q_read = nn.Linear(d_ctrl, d_m)
        self.q_write = nn.Linear(d_ctrl, d_m)
        self.gate = nn.Linear(d_ctrl, 1)
        self.val = nn.Linear(d_val, d_m)
        with torch.no_grad():
            self.gate.bias.fill_(float(gate_bias))

    def init_state(self, batch: int, like: torch.Tensor) -> torch.Tensor:
        return like.new_zeros((batch, self.n_slots, self.d_m))

    def _address(self, q: torch.Tensor) -> torch.Tensor:
        qn = F.normalize(q, dim=-1, eps=1e-6)
        kn = F.normalize(self.keys, dim=-1, eps=1e-6)
        return torch.softmax(self.scale * (qn @ kn.t()), dim=-1)

    def read(self, mem: torch.Tensor, ctrl: torch.Tensor) -> torch.Tensor:
        w = self._address(self.q_read(ctrl))            # (B, K)
        return (w.unsqueeze(-1) * mem).sum(dim=1)        # (B, d_m)

    def write(self, mem: torch.Tensor, ctrl: torch.Tensor,
              v_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = self._address(self.q_write(ctrl))            # (B, K)
        g = torch.sigmoid(self.gate(ctrl))               # (B, 1)
        e = (g * w).unsqueeze(-1)                        # (B, K, 1)
        v = torch.tanh(self.val(v_in)).unsqueeze(1)      # (B, 1, d_m)
        return mem * (1.0 - e) + e * v, g
