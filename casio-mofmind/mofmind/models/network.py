"""MofBrain-Net: two branches, three heads."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn

from mofmind.models.affective_core import AffectiveCore, CoreConfig
from mofmind.models.heads import EmotionHead, PersonalityHead, PolicyHead
from mofmind.models.prosody_encoder import ProsodyEncoder


@dataclass(slots=True)
class SequenceOutput:
    va: Tensor  # [B, S, 2]
    pi: Tensor  # [B, S, 4]
    logits: Tensor  # [B, S, 12]
    touch_logits: Tensor  # [B, S, 5]
    familiarity: Tensor  # [B, S]
    h_last: Tensor  # [1, B, hidden]


class MofBrainNet(nn.Module):
    def __init__(
        self, config: CoreConfig | None = None, policy_mlp: bool = False, touch_encoder: str | None = None
    ) -> None:
        super().__init__()
        self.config = config or CoreConfig()
        if touch_encoder is not None:
            self.config = replace(self.config, touch_encoder=touch_encoder)
        self.prosody = ProsodyEncoder()
        self.core = AffectiveCore(self.config)
        self.emotion = EmotionHead(self.config.hidden)
        self.persona = PersonalityHead(self.config.hidden)
        self.policy = PolicyHead(self.config.hidden, policy_mlp)

    def familiarity(self, prosody: Tensor, centroid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """cos(z, c_owner), 0 where there is no voice (all-zero feature vector)."""
        has_voice = (prosody.abs().sum(dim=-1) > 0).to(prosody.dtype)
        z = self.prosody(prosody)
        return (z * centroid).sum(dim=-1) * has_voice, has_voice, z

    def forward(
        self,
        frames: Tensor,
        context: Tensor,
        prosody: Tensor,
        centroid: Tensor,
        pi_prev: Tensor,
        day: Tensor,
        tau: Tensor | float = 1.0,
        h_prev: Tensor | None = None,
    ) -> SequenceOutput:
        """``frames [B,S,64,64]``, ``context [B,S,4,64]``, ``prosody [B,S,128]``, ``centroid [B,64]``."""
        b, s = frames.shape[:2]
        flat_prosody = prosody.reshape(b * s, -1)
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.prosody.training):
            fam, has_voice, _ = self.familiarity(flat_prosody, centroid.repeat_interleave(s, dim=0))
        episodes, touch = self.core.episode_embedding(
            frames.reshape(b * s, 64, 64), context.reshape(b * s, 4, 64), fam, has_voice
        )
        states, h_last = self.core.temporal_pass(episodes.reshape(b, s, -1), h_prev)
        pi = self.persona(states, pi_prev, day)
        va = self.emotion(states, pi)
        tau_t = tau if isinstance(tau, Tensor) else torch.tensor(float(tau))
        if tau_t.ndim == 2:
            tau_t = tau_t[..., None]
        logits = self.policy(states, va, pi, tau_t)
        touch_logits = self.core.touch.classify(touch).reshape(b, s, -1)
        return SequenceOutput(va, pi, logits, touch_logits, fam.reshape(b, s), h_last)


class StepGraph(nn.Module):
    """One on-device step, the graph that gets exported to ONNX."""

    def __init__(self, net: MofBrainNet) -> None:
        super().__init__()
        self.net = net

    def forward(
        self,
        touch: Tensor,
        context: Tensor,
        prosody: Tensor,
        centroid: Tensor,
        h_prev: Tensor,
        pi_prev: Tensor,
        day: Tensor,
        tau: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        net = self.net
        fam, has_voice, _ = net.familiarity(prosody, centroid)
        episode, _ = net.core.episode_embedding(touch, context, fam, has_voice)
        assert net.core.gru is not None
        states, h_next = net.core.gru(episode[:, None, :], h_prev)
        g = torch.sigmoid(net.persona.gate(states[:, 0])) * 0.10 * torch.exp(-day / 30.0)[:, None]
        pi = (1.0 - g) * pi_prev + g * torch.softmax(net.persona.target(states[:, 0]), dim=-1)
        va = net.emotion(states[:, 0], pi)
        logits = net.policy(states[:, 0], va, pi, tau[:, None])
        return va, pi, logits, h_next, fam


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
