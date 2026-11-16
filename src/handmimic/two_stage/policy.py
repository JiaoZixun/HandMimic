"""Shared region/patch encoder, endpoint actions and exact squashed-Gaussian PPO."""

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from ..models import state as st
from ..models.endpoint_policy import (
    EndpointPolicy,
    endpoint_observation,
    ENDPOINT_DIM,
    _rotation_from_6d,
    limit_targets,
    targets_to_action,
    DRIVE_UPPER,
)
from ..models.world_model import mlp
from ..rotations import apply, exp, matrix, mul
from .task import TASK_DIM, STAGE

OBS_DIM = 55 + 18 + TASK_DIM
ACTION_DIM = 21


def observation(state, task):
    current = endpoint_observation(state)
    future = state.clone()
    future[:, st.WP] = state[:, st.WP] + 0.005 * state[:, st.WV]
    future[:, st.WQ] = mul(state[:, st.WQ], exp(0.005 * state[:, st.WW]))
    future[:, st.Q] = state[:, st.Q] + 0.005 * state[:, st.QD]
    velocity = (endpoint_observation(future)[:, :18] - current[:, :18]) / 0.005
    return torch.cat((current, velocity, task), -1)


def gaussian_log_prob(distribution, raw):
    # Stable tanh Jacobian, including near-saturated actions.
    correction = 2 * (raw.new_tensor(2.0).log() - raw - F.softplus(-2 * raw))
    return (distribution.log_prob(raw) - correction).sum(-1)


class ContactPolicy(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.history = cfg.history
        self.feedback_load = cfg.contact_min_weight
        self.feedback_speed = cfg.max_relative_speed
        self.point = mlp(7, 64, 64, 2)
        self.region = nn.Embedding(18, 32)
        self.token = mlp(64 + 32 + 5, 64, 128, 2)
        self.body = mlp(OBS_DIM * cfg.history + 64 + 28, cfg.hidden, cfg.hidden, 2)
        self.value_body = mlp(OBS_DIM * cfg.history + 64 + 28, cfg.hidden, cfg.hidden, 2)
        self.mean = nn.Linear(cfg.hidden, ACTION_DIM)
        self.value = nn.Linear(cfg.hidden, 1)
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), -1.6))
        nn.init.zeros_(self.mean.weight)
        nn.init.zeros_(self.mean.bias)
        self.executor = EndpointPolicy(cfg.hidden, cfg.history, 4)
        # Historical endpoint actor/critic are not used. Only the calibrated adapter
        # and execution limiter are shared with the prior experiment.
        self.executor.shared.requires_grad_(False)

    def encode(self, history, patches, confidence, support, future):
        valid = patches[..., 6] > 0
        point = self.point(patches).masked_fill(~valid[..., None], -1e4).amax(-2)
        point = torch.where(valid.any(-1, keepdim=True), point, torch.zeros_like(point))
        region = self.region(torch.arange(18, device=history.device))[None].expand(
            len(history), -1, -1
        )
        support3 = support.reshape(-1, 18, 3).float()
        tokens = self.token(
            torch.cat(
                (
                    point,
                    region,
                    confidence[..., None],
                    support3,
                    valid.any(-1, keepdim=True).float(),
                ),
                -1,
            )
        )
        eligible = support3[..., 0] * confidence
        pooled = (tokens * eligible[..., None]).sum(-2) / eligible.sum(-1, keepdim=True).clamp_min(
            1e-6
        )
        x = self.body(torch.cat((history.flatten(-2), pooled, future), -1))
        value_input = torch.cat((history.flatten(-2), pooled.detach(), future), -1)
        return Normal(self.mean(x), self.log_std.clamp(-4, 0).exp()), self.value(
            self.value_body(value_input)
        ).squeeze(-1)

    def sample(self, history, patches, confidence, support, future, deterministic=False):
        distribution, value = self.encode(history, patches, confidence, support, future)
        raw = distribution.mean if deterministic else distribution.rsample()
        return torch.tanh(raw), raw, gaussian_log_prob(distribution, raw), value

    def evaluate(self, history, patches, confidence, support, future, raw):
        distribution, value = self.encode(history, patches, confidence, support, future)
        return gaussian_log_prob(distribution, raw), distribution.entropy().sum(-1), value

    def execute(
        self,
        state,
        task,
        action,
        patches,
        confidence,
        seed=None,
        feedback=False,
        feedback_info=None,
    ):
        current = endpoint_observation(state)[:, :ENDPOINT_DIM]
        valid = patches[..., 6] > 0
        weights = patches[..., 6] / patches[..., 6].sum(-1, keepdim=True).clamp_min(1e-8)
        anchors = (weights[..., None] * patches[..., :3]).sum(-2)
        normal = F.normalize((weights[..., None] * patches[..., 3:6]).sum(-2), dim=-1, eps=1e-6)
        region_valid = (confidence > 0.01) & valid.any(-1)
        tips = current[:, :15].reshape(-1, 5, 3)
        # Any segment within a digit may realize its functional contact goal.
        dist = (
            (anchors[:, :15] - tips.repeat_interleave(3, dim=1))
            .norm(dim=-1)
            .masked_fill(~region_valid[:, :15], 10.0)
        )
        digit_weights = torch.softmax(-dist.reshape(-1, 5, 3) / 0.02, dim=-1)
        target = (anchors[:, :15].reshape(-1, 5, 3, 3) * digit_weights[..., None]).sum(-2)
        normals = (normal[:, :15].reshape(-1, 5, 3, 3) * digit_weights[..., None]).sum(-2)
        distance = torch.minimum(dist[:, :3].amin(-1), dist[:, 3:15].amin(-1))
        near = (1 - distance / 0.06).clamp(0, 1)
        reach = target + (0.04 * (1 - near))[:, None, None] * normals
        pull = reach - tips
        pull = pull * (0.025 / pull.norm(dim=-1, keepdim=True).clamp_min(0.025)).clamp(max=1)
        pull *= region_valid[:, :15].reshape(-1, 5, 3).any(-1)[..., None]
        stage_a = (task[:, STAGE] == 0)[:, None, None]
        target_tips = tips + stage_a * pull + action[:, :15].reshape(-1, 5, 3) * 0.035
        palm = current[:, 15:18] + action[:, 15:18] * 0.035
        rotation = matrix(exp(action[:, 18:21] * 0.12)) @ _rotation_from_6d(current[:, 18:24])
        endpoints = torch.cat(
            (target_tips.flatten(-2), palm, rotation[..., :, :2].reshape(-1, 6)), -1
        )
        raw = self.executor.adapter(state, endpoints)
        if seed is not None:
            world_seed = state[:, st.OP] + apply(state[:, st.OQ], seed[:, :3])
            prior = (
                (world_seed - state[:, st.TP])
                * (1 - near)[:, None]
                * 0.12
                * (task[:, STAGE] == 0)[:, None]
            )
            raw = torch.cat((raw[:, :3] + prior, raw[:, 3:]), -1)
        if feedback:
            # Low-speed closure is a real exploration/controller action, never PPO data.
            increment = state.new_full((len(state), 6), 0.008)
            increment[:, 0] = 0  # Thumb opposition is not a flexion drive.
            if feedback_info is not None:
                load = feedback_info["target_surface_load"][:, 0::3].reshape(-1, 6, 3).sum(-1)
                loaded = load[:, :5] > self.feedback_load * feedback_info["weight"][:, None]
                increment[:, 1:] *= ~loaded
                increment *= (feedback_info["relative_contact_speed"] <= self.feedback_speed)[
                    :, None
                ]
            drive = (state[:, st.TJ] + increment).minimum(state.new_tensor(DRIVE_UPPER))
            raw = torch.cat((state[:, st.TP], state[:, st.TQ], drive), -1)
        targets = limit_targets(state, raw, near)
        return targets_to_action(state, targets), targets, endpoints


def gae(rewards, values, next_values, terminated, truncated, gamma, lam):
    """Time limits bootstrap final observations but never propagate across resets."""
    advantage = torch.zeros_like(rewards)
    tail = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] * (~terminated[t]) - values[t]
        tail = delta + gamma * lam * (~(terminated[t] | truncated[t])) * tail
        advantage[t] = tail
    return advantage, advantage + values


def ppo_loss(new_log_prob, old_log_prob, advantage, value, returns, entropy, cfg):
    ratio = (new_log_prob - old_log_prob).exp()
    surrogate = torch.minimum(
        ratio * advantage, ratio.clamp(1 - cfg.ppo_clip, 1 + cfg.ppo_clip) * advantage
    )
    return (
        -surrogate.mean()
        + cfg.value_weight * F.mse_loss(value, returns)
        - cfg.entropy_weight * entropy.mean()
    )
