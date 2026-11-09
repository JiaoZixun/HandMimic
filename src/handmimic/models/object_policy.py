"""Deterministic object-effect Actor and learned value critic."""

from torch import nn
import torch
from .world_model import mlp
from .state import GEOMETRY_DIM
from ..object_task import FEATURE_DIM, GOAL_DIM


class ObjectActor(nn.Module):
    def __init__(self, hidden=512, history=3, future=4):
        super().__init__()
        self.history, self.future = history, future
        self.shape = mlp(GEOMETRY_DIM, 64, 128, 2)
        self.net = mlp(FEATURE_DIM * history + GOAL_DIM * future + 64, 12, hidden)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias[6:].fill_(-1.8)

    def forward(self, history, goals, geometry):
        return torch.tanh(
            self.net(torch.cat((history.flatten(-2), goals.flatten(-2), self.shape(geometry)), -1))
        )


class ObjectCritic(nn.Module):
    def __init__(self, hidden=512, history=3, future=4):
        super().__init__()
        self.net = mlp(FEATURE_DIM * history + GOAL_DIM * future + GEOMETRY_DIM, 1, hidden)

    def forward(self, history, goals, geometry):
        return self.net(torch.cat((history.flatten(-2), goals.flatten(-2), geometry), -1)).squeeze(
            -1
        )
