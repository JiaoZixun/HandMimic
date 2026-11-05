import torch
from torch import nn
from .world_model import mlp
from .state import FEATURE_DIM, GEOMETRY_DIM
from ..interaction import TASK_DIM

GOAL_DIM = 48  # wrist(9), fingers(6), object(9), hints(5+15 normals), stage(3), confidence


class Actor(nn.Module):
    def __init__(self, hidden=512, history=3, future_frames=10):
        super().__init__()
        self.history, self.future_frames = history, future_frames
        self.shape_encoder = mlp(GEOMETRY_DIM, 64, 128, 2)
        self.net = mlp(
            (FEATURE_DIM + TASK_DIM) * history + GOAL_DIM * future_frames + 64, 12, hidden
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias[6:] = -1.5

    def forward(self, history, goal, geometry):
        return torch.tanh(
            self.net(
                torch.cat((history.flatten(-2), goal.flatten(-2), self.shape_encoder(geometry)), -1)
            )
        )


class Critic(nn.Module):
    def __init__(self, hidden=512, history=3, future_frames=10):
        super().__init__()
        self.net = mlp(
            (FEATURE_DIM + TASK_DIM) * history + GOAL_DIM * future_frames + GEOMETRY_DIM, 1, hidden
        )

    def forward(self, history, goal, geometry):
        return self.net(torch.cat((history.flatten(-2), goal.flatten(-2), geometry), -1)).squeeze(
            -1
        )
