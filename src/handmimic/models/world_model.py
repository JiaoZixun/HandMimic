"""One joint hand-object dynamics network, trained exclusively on simulator transitions."""

import torch
from torch import nn
from torch.nn import functional as F
from . import state as st


def mlp(inp, out, hidden=512, layers=3):
    modules = []
    for i in range(layers):
        modules.extend((nn.Linear(inp if i == 0 else hidden, hidden), nn.SiLU()))
    modules.append(nn.Linear(hidden, out))
    return nn.Sequential(*modules)


class WorldModel(nn.Module):
    def __init__(self, hidden=512, dt=0.02):
        super().__init__()
        self.dt = dt
        self.shape_encoder = mlp(st.GEOMETRY_DIM, 64, 128, 2)
        self.dynamics = mlp(
            st.FEATURE_DIM + st.ACTION_DIM + st.CONTEXT_DIM + 64, st.DELTA_DIM, hidden
        )
        self.termination = mlp(st.FEATURE_DIM + 64 + 33, 1, 64, 2)
        self.contact = mlp(st.FEATURE_DIM + 64, 5, 128, 2)
        nn.init.normal_(self.dynamics[-1].weight, std=1e-4)
        nn.init.zeros_(self.dynamics[-1].bias)

    def step(self, s, action, context, geometry):
        x = torch.cat((st.features(s), action, context, self.shape_encoder(geometry)), -1)
        return st.integrate(s, self.dynamics(x), action, self.dt)

    def failure_logits(self, s, geometry, goal=None):
        if goal is None:
            goal = s.new_zeros(*s.shape[:-1], 33)
        return self.termination(
            torch.cat((st.features(s), self.shape_encoder(geometry), goal), -1)
        ).squeeze(-1)

    def contact_logits(self, s, geometry):
        return self.contact(torch.cat((st.features(s), self.shape_encoder(geometry)), -1))

    def window_loss(
        self, states, actions, context, geometry, failures, contacts=None, failure_goals=None
    ):
        s = states[0]
        errors = []
        hand_errors, object_errors = [], []
        for i, a in enumerate(actions):
            s = self.step(s, a, context, geometry)
            e = st.error(s, states[i + 1]).square()
            he, oe = e[..., :36].mean(-1), e[..., 36:].mean(-1)
            hand_errors.append(he)
            object_errors.append(oe)
            errors.append(0.5 * (he + oe))
        err = torch.stack(errors)
        # Auxiliary heads learn on real next states; imagined states are used only by BPTT.
        g = geometry[None].expand(len(actions), -1, -1)
        bce = F.binary_cross_entropy_with_logits(
            self.failure_logits(states[1:], g, failure_goals), failures.float()
        )
        contact_loss = (
            err.new_zeros(())
            if contacts is None
            else F.binary_cross_entropy_with_logits(
                self.contact_logits(states[1:], g), contacts.float()
            )
        )
        loss = err.mean() + 0.1 * bce + 0.1 * contact_loss
        return loss, dict(
            wm_loss=loss.detach(),
            wm_1step=err[0].mean().detach(),
            wm_kstep=err[-1].mean().detach(),
            wm_hand_kstep=hand_errors[-1].mean().detach(),
            wm_object_kstep=object_errors[-1].mean().detach(),
            contact_loss=contact_loss.detach(),
        )
