"""Hand/contact WM conditioned on executed targets, surface support and assistance."""

import torch
from torch import nn
from torch.nn import functional as F

from ..models import state as st
from ..models.world_model import WorldModel, mlp
from ..rotations import apply
from .env import assistance_wrench
from .task import STAGE, ANCHOR_P, ANCHOR_Q, release_strength


REGIMES = ("approach", "contact", "bearing", "slip", "detach")


def regime(info, previous_bearing=None):
    loaded = info["normal_load"][:, :6].sum(-1) > 0.05 * info["weight"]
    bearing = info.get("certified_bearing", torch.zeros_like(loaded))
    slip = (info["slip"][:, :6].amax(-1) > 0.05) & loaded
    out = loaded.long()
    out = torch.where(bearing, 2, out)
    out = torch.where(slip, 3, out)
    if previous_bearing is not None:
        out = torch.where(previous_bearing & ~loaded, 4, out)
    return out


class ContactWorld(nn.Module):
    def __init__(self, cfg, surface):
        super().__init__()
        self.cfg = cfg
        self.surface = surface
        self.base = WorldModel(
            cfg.hidden, cfg.dt, substeps=cfg.substeps, projected_friction=True, conditioning_dim=62
        )
        dim = st.FEATURE_DIM + 12 + 13 + st.CONTEXT_DIM + 8 + 54
        self.condition = mlp(dim, st.HAND_DELTA_DIM, cfg.hidden, 2)
        self.regional = mlp(dim, 54 + 4, cfg.hidden, 2)
        nn.init.zeros_(self.condition[-1].weight)
        nn.init.zeros_(self.condition[-1].bias)
        nn.init.zeros_(self.regional[-1].weight)
        nn.init.constant_(self.regional[-1].bias, -4.0)

    def step(
        self,
        state,
        action,
        targets,
        context,
        geometry,
        task,
        patches,
        confidence,
        zero_assistance=False,
    ):
        cfg = self.cfg
        fixed = (task[:, STAGE] == 0) & (cfg.stage == "A")
        strength = release_strength(task, cfg, zero_assistance)
        anchor = torch.cat((task[:, ANCHOR_P], task[:, ANCHOR_Q]), -1)
        wrench = assistance_wrench(state, anchor, strength, cfg)
        aux = torch.cat((fixed[:, None].float(), strength[:, None], wrench), -1)
        support = self.surface.supported_mask.float().expand(len(state), -1)
        x = torch.cat((st.features(state), action, targets, context, aux, support), -1)
        nxt, info = self.base.step(
            state,
            action,
            context,
            geometry,
            True,
            targets=targets,
            conditioning=torch.cat((aux, support), -1),
        )
        hand = st.integrate_hand(nxt, self.condition(x), action, 0.0, targets)
        raw = self.regional(x)
        surface_load = F.softplus(raw[:, :54]) * info["weight"][:, None] * support
        # Whole-hand geometry controls the gate; targets only classify matched contacts.
        gate = info["gate"].reshape(len(state), -1).amax(-1)
        surface_load = surface_load * gate[:, None]
        _, quality = self.surface.patch_geometry(hand, patches, confidence)
        target = surface_load.reshape(-1, 18, 3) * quality[..., None]
        thumb = (target[:, :3, 0].sum(-1) / info["weight"]).clamp(0, 1)
        other = (target[:, 3:15, 0].sum(-1) / info["weight"]).clamp(0, 1)
        op, oq, ov, ow = st.rigid_object(
            state,
            context,
            info["impulse"].sum(-2) + wrench[:, :3] * cfg.dt,
            info["angular_impulse"].sum(-2) + wrench[:, 3:] * cfg.dt,
            cfg.dt,
            0.5 + 0.5 / cfg.substeps,
        )
        op = torch.where(fixed[:, None], state[:, st.OP], op)
        oq = torch.where(fixed[:, None], state[:, st.OQ], oq)
        ov = torch.where(fixed[:, None], torch.zeros_like(ov), ov)
        ow = torch.where(fixed[:, None], torch.zeros_like(ow), ow)
        nxt = torch.cat((hand[:, :37], op, oq, ov, ow, hand[:, 50:]), -1)
        info.update(
            surface_load=surface_load,
            target_surface_load=target.flatten(-2),
            target_common_fraction=thumb * other,
            surface_common_fraction=(
                (surface_load[:, 0:9:3].sum(-1) / info["weight"]).clamp(0, 1)
                * (surface_load[:, 9:45:3].sum(-1) / info["weight"]).clamp(0, 1)
            ),
            relative_contact_speed=F.softplus(raw[:, 54]) * 0.05,
            self_collision_load=F.softplus(raw[:, 55]) * info["weight"],
            peak_load=info["normal_load"] * (1 + F.softplus(raw[:, 56:57])),
            valid=torch.ones(len(state), device=state.device, dtype=torch.bool),
            assistance_strength=strength,
            assistance_wrench=wrench,
            object_fixed=fixed,
            bearing_probability=torch.sigmoid(raw[:, 57]) * (~fixed) * (strength == 0),
            assistance_work=(
                (wrench[:, :3] * state[:, st.OV]).sum(-1)
                + (wrench[:, 3:] * apply(state[:, st.OQ], state[:, st.OW])).sum(-1)
            )
            * cfg.dt,
        )
        return nxt, info

    def loss(self, batch, library):
        states = batch["state"]
        state = states[0]
        ids = batch["ids"][0]
        context = batch["context"][0]
        geometry = library.geometry.expand(len(state), -1)
        errors = []
        support = self.surface.supported_mask.float()
        for t in range(len(states)):
            predicted, info = self.step(
                state,
                batch["action"][t],
                batch["targets"][t],
                context,
                geometry,
                batch["task"][t],
                library.patches[ids],
                library.confidence[ids],
            )
            error = st.error(predicted, batch["next_state"][t]).square().mean()
            weight = info["weight"].clamp_min(0.01)
            regional = F.smooth_l1_loss(
                torch.log1p(info["surface_load"] / weight[:, None]),
                torch.log1p(batch["surface_load"][t] / weight[:, None]),
                reduction="none",
            )
            error += 0.2 * (regional * support).sum() / support.sum().clamp_min(1) / len(state)
            for key, scale in (
                ("normal_load", weight[:, None]),
                ("impulse", weight[:, None, None] * self.cfg.dt),
                ("angular_impulse", weight[:, None, None] * self.cfg.dt * 0.05),
                ("relative_contact_speed", torch.ones_like(weight)),
                ("penetration", torch.full_like(weight, 0.002)),
                ("self_collision_load", weight),
                ("peak_load", weight[:, None]),
                ("target_common_fraction", torch.ones_like(weight)),
                ("surface_common_fraction", torch.ones_like(weight)),
            ):
                error += 0.1 * F.smooth_l1_loss(info[key] / scale, batch[key][t] / scale)
            error += (
                0.1 * ((info["slip"] - batch["slip"][t]).square() * batch["contacts"][t]).mean()
            )
            error += 0.1 * F.binary_cross_entropy(
                info["bearing_probability"].clamp(1e-5, 1 - 1e-5), batch["bearing"][t].float()
            )
            errors.append(error)
            state = predicted
        return torch.stack(errors).mean()
