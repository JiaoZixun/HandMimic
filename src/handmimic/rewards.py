"""Continuous A/G/C objective; hint confidence is never a force observation."""

import torch
from .models import state as st
from .interaction import InteractionGeometry, stage_weights
from .rotations import log, mul, conj


class Rewards:
    def __init__(self):
        self.geometry = InteractionGeometry()

    def __call__(
        self, s, action, ref, task, geometry, info, previous_action=None, anchor=None, trust=None
    ):
        r = ref["states"]
        weights = stage_weights(task)
        anchor = anchor or (s[..., st.OP], s[..., st.OQ])
        enclosure, distance, _, _ = self.geometry.enclosure(s, anchor[0], anchor[1], geometry)
        fixed = torch.cat((s[..., :37], anchor[0], anchor[1], s[..., 44:]), -1)
        local = self.geometry.local(fixed, geometry)
        near = torch.exp(-(local["distance"] / 0.035).square())
        thumb = near[..., [0, 5, 10]].mean(-1)
        others = torch.stack((near[..., 1:5], near[..., 6:10], near[..., 11:15]), -1).mean(-1)
        other_weights = torch.softmax(others * 5, -1)
        other = (other_weights * others).sum(-1)
        normals = local["normal"]
        thumb_normal = normals[..., [0, 5, 10], :].mean(-2)
        grouped_normals = torch.stack(
            (normals[..., 1:5, :], normals[..., 6:10, :], normals[..., 11:15, :]), -3
        ).mean(-3)
        other_normal = (other_weights[..., None] * grouped_normals).sum(-2)
        opposing_geometry = thumb * other * (0.5 - 0.5 * (thumb_normal * other_normal).sum(-1))
        hp = torch.exp(-((s[..., st.WP] - r[..., st.WP]) / 0.08).square().sum(-1))
        hr = torch.exp(-(log(mul(conj(r[..., st.WQ]), s[..., st.WQ])) / 0.8).square().sum(-1))
        finger_open = torch.exp(
            -(s[..., st.Q][..., st.DRIVES.to(s.device)] / 0.5).square().mean(-1)
        )
        load = info["normal_load"]
        weight = info["weight"].clamp_min(0.01)
        active = load[..., :6] / (load[..., :6] + 0.02 * weight[..., None])
        slip = (info["slip"][..., :6] * active).sum(-1) / active.sum(-1).clamp_min(0.01)
        low_slip = torch.exp(-(slip / 0.06).square())
        hand_load = load[..., :6].sum(-1)
        unloaded = torch.sigmoid((1 - load[..., 6] / weight - 0.12) * 8)
        supported = torch.sigmoid(
            (info["impulse"][..., :6, 2].sum(-1) / (weight * info.get("dt", 0.02)) - 0.45) * 8
        )
        lift = torch.sigmoid((info["clearance"] - 0.006) / 0.004)
        small_lift = torch.exp(-((s[..., st.OP][..., 2] - task[..., 7] - 0.025) / 0.018).square())
        hand_lift = torch.exp(
            -((s[..., st.WP][..., 2] - r[..., st.WP][..., 2] - 0.025) / 0.025).square()
        )
        op = torch.exp(-((s[..., st.OP] - r[..., st.OP]) / 0.05).square().sum(-1))
        oq = torch.exp(-(log(mul(conj(r[..., st.OQ]), s[..., st.OQ])) / 0.45).square().sum(-1))
        ov = torch.exp(-((s[..., st.OV] - r[..., st.OV]) / 0.25).square().sum(-1))
        # Trust only gates learned contact/object gradients, never geometric cold start.
        t = s.new_ones(3) if trust is None else trust
        a = 0.4 * hp * ref["approach_confidence"] + 0.15 * hr + 0.3 * enclosure + 0.15 * finger_open
        g = (
            0.35 * enclosure
            + 0.24 * opposing_geometry
            + 0.06 * hand_lift * opposing_geometry
            + t[1]
            * (
                0.12 * info["opposed"]
                + 0.08 * unloaded
                + 0.08 * small_lift * enclosure
                + 0.07 * supported * low_slip
            )
        )
        carry = t[2] * (0.55 * op + 0.2 * oq + 0.1 * ov + 0.1 * low_slip + 0.05 * lift)
        stages = torch.stack((a, g, carry), -1)
        objective = (weights * stages).sum(-1)
        smooth = (
            (action - (s[..., st.PA] if previous_action is None else previous_action))
            .square()
            .mean(-1)
        )
        peak = info.get("peak_load", load)[..., :6].amax(-1)
        impact = torch.relu(peak / weight - 2.0).square()
        penetration = info["penetration"]
        # Penalize velocity peaks while allowing deliberate slow rolling/reorientation.
        roll = (1 - task[..., 1]) * torch.relu(s[..., st.OV].norm(dim=-1) - 0.15).square()
        drift = (1 - task[..., 1]) * torch.relu(
            (s[..., st.OP] - task[..., 5:8]).norm(dim=-1) - 0.1
        ).square()
        approach_speed = (1 - task[..., 1]) * torch.relu(
            (s[..., st.WV] - s[..., st.OV]).norm(dim=-1) - 0.2
        ).square()
        penalty = (
            0.015 * smooth
            + 0.02 * impact
            + 0.4 * penetration
            + 0.3 * roll
            + 2 * drift
            + 0.03 * approach_speed
        )
        penalty += 0.005 * (1 - task[..., 1]) * task[..., 3] / 500
        if "normal_speed" in info:
            penalty += (
                0.1
                * (1 - task[..., 1])
                * torch.relu(info["normal_speed"][..., :6].amax(-1) - 0.12).square()
            )
        penalty += 0.01 * info.get("hand_table", s.new_zeros(s.shape[:-1])) / weight
        reward = objective - penalty
        return reward, dict(
            approach=hp,
            enclosure=enclosure,
            enclosure_distance=distance,
            opposed=info["opposed"],
            opposed_geometry=opposing_geometry,
            hand_load=hand_load,
            table_unload=unloaded,
            lift=lift,
            slip=slip,
            carry=carry,
            object_pos=op,
            object_rot=oq,
            impact=impact,
            drift=drift,
            reward=reward,
            loss_A=-weights[..., 0] * a,
            loss_G=-weights[..., 1] * g,
            loss_C=-weights[..., 2] * carry,
            loss_weights=-(weights * stages.detach()).sum(-1),
        )


def failure(s, ref=None, task=None, clearance=None):
    invalid = ~torch.isfinite(s).all(-1)
    escaped = (s[..., st.WP].abs().amax(-1) > 1.5) | (s[..., st.OP].abs().amax(-1) > 1.5)
    escaped |= s[..., st.OP][..., 2] < -0.1
    if clearance is not None:
        escaped |= clearance < -0.08
    return invalid | escaped
