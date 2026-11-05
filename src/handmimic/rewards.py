"""The same differentiable hand-object objective for real and imagined transitions."""

import torch
from .models import state as st
from .robot import InspireKinematics
from .rotations import apply, conj, log, mul


class Rewards:
    def __init__(self):
        self.fk = InspireKinematics()

    def __call__(
        self,
        s,
        action,
        ref,
        object_weight=1.0,
        ablation="full",
        contact_support=None,
        previous_action=None,
    ):
        r = ref["states"]
        tips = self.fk.fingertip_positions(s[..., st.WP], s[..., st.WQ], s[..., st.Q])
        rtips = self.fk.fingertip_positions(r[..., st.WP], r[..., st.WQ], r[..., st.Q])
        local = apply(
            conj(s[..., st.OQ])[..., None, :].expand(*tips.shape[:-1], 4),
            tips - s[..., None, st.OP],
        )
        rlocal = apply(
            conj(r[..., st.OQ])[..., None, :].expand(*tips.shape[:-1], 4),
            rtips - r[..., None, st.OP],
        )
        hand_pos = torch.exp(-((s[..., st.WP] - r[..., st.WP]) / 0.06).square().sum(-1))
        hand_rot = torch.exp(-(log(mul(conj(r[..., st.WQ]), s[..., st.WQ])) / 0.6).square().sum(-1))
        joint = torch.exp(-((s[..., st.Q] - r[..., st.Q]) / 0.5).square().mean(-1))
        # Cap tracking pressure from impossible IK; object/task terms dominate later.
        relative = torch.exp(-((local - rlocal) / 0.04).square().sum(-1)).mean(-1)
        contact = ref["contacts"]
        d = ((local - ref["anchors"]) / 0.025).square().sum(-1)
        grasp = (torch.exp(-d) * contact).sum(-1) / contact.sum(-1).clamp_min(1)
        if contact_support is not None:
            grasp = grasp * contact_support[..., 0] * contact_support[..., 1:].max(-1).values
        obj_pos = torch.exp(-((s[..., st.OP] - r[..., st.OP]) / 0.04).square().sum(-1))
        obj_rot = torch.exp(-(log(mul(conj(r[..., st.OQ]), s[..., st.OQ])) / 0.4).square().sum(-1))
        # Push: position; grasp: opposed contact anchors; manipulate: position + orientation.
        phase = ref["phase"]
        object_task = (
            phase[..., 1] * (2 * obj_pos + 0.25 * obj_rot)
            + phase[..., 2] * (0.75 * obj_pos + 0.25 * obj_rot + 1.5 * grasp)
            + phase[..., 3] * (1.5 * obj_pos + 0.75 * obj_rot + 0.75 * grasp)
        )
        if ablation == "hand_only":
            object_task = object_task * 0
        elif ablation == "no_contact":
            object_task = object_task - (1.5 * phase[..., 2] + 0.75 * phase[..., 3]) * grasp
        smooth = (
            (action - (s[..., st.PA] if previous_action is None else previous_action))
            .square()
            .mean(-1)
        )
        limits = torch.relu(s[..., st.Q] - 1.7).square().mean(-1) + torch.relu(
            -s[..., st.Q] - 0.05
        ).square().mean(-1)
        # Arm-mounted hand: proxy for capped PD effort, including resistance during contact.
        p, q = s[..., st.TP], s[..., st.TQ]
        effort = ((p - s[..., st.WP]) / 0.05).square().mean(-1) + (
            log(mul(conj(s[..., st.WQ]), q)) / 0.5
        ).square().mean(-1)
        reward = (
            0.25 * hand_pos
            + 0.15 * hand_rot
            + 0.2 * joint
            + 0.4 * relative
            + object_weight * object_task
            - 0.02 * smooth
            - 0.02 * effort
            - 0.1 * limits
        )
        return reward, dict(
            hand_pos=hand_pos,
            hand_rot=hand_rot,
            joint=joint,
            relative=relative,
            grasp=grasp,
            object_pos=obj_pos,
            object_rot=obj_rot,
            reward=reward,
        )


def failure(s, ref):
    """Loose physical/task bounds tolerate imperfect hand imitation."""
    bad = ~torch.isfinite(s).all(-1)
    far = (s[..., st.OP] - ref["states"][..., st.OP]).norm(dim=-1) > 0.35
    escaped = (s[..., st.WP].abs().max(-1).values > 2) | (s[..., st.OP][..., 2] < -0.05)
    return bad | far | escaped
