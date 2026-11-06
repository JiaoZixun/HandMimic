"""Contact-intent potential differences and physically gated A/G/C rewards."""

import torch
from .models import state as st
from .interaction import InteractionGeometry, smoothstep, stage_weights
from .rotations import apply, conj, log, mul


def physical_grasp_terms(info):
    """Zero-baseline load, unloading, lift and stability proxies; palm cannot oppose thumb."""
    weight = info["weight"].clamp_min(0.01)
    load = info["normal_load"].clamp_min(0)
    thumb = (load[..., 0] / weight).clamp(0, 1)
    finger = (load[..., 1:5].amax(-1) / weight).clamp(0, 1)
    opposed = 2 * thumb * finger / (thumb + finger + 1e-6)
    unload = smoothstep((1 - load[..., 6] / weight - 0.12) / 0.5)
    upward = info["impulse"][..., :6, 2].sum(-1) / (weight * info.get("dt", 0.02))
    hand_support = smoothstep((upward - 0.25) / 0.5)
    lift = smoothstep((info["clearance"] - 0.006) / 0.012)
    active = load[..., :6] / (load[..., :6] + 0.02 * weight[..., None])
    slip = (info["slip"][..., :6] * active).sum(-1) / active.sum(-1).clamp_min(0.01)
    low_slip = torch.exp(-((slip / 0.06).square()))
    return dict(opposed=opposed, unload=unload, lift=lift,
                hand_support=hand_support, slip=slip, low_slip=low_slip)


class Rewards:
    def __init__(self):
        self.geometry = InteractionGeometry()

    def region_potential(self, s, ref, geometry):
        points = self.geometry.candidates(s)
        local = apply(
            conj(s[..., st.OQ])[..., None, :].expand(*points.shape[:-1], 4),
            points - s[..., None, st.OP],
        )
        indices = torch.tensor([[i, i + 5, i + 10] for i in range(5)], device=s.device)
        probes = local[..., indices, :]
        anchor = ref["intent_anchor"]
        radius = ref["intent_radius"].clamp(0.006, 0.025)
        patch = ref.get("intent_patch", anchor[..., None, :])
        patch_distance = (probes[..., :, :, None, :] - patch[..., :, None, :, :]).norm(dim=-1)
        distances = patch_distance.amin(-1)
        proximity = torch.softmax(-distances / 0.006, -1)
        distance = (proximity * distances).sum(-1).sub(radius).clamp_min(0)
        confidence = ref["intent_confidence"].clamp(0, 1)
        # Broad geometry gradients initiate approach; 8 mm sharpens the final patch.
        score = 0.3 * torch.exp(-((distance / 0.035).square()))
        score += 0.7 * torch.exp(-((distance / 0.008).square()))
        individual = (score * confidence).sum(-1) / confidence.sum(-1).clamp_min(1)
        paired = torch.minimum(score[..., 0] * confidence[..., 0],
                               (score[..., 1:5] * confidence[..., 1:5]).amax(-1))
        phi = 0.65 * individual + 0.35 * paired
        return phi, distance, probes, confidence

    def __call__(self, s, action, ref, task, geometry, info,
                 previous_action=None, anchor=None, trust=None, before=None,
                 previous_info=None):
        before = s if before is None else before
        r = ref["states"]
        weights = stage_weights(task)
        anchor = anchor or (s[..., st.OP], s[..., st.OQ])
        enclosure, distance, _, _ = self.geometry.enclosure(s, anchor[0], anchor[1], geometry)
        previous_enclosure, *_ = self.geometry.enclosure(before, anchor[0], anchor[1], geometry)
        hp = torch.exp(-((s[..., st.WP] - r[..., st.WP]) / 0.08).square().sum(-1))
        old_hp = torch.exp(-((before[..., st.WP] - r[..., st.WP]) / 0.08).square().sum(-1))
        hr = torch.exp(-((log(mul(conj(r[..., st.WQ]), s[..., st.WQ])) / 0.8).square().sum(-1)))
        finger_open = torch.exp(
            -(s[..., st.Q][..., st.DRIVES.to(s.device)] / 0.5).square().mean(-1)
        )
        fixed = torch.cat((s[..., :37], anchor[0], anchor[1], s[..., 44:]), -1)
        old_fixed = torch.cat((before[..., :37], anchor[0], anchor[1], before[..., 44:]), -1)
        phi, patch_distance, probes, confidence = self.region_potential(fixed, ref, geometry)
        old_phi, _, old_probes, _ = self.region_potential(old_fixed, ref, geometry)
        # The target patch is fixed throughout G; stationary geometry earns no progress.
        region_progress = (task[..., 9] * (phi - old_phi)).clamp(-0.2, 0.2)
        normals = ref["intent_normal"]
        approach = ((probes[..., 0, :] - old_probes[..., 0, :]) * -normals).sum(-1)
        approach_progress = (
            (approach / 0.01).clamp(-1, 1) * confidence
        ).sum(-1) / confidence.sum(-1).clamp_min(1)
        joints = s[..., st.Q][..., st.DRIVES.to(s.device)][..., 1:]
        old_joints = before[..., st.Q][..., st.DRIVES.to(s.device)][..., 1:]
        upper = s.new_tensor([0.5997, 1.47, 1.47, 1.47, 1.47])
        close_progress = ((joints - old_joints) / upper).mean(-1).clamp(-0.2, 0.2)
        near_patch = smoothstep(phi / 0.15)
        physical = physical_grasp_terms(info)
        previous = physical_grasp_terms(previous_info) if previous_info is not None else {
            k: torch.zeros_like(v) for k, v in physical.items()
        }
        opposed = physical["opposed"]
        contact_gain = 0.25 * (opposed - previous["opposed"])
        unload_gain = 0.20 * opposed * (physical["unload"] - previous["unload"])
        lift_gain = 0.20 * opposed * physical["unload"] * (
            physical["lift"] - previous["lift"]
        )
        stable = 0.20 * opposed * physical["unload"] * physical["hand_support"] * physical["low_slip"]
        t = s.new_ones(3) if trust is None else trust
        a = 0.20 * (hp - old_hp) * ref["approach_confidence"]
        a += 0.10 * (enclosure - previous_enclosure) + 0.03 * hr + 0.02 * finger_open
        g = region_progress + 0.05 * near_patch * approach_progress
        g += 0.05 * near_patch * close_progress
        g += t[1] * (contact_gain + unload_gain + lift_gain + stable)
        op = torch.exp(-((s[..., st.OP] - r[..., st.OP]) / 0.05).square().sum(-1))
        oq = torch.exp(-((log(mul(conj(r[..., st.OQ]), s[..., st.OQ])) / 0.45).square().sum(-1)))
        ov = torch.exp(-((s[..., st.OV] - r[..., st.OV]) / 0.25).square().sum(-1))
        carry = t[2] * opposed * (0.55 * op + 0.2 * oq + 0.1 * ov +
                                   0.1 * physical["low_slip"] + 0.05 * physical["lift"])
        stages = torch.stack((a, g, carry), -1)
        objective = (weights * stages).sum(-1)
        smooth = (action - (s[..., st.PA] if previous_action is None else previous_action)).square().mean(-1)
        peak = info.get("peak_load", info["normal_load"])[..., :6].amax(-1)
        impact = torch.relu(peak / info["weight"].clamp_min(0.01) - 2.0).square()
        penetration = info["penetration"].clamp_min(0)
        roll = (1 - weights[..., 2]) * torch.relu(s[..., st.OV].norm(dim=-1) - 0.15).square()
        drift = (1 - weights[..., 2]) * torch.relu((s[..., st.OP] - task[..., 5:8]).norm(dim=-1) - 0.1).square()
        approach_speed = (1 - weights[..., 2]) * torch.relu(
            (s[..., st.WV] - s[..., st.OV]).norm(dim=-1) - 0.2
        ).square()
        penalty = (0.015 * smooth + 0.02 * impact + 0.4 * penetration +
                   0.3 * roll + 2 * drift + 0.03 * approach_speed)
        penalty += 0.005 * weights[..., 1] * task[..., 3] / 500
        if "normal_speed" in info:
            penalty += 0.1 * weights[..., 1] * torch.relu(
                info["normal_speed"][..., :6].amax(-1) - 0.12
            ).square()
        penalty += 0.01 * info.get("hand_table", s.new_zeros(s.shape[:-1])) / info["weight"].clamp_min(0.01)
        reward = torch.where(torch.isfinite(s).all(-1), objective - penalty,
                             s.new_full(s.shape[:-1], -5.0))
        return reward, dict(
            approach=hp, enclosure=enclosure, enclosure_distance=distance,
            opposed=info["opposed"], opposed_geometry=phi,
            hand_load=info["normal_load"][..., :6].sum(-1),
            table_unload=physical["unload"], lift=physical["lift"],
            slip=physical["slip"], carry=carry, object_pos=op, object_rot=oq,
            impact=impact, drift=drift, reward=reward,
            patch_distance=patch_distance.mean(-1), region_progress=region_progress,
            contact_gain=contact_gain, unload_gain=unload_gain,
            lift_gain=lift_gain, stable_gain=stable,
            loss_A=-weights[..., 0] * a, loss_G=-weights[..., 1] * g,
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
