"""One joint WM: learned hand response, constrained local contact, COM rigid integration."""

import torch
from torch import nn
from torch.nn import functional as F
from . import state as st
from ..interaction import InteractionGeometry, compact_gate


def mlp(inp, out, hidden=512, layers=3):
    modules = []
    for i in range(layers):
        modules.extend((nn.Linear(inp if i == 0 else hidden, hidden), nn.SiLU()))
    modules.append(nn.Linear(hidden, out))
    return nn.Sequential(*modules)


class WorldModel(nn.Module):
    def __init__(
        self,
        hidden=512,
        dt=0.02,
        variant="contact_rigid",
        substeps=10,
        projected_friction=False,
        smooth_actions=False,
        conditioning_dim=0,
    ):
        super().__init__()
        self.dt = dt
        self.variant = variant
        self.substeps = substeps
        self.projected_friction = projected_friction
        self.smooth_actions = smooth_actions
        self.conditioning_dim = conditioning_dim
        channels = 5 if projected_friction else 4
        self.contact_channels = channels
        self.shape_encoder = mlp(st.GEOMETRY_DIM, 64, 128, 2)
        self.hand = mlp(
            st.FEATURE_DIM + st.ACTION_DIM + 13 + st.CONTEXT_DIM + 64 + conditioning_dim, st.HAND_DELTA_DIM, hidden
        )
        self.contact = mlp(
            st.FEATURE_DIM + st.ACTION_DIM + 13 + st.CONTEXT_DIM + 64 + 112 + conditioning_dim, channels * 6, hidden, 2
        )
        self.table = mlp(13 + st.CONTEXT_DIM + 64 + conditioning_dim, 4, 128, 2)
        self.failure = mlp(st.FEATURE_DIM + 64, 1, 64, 2)
        self.hand_correction = mlp(6 * 7, st.HAND_DELTA_DIM, 128, 2)
        for head in (self.hand, self.hand_correction):
            nn.init.normal_(head[-1].weight, std=1e-4)
            nn.init.zeros_(head[-1].bias)
        nn.init.normal_(self.contact[-1].weight, std=1e-4)
        nn.init.zeros_(self.contact[-1].bias)
        with torch.no_grad():
            self.contact[-1].bias.reshape(6, channels)[:, 0] = -4.0
            self.contact[-1].bias.reshape(6, channels)[:, -1] = -2.0
        nn.init.zeros_(self.table[-1].weight)
        nn.init.zeros_(self.table[-1].bias)
        with torch.no_grad():
            self.table[-1].bias[0] = 0.54
        nn.init.zeros_(self.failure[-1].weight)
        nn.init.constant_(self.failure[-1].bias, -3.0)
        self.interaction = InteractionGeometry()
        if variant == "joint_mlp":
            self.residual = mlp(
                st.FEATURE_DIM + st.ACTION_DIM + st.CONTEXT_DIM + 64, st.DELTA_DIM, hidden
            )
            nn.init.normal_(self.residual[-1].weight, std=1e-4)
            nn.init.zeros_(self.residual[-1].bias)
        elif variant != "contact_rigid":
            raise ValueError(f"unknown WM variant: {variant}")

    def contact_effect(self, s, hand, action, context, geometry, targets, conditioning=None):
        conditioning = (
            s.new_zeros(*s.shape[:-1], self.conditioning_dim)
            if conditioning is None else conditioning
        )
        local = self.interaction.local(hand, geometry)
        cp, cv, omega = st.com_state(s, context)
        point_velocity = (local["points"] - self.interaction.candidates(s)) / self.dt
        object_velocity = cv[..., None, :] + torch.linalg.cross(
            omega[..., None, :].expand_as(local["position"]), local["position"] - cp[..., None, :]
        )
        relative = point_velocity - object_velocity
        local_features = torch.cat(
            (local["gap"][..., None], local["normal"], relative), -1
        ).flatten(-2)
        x = torch.cat(
            (
                st.features(s),
                action,
                targets,
                context,
                self.shape_encoder(geometry),
                local_features,
                conditioning,
            ),
            -1,
        )
        from ..rotations import rot6d

        table_input = torch.cat(
            (
                s[..., st.OP][..., 2:3],
                rot6d(s[..., st.OQ]),
                s[..., st.OV],
                s[..., st.OW],
                context,
                self.shape_encoder(geometry),
                conditioning,
            ),
            -1,
        )
        hand_raw = self.contact(x).reshape(*s.shape[:-1], 6, self.contact_channels)
        table_raw = self.table(table_input)
        gate = local["gate"]
        normal = local["normal"]
        mu = context[..., 13].clamp(0.05, 2.0)
        weight = context[..., 0] * 9.81
        forces = []
        loads = []
        angular = []
        slips = []
        probabilities = []
        normal_speeds = []
        for group in range(6):
            mask = [group, group + 5, group + 10] if group < 5 else [15]
            lg = hand_raw[..., group, :]
            # Candidate normalization prevents more probes implying more force.
            amplitude = (
                F.softplus(lg[..., 0])[..., None] * weight[..., None] * gate[..., mask] / len(mask)
            )
            n = normal[..., mask, :]
            if self.projected_friction:
                vector = lg[..., None, 1:4].expand_as(n)
                tangent = vector - (vector * n).sum(-1, keepdim=True) * n
                tangent = tangent / torch.sqrt(1 + tangent.square().sum(-1, keepdim=True))
            else:
                axis = n.new_tensor([0.0, 0.0, 1.0]).expand_as(n)
                axis = torch.where((n[..., 2:3].abs() > 0.9), n.new_tensor([1.0, 0.0, 0.0]), axis)
                t1 = F.normalize(torch.linalg.cross(n, axis), dim=-1, eps=1e-6)
                t2 = torch.linalg.cross(n, t1)
                coeff = lg[..., 1:3] / torch.sqrt(1 + lg[..., 1:3].square().sum(-1, keepdim=True))
                tangent = coeff[..., None, 0:1] * t1 + coeff[..., None, 1:2] * t2
            # Learned bounded static friction can support weight at zero slip.
            force = amplitude[..., None] * (n + mu[..., None, None] * tangent)
            forces.append(force.sum(-2))
            loads.append(amplitude.sum(-1))
            angular.append(
                torch.linalg.cross(
                    local["position"][..., mask, :] - cp[..., None, :], force * self.dt, dim=-1
                ).sum(-2)
            )
            rel = relative[..., mask, :]
            normal_speeds.append(
                (F.softplus((rel * n).sum(-1) * 20) / 20 * gate[..., mask]).mean(-1)
            )
            vt = rel - (rel * n).sum(-1, keepdim=True) * n
            slips.append(
                (vt.norm(dim=-1) * gate[..., mask]).sum(-1)
                / gate[..., mask].sum(-1).clamp_min(1e-6)
            )
            group_gate = 1 - (1 - gate[..., mask]).prod(-1)
            probabilities.append(torch.sigmoid(lg[..., -1]) * group_gate)
        from ..rotations import apply

        world = apply(
            s[..., st.OQ][..., None, :].expand(*geometry.shape[:-1], 64, 4),
            geometry.reshape(*geometry.shape[:-1], 64, 6)[..., :3],
        )
        # A temperature-weighted lower envelope keeps gradients distributed among
        # nearby support vertices. Geometry includes exact axis extrema.
        z = world[..., 2]
        lower = (torch.softmax(-z / 0.001, -1) * z).sum(-1)
        clearance = s[..., st.OP][..., 2] + lower - context[..., 18]
        table_gate = compact_gate(clearance, 0.012)
        table_load = F.softplus(table_raw[..., 0]) * weight * table_gate
        coeff = table_raw[..., 1:3] / torch.sqrt(
            1 + table_raw[..., 1:3].square().sum(-1, keepdim=True)
        )
        tf = table_load[..., None] * torch.cat(
            (context[..., 14:15] * coeff, torch.ones_like(table_load[..., None])), -1
        )
        lowest = (torch.softmax(-z / 0.001, -1)[..., None] * world).sum(-2) + s[..., st.OP]
        angular.append(torch.linalg.cross(lowest - cp, tf * self.dt))
        forces.append(tf)
        loads.append(table_load)
        probabilities.append(torch.sigmoid(table_raw[..., 3]) * table_gate)
        slips.append(cv[..., :2].norm(dim=-1))
        impulse = torch.stack(forces, -2) * self.dt
        angular = torch.stack(angular, -2)
        load = torch.stack(loads, -1)
        probability = torch.stack(probabilities, -1)
        opposed = probability[..., 0] * (1 - (1 - probability[..., 1:5]).prod(-1))
        return dict(
            normal_load=load,
            contacts=probability,
            impulse=impulse,
            angular_impulse=angular,
            opposed=opposed,
            slip=torch.stack(slips, -1),
            normal_speed=torch.stack(normal_speeds + [s.new_zeros(s.shape[:-1])], -1),
            clearance=clearance,
            gate=gate,
            weight=weight,
            penetration=(F.softplus(-local["gap"] / 0.002) * gate).mean(-1) * 0.002,
            hand_table=F.softplus((context[..., 18, None] - local["points"][..., 2]) / 0.002).mean(
                -1
            )
            * 0.8,
            dt=self.dt,
        )

    def enable_compile(self, mode="default", backend="inductor"):
        device = next(self.parameters()).device
        probe = st.initial_state(1, device)
        self.interaction.fk.link_poses(probe[:, st.WP], probe[:, st.WQ], probe[:, st.Q])
        self._step_fn = torch.compile(
            self._step, mode=None if mode == "default" else mode, backend=backend, dynamic=False
        )

    def step(self, s, action, context, geometry, return_info=False, targets=None, conditioning=None):
        function = getattr(self, "_step_fn", self._step)
        return function(s, action, context, geometry, return_info, targets, conditioning)

    def _step(self, s, action, context, geometry, return_info=False, targets=None, conditioning=None):
        targets = (
            st.targets_tensor(s, action, smooth=self.smooth_actions) if targets is None else targets
        )
        conditioning = (
            s.new_zeros(*s.shape[:-1], self.conditioning_dim)
            if conditioning is None else conditioning
        )
        x = torch.cat(
            (st.features(s), action, targets, context, self.shape_encoder(geometry), conditioning), -1
        )
        # Stable actuator-response prior supplies a cold-start hand gradient.
        # Residuals and contact correction are fitted to real simulator transitions.
        from ..rotations import exp, normalize, mul, conj, log
        from ..robot import JOINT_NAMES

        rate = self.dt / (0.08 + self.dt)
        wp = s[..., st.WP] + rate * (targets[..., :3] - s[..., st.WP])
        dr = rate * log(mul(conj(s[..., st.WQ]), targets[..., 3:7]))
        wq = normalize(mul(s[..., st.WQ], exp(dr)))
        expanded = self.interaction.fk.expand(targets[..., 7:13])
        jq = torch.stack([expanded[j] for j in JOINT_NAMES], -1)
        joints = s[..., st.Q] + rate * (jq - s[..., st.Q])
        prior = torch.cat(
            (
                wp,
                wq,
                joints,
                (wp - s[..., st.WP]) / self.dt,
                dr / self.dt,
                (joints - s[..., st.Q]) / self.dt,
                s[..., 37:],
            ),
            -1,
        )
        hand = st.integrate_hand(prior, self.hand(x), action, 0.0, targets)
        info = self.contact_effect(s, hand, action, context, geometry, targets, conditioning)
        # The same local interactions also correct contact-constrained hand motion.
        scale = (context[..., 0] * 9.81 * self.dt).clamp_min(1e-6)
        feedback = torch.cat(
            (
                info["normal_load"][..., :6, None] / (scale[..., None, None] / self.dt),
                info["impulse"][..., :6, :] / scale[..., None, None],
                info["angular_impulse"][..., :6, :] / (scale[..., None, None] * 0.05),
            ),
            -1,
        )
        hand = st.integrate_hand(
            hand, self.hand_correction(feedback.flatten(-2)), action, 0.0, targets
        )
        op, oq, ov, ow = st.rigid_object(
            s,
            context,
            info["impulse"].sum(-2),
            info["angular_impulse"].sum(-2),
            self.dt,
            0.5 + 0.5 / self.substeps,
        )
        nxt = torch.cat((hand[..., :37], op, oq, ov, ow, hand[..., 50:]), -1)
        if self.variant == "joint_mlp":
            baseline = torch.cat(
                (st.features(s), action, context, self.shape_encoder(geometry)), -1
            )
            nxt = st.integrate(s, self.residual(baseline), action, self.dt)
            nxt = st.with_targets(nxt, action, targets)
        return (nxt, info) if return_info else nxt

    def failure_logits(self, s, geometry, goal=None):
        if goal is None:
            goal = s.new_zeros(*s.shape[:-1], 8)
        return self.failure(torch.cat((st.features(s), self.shape_encoder(geometry)), -1)).squeeze(
            -1
        )

    def window_loss(
        self,
        states,
        actions,
        context,
        geometry,
        failures,
        contacts=None,
        failure_goals=None,
        loads=None,
        impulses=None,
        angular_impulses=None,
        opposed=None,
        targets=None,
        slips=None,
        return_final=False,
    ):
        s = states[0]
        errors = []
        hand_errors = []
        object_errors = []
        contact_losses = []
        for i, a in enumerate(actions):
            nxt, info = self.step(
                s, a, context, geometry, True, targets=targets[i] if targets is not None else None
            )
            e = st.error(nxt, states[i + 1]).square()
            he, oe = e[..., :36].mean(-1), e[..., 36:].mean(-1)
            hand_errors.append(he)
            object_errors.append(oe)
            errors.append(0.5 * (he + oe))
            if loads is not None:
                scale = (context[..., 0:1] * 9.81).clamp_min(1e-4)
                pred = info["normal_load"] / scale
                target = loads[i] / scale
                contact_losses.append(F.smooth_l1_loss(torch.log1p(pred), torch.log1p(target)))
                if impulses is not None:
                    ip = info["impulse"] / (scale[..., None] * self.dt)
                    contact_losses.append(
                        0.25 * F.smooth_l1_loss(ip, impulses[i] / (scale[..., None] * self.dt))
                    )
            if contacts is not None:
                probability = info["contacts"].clamp(1e-5, 1 - 1e-5)
                label = contacts[i].float()
                balance = 1 + 3 * label
                contact_losses.append(
                    (balance * F.binary_cross_entropy(probability, label, reduction="none")).mean()
                )
            if angular_impulses is not None:
                scale = (context[..., 0] * 9.81 * self.dt * 0.05).clamp_min(1e-6)
                contact_losses.append(
                    0.25
                    * F.smooth_l1_loss(
                        info["angular_impulse"] / scale[..., None, None],
                        angular_impulses[i] / scale[..., None, None],
                    )
                )
            if opposed is not None:
                contact_losses.append(F.mse_loss(info["opposed"], opposed[i]))
            if slips is not None and contacts is not None:
                contact_losses.append(
                    0.1 * ((info["slip"] - slips[i]).square() * contacts[i]).mean()
                )
            s = nxt
        err = torch.stack(errors)
        failure_loss = F.binary_cross_entropy_with_logits(
            self.failure_logits(
                states[1:], geometry[None].expand(len(actions), -1, -1), failure_goals
            ),
            failures.float(),
        )
        contact_loss = torch.stack(contact_losses).mean() if contact_losses else err.new_zeros(())
        loss = err.mean() + 0.1 * failure_loss + 0.2 * contact_loss
        metrics = dict(
            wm_loss=loss.detach(),
            wm_1step=err[0].mean().detach(),
            wm_kstep=err[-1].mean().detach(),
            wm_hand_kstep=torch.stack(hand_errors)[-1].mean().detach(),
            wm_object_kstep=torch.stack(object_errors)[-1].mean().detach(),
            contact_loss=contact_loss.detach(),
            failure_loss=failure_loss.detach(),
        )
        if return_final:
            return loss, metrics, (s, info)
        return loss, metrics
