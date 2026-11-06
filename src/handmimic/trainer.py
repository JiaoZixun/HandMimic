"""Online simulator replay + one contact-structured WM + continuous-task BPTT."""

from contextlib import contextmanager
from pathlib import Path
import json
import os
import random
import time
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from .data.library import MotionLibrary, future_goals, reference_action
from .envs.physics import HandObjectEnv
from .models import WorldModel, Actor, Critic, state as st
from .replay import BatchedReplay, ValidationReplay
from .rewards import Rewards, failure
from .interaction import (
    TASK_DIM,
    N,
    B,
    ELAPSED,
    MODE,
    initial_task,
    update_task,
    policy_features,
    InteractionGeometry,
)
from .starts import SnapshotBank, bearing_certificate
from .schema import CHECKPOINT_VERSION, metadata, check_checkpoint


@contextmanager
def frozen(*modules):
    params = [p for m in modules for p in m.parameters()]
    flags = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, flag in zip(params, flags):
            p.requires_grad_(flag)


def policy_action(actor, s, history, goal, geometry, ref, scale=1.0, task=None):
    """Independent finger targets; trusted wrist feedforward fades BEFORE contact."""
    learned = actor(history, goal, geometry)
    near = task[..., N] if task is not None else 1 - ref["stage"][..., 0]
    trust = ref["approach_confidence"] * (1 - near).square() * ref["stage"][..., 0]
    wrist = torch.tanh(
        torch.atanh(learned[..., :6].clamp(-0.99999, 0.99999))
        + trust[..., None] * torch.tanh(reference_action(s, ref))
    )
    approach = ref["stage"][..., 0:1]
    grasp_fingers = torch.tanh(torch.atanh(learned[..., 6:].clamp(-0.99999, 0.99999)) - 0.25)
    fingers = approach * (-0.95 + 0.04 * learned[..., 6:]) + (1 - approach) * grasp_fingers
    return torch.cat((wrist, fingers), -1)


class Runner:
    def __init__(self, cfg, lib, oid, n):
        self.cfg, self.lib, self.oid = cfg, lib, oid
        root = Path(cfg.paths.cache) / "objects" / str(oid)
        self.env = HandObjectEnv(
            root / "scene.xml", n, cfg.backend, cfg.device, cfg.dt, cfg.substeps
        )
        self.geometry = torch.tensor(
            np.concatenate(
                (np.load(root / "points.npy"), np.load(root / "normals.npy")), -1
            ).reshape(-1),
            device=cfg.device,
        ).expand(n, -1)
        self.context = self.env.context
        self.ids = torch.zeros(n, device=cfg.device, dtype=torch.long)
        self.frames = torch.zeros_like(self.ids)
        self.task = torch.zeros(n, TASK_DIM, device=cfg.device)
        self.history = torch.zeros(n, cfg.history, st.FEATURE_DIM + TASK_DIM, device=cfg.device)
        self.returns = torch.zeros(n, device=cfg.device)
        self.elapsed = torch.zeros(n, device=cfg.device)
        self.certified_steps = torch.zeros_like(self.ids)
        self.probe_type = torch.zeros_like(self.ids)
        self.probe_age = torch.zeros_like(self.ids)
        self.probing = torch.zeros(n, device=cfg.device, dtype=torch.bool)
        self.last_info = dict(
            normal_load=torch.zeros(n, 7, device=cfg.device),
            impulse=torch.zeros(n, 7, 3, device=cfg.device),
            slip=torch.zeros(n, 7, device=cfg.device),
            clearance=torch.zeros(n, device=cfg.device),
            weight=self.context[:, 0] * 9.81,
            dt=cfg.dt,
        )
        self.reset_banks = {}
        self.near_bank_indices = {}
        self.snapshots = SnapshotBank(cfg.snapshot_capacity)
        self.geo = InteractionGeometry()
        self.replay_ids = None
        self.validation_snapshots = {}
        self.curriculum = 0.0
        self.reset(torch.arange(n, device=cfg.device))

    def reset_bank(self, clip):
        if clip in self.reset_banks:
            return self.reset_banks[clip]
        c = self.lib.clips[clip]
        end = c["approach_end"]
        frames = torch.linspace(0, end, min(end + 1, 48), device=self.env.device).long().unique()
        states = c["approach_states"][frames].clone()
        enclosure, *_ = self.geo.enclosure(
            states, geometry=self.geometry[:1].expand(len(states), -1)
        )
        near = (enclosure > 0.6).nonzero().flatten()
        if not len(near):
            raise ValueError("reference has no feasible palm-near G start")
        self.near_bank_indices[clip] = near
        # The derived reference has a resting object and collision-checked open hand.
        for x in states:
            if self.env.reset_clearance(x, hand_only=True) < -0.0005:
                raise ValueError("v2 pregrasp reset is penetrating; prepare references again")
        self.reset_banks[clip] = (frames, states)
        return frames, states

    def reset(self, ids, start_frame=None, clip_ids=None):
        if not len(ids):
            return
        clips = self.lib.sample(len(ids), self.oid) if clip_ids is None else clip_ids
        frames = torch.empty_like(ids)
        states = torch.empty(len(ids), st.STATE_DIM, device=ids.device)
        for clip in clips.unique().tolist():
            mask = clips == clip
            bf, bs = self.reset_bank(clip)
            if start_frame is not None:
                match = (bf == start_frame).nonzero().flatten()
                if not len(match):
                    raise ValueError("requested static start absent from bank")
                choice = match[0].expand(int(mask.sum()))
            else:
                near_ratio = 0.40 - 0.25 * self.curriculum
                table_ratio = 0.30 + 0.40 * self.curriculum
                draw = torch.rand(int(mask.sum()), device=ids.device)
                choice = torch.randint(len(bf), (len(draw),), device=ids.device)
                near = self.near_bank_indices[clip]
                near_choice = near[torch.randint(len(near), (len(draw),), device=ids.device)]
                choice = torch.where(draw < near_ratio, near_choice, choice)
                choice = torch.where((draw >= near_ratio) & (draw < near_ratio + table_ratio),
                                     torch.zeros_like(choice), choice)
            frames[mask], states[mask] = bf[choice], bs[choice]
        self.env.reset(states, ids)
        self.ids[ids], self.frames[ids] = clips, frames
        current = self.env.state()[ids]
        memory = initial_task(current, self.lib.grasp_frames[clips])
        memory[:, ELAPSED] = frames.float()
        near, *_ = self.geo.enclosure(current, geometry=self.geometry[ids])
        memory[:, N] = near
        memory[:, MODE] = (near > 0.6).float()
        self.task[ids] = memory
        self.history[ids] = policy_features(current, memory)[:, None].expand(
            -1, self.cfg.history, -1
        )
        self.returns[ids] = 0
        self.elapsed[ids] = 0
        self.certified_steps[ids] = 0
        self.probe_age[ids] = 0
        self.probe_type[ids] = torch.randint(16, (len(ids),), device=ids.device)
        self.probing[ids] = False
        self.last_info["normal_load"][ids] = 0
        self.last_info["normal_load"][ids, 6] = self.last_info["weight"][ids]
        self.last_info["impulse"][ids] = 0
        self.last_info["slip"][ids] = 0
        self.last_info["clearance"][ids] = 0
        if start_frame is None and self.cfg.dynamic_starts:
            draw = torch.rand(len(ids), device=ids.device)
            draw = torch.where(frames == 0, torch.ones_like(draw), draw)
            for stage, mask in ((1, draw < 0.1), (2, (draw >= 0.1) & (draw < 0.15))):
                if stage == 2 and not self.cfg.carry_starts:
                    continue
                selected = ids[mask]
                saved = self.snapshots.sample(len(selected), stage)
                if saved is None or not len(selected):
                    continue
                self.env.restore(saved, selected)
                self.ids[selected], self.frames[selected] = saved["clip"], saved["frame"]
                self.task[selected], self.history[selected] = saved["task"], saved["history"]
                self.probe_type[selected] = 0

    def advance(self, nxt, info):
        self.task = update_task(
            nxt,
            self.task,
            info,
            self.geometry,
            self.lib.grasp_frames[self.ids],
            self.lib.lengths[self.ids] - 1,
            self.cfg.dt,
            self.geo,
            self.cfg.certify_steps,
            self.cfg.lift_clearance,
            self.cfg.max_slip,
        )
        self.frames += 1
        self.elapsed += 1
        self.history = torch.cat((self.history[:, 1:], policy_features(nxt, self.task)[:, None]), 1)

    def timeout(self):
        # Finite budget includes delay/regrasp and a REAL 2 s terminal hold suffix.
        limit = (
            self.lib.approach_lengths[self.ids].maximum(self.lib.lengths[self.ids]) * self.cfg.dt
            + self.cfg.grasp_timeout
            + self.cfg.hold_seconds
        ) / self.cfg.dt
        return self.task[:, ELAPSED] >= limit

    def probe_action(self, action):
        """Execute short structured finger/lift probes in real physics only."""
        kind = self.probe_type
        active = (kind > 0) & (kind < 5) & (self.task[:, MODE] == 1) & (self.probe_age < 16)
        self.probing = active
        if not bool(active.any()):
            return action
        age = self.probe_age.float()
        base = (-0.65 + 0.09 * age).clamp(-0.65, 0.72)
        stagger = torch.stack([base, base - 0.25, base - 0.45,
                               base - 0.65, base - 0.85, base - 1.05], -1).clamp(-1, 0.75)
        thumb_first = torch.stack([base * 0 - 0.3, base + 0.25,
                                   base - 0.4, base - 0.4, base - 0.4, base - 0.4], -1).clamp(-1, 0.75)
        all_close = base[:, None].expand(-1, 6)
        fingers = torch.where((kind == 2)[:, None], stagger, all_close)
        fingers = torch.where((kind == 3)[:, None], thumb_first, fingers)
        fingers = torch.where((kind == 4)[:, None],
                              torch.maximum(action[:, 6:], base[:, None] * 0.5), fingers)
        out = torch.cat((action[:, :6], fingers), -1)
        loaded = (self.last_info["normal_load"][:, 0] > 0.02 * self.last_info["weight"]) & (
            self.last_info["normal_load"][:, 1:5].amax(-1) > 0.02 * self.last_info["weight"]
        )
        wrist = torch.cat((out[:, :2], torch.where((kind == 4) & loaded,
                                                  out[:, 2].new_full(out[:, 2].shape, 0.6), out[:, 2])[:, None],
                           out[:, 3:]), -1)
        self.probe_age += active.long()
        return torch.where(active[:, None], wrist, action)

    @torch.no_grad()
    def collect(self, actor, reward, replay, validation, iteration):
        self.curriculum = min(1.0, iteration / max(1, self.cfg.iterations - 1))
        logs = []
        for _ in range(self.cfg.collect_steps):
            s = self.env.state()
            m = self.task.clone()
            goal = future_goals(self.lib, s, self.ids, m, self.cfg.future_frames)
            ref = self.lib.reference(self.ids, m, 1)
            a = policy_action(actor, s, self.history, goal, self.geometry, ref, task=m)
            a = torch.tanh(
                torch.atanh(a.clamp(-0.99999, 0.99999)) + self.cfg.noise * torch.randn_like(a)
            )
            a = self.probe_action(a)
            nxt, info = self.env.step(a)
            info["dt"] = self.cfg.dt
            info["probe_type"] = torch.where(self.probing, self.probe_type,
                                               torch.zeros_like(self.probe_type)).float()
            self.advance(torch.nan_to_num(nxt), info)
            fail = failure(nxt, clearance=info["clearance"]) | ~info["valid"]
            done = fail | self.timeout()
            value, terms = reward(nxt, a, ref, self.task, self.geometry, info, s[:, st.PA],
                                  before=s, previous_info=self.last_info)
            for key in ("normal_load", "impulse", "slip", "clearance"):
                self.last_info[key] = info[key].clone()
            self.returns += torch.nan_to_num(value)
            replay.add_batch(
                self.replay_ids,
                s,
                nxt,
                a,
                fail,
                done,
                info["valid"],
                info,
                self.ids,
                self.frames - 1,
                m,
                self.task,
                value,
            )
            replay.advance()
            bearing = bearing_certificate(info, self.cfg.lift_clearance, self.cfg.max_slip)
            self.certified_steps = torch.where(bearing, self.certified_steps + 1, 0)
            if self.cfg.dynamic_starts:
                # Storing at most eight snapshots per step bounds memory bandwidth.
                g = ((info["contacts"][:, :6].amax(-1) > 0.2) & ~done).nonzero().flatten()[:4]
                c = (
                    ((self.certified_steps >= self.cfg.certify_steps) & ~done)
                    .nonzero()
                    .flatten()[:4]
                )
                self.snapshots.add(self.env, g, self.ids, self.frames, self.task, self.history, 1,
                                   self.probe_type)
                self.snapshots.add(self.env, c, self.ids, self.frames, self.task, self.history, 2,
                                   self.probe_type)
            heldout = (self.ids % 5 == 0) & ~done
            for name, mask in dict(
                approach=info["contacts"][:, :6].amax(-1) < 0.1,
                contact=info["contacts"][:, :6].amax(-1) > 0.1,
                bearing=self.task[:, B] > 0.35,
            ).items():
                candidates = (mask & heldout).nonzero().flatten()[:1]
                if len(candidates):
                    self.validation_snapshots[name] = self.env.snapshot(candidates)
            terms.update(
                contact_fraction=info["contacts"][:, :6].amax(-1),
                opposed_contact_fraction=info["opposed"],
                bearing_fraction=bearing.float(),
                invalid_fraction=(~info["valid"]).float(),
            )
            logs.append({k: torch.nan_to_num(v).mean() for k, v in terms.items()})
            ended = done.nonzero().flatten()
            if len(ended):
                self.lib.update_score(
                    self.ids[ended], self.returns[ended] / self.elapsed[ended].clamp_min(1)
                )
                self.reset(ended)
        out = {k: float(torch.stack([x[k] for x in logs]).mean()) for k in logs[0]}
        out["snapshot_count"] = len(self.snapshots)
        out["curriculum_tabletop_ratio"] = 0.30 + 0.40 * self.curriculum
        out["curriculum_near_ratio"] = 0.40 - 0.25 * self.curriculum
        if self.snapshots.data is not None:
            out["carry_snapshot_count"] = int(
                (self.snapshots.data["stage"][: len(self.snapshots)] == 2).sum()
            )
        return out


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("high")
        self.device = cfg.device
        self.lib = MotionLibrary(
            cfg.paths.cache,
            object_id=cfg.object_id,
            device=cfg.device,
            correct_approach=cfg.correct_approach,
        )
        if any(abs(c["dt"] - cfg.dt) > 1e-6 for c in self.lib.clips):
            raise ValueError("reference dt mismatch")
        self.wm = WorldModel(cfg.hidden, cfg.dt, cfg.model_variant, cfg.substeps).to(cfg.device)
        self.library_fingerprint = {
            p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in self.lib.paths
        }
        self.actor = Actor(cfg.hidden, cfg.history, cfg.future_frames).to(cfg.device)
        self.critic = Critic(cfg.hidden, cfg.history, cfg.future_frames).to(cfg.device)
        self.ow = torch.optim.Adam(self.wm.parameters(), lr=cfg.lr_wm)
        self.oa = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor, betas=(0.9, 0.95))
        self.oc = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)
        self.replay = BatchedReplay(cfg.num_envs, cfg.replay_steps, cfg.device)
        self.validation = ValidationReplay(self.replay)
        self.reward = Rewards()
        self.start = 0
        self.imagination_horizon = min(4, cfg.horizon)
        self.trust = torch.zeros(3, device=cfg.device)
        objects = sorted(self.lib.object_ids)
        if cfg.num_envs % len(objects):
            raise ValueError("num_envs must divide evenly across objects")
        self.runners = [Runner(cfg, self.lib, oid, cfg.num_envs // len(objects)) for oid in objects]
        offset = 0
        for runner in self.runners:
            runner.replay_ids = torch.arange(offset, offset + runner.env.n, device=cfg.device)
            self.replay.bind(runner.replay_ids, runner.context, runner.geometry)
            offset += runner.env.n
        self.run = Path(cfg.run_dir)
        self.run.mkdir(parents=True, exist_ok=True)
        cfg.save(self.run / "config.yaml")
        self.writer = SummaryWriter(str(self.run / "tb"))
        self.actor_updates_done = 0
        self.wm_updates_done = 0
        self.action_trust = torch.zeros(3, device=cfg.device)

    def wm_loss(self, b):
        return self.wm.window_loss(
            b["states"],
            b["actions"],
            b["context"],
            b["geometry"],
            b["failures"],
            b["contacts"],
            loads=b["normal_load"],
            impulses=b["impulse"],
            angular_impulses=b["angular_impulse"],
            opposed=b["opposed"],
            targets=b["targets"],
            slips=b["slip"],
        )

    def wm_update(self):
        out = {}
        for _ in range(self.cfg.wm_updates):
            try:
                b = self.replay.sample(
                    self.cfg.wm_batch_size or self.cfg.batch_size, self.cfg.wm_window, self.device
                )
            except ValueError:
                return dict(wm_ready=0.0)
            loss, metrics = self.wm_loss(b)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite WM loss")
            self.ow.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.wm.parameters(), 1.0)
            self.ow.step()
            out = {k: float(v) for k, v in metrics.items()}
        from .diagnostics import dynamics_report, paired_response, PathScene

        if self.wm_updates_done % self.cfg.response_every == 0:
            for runner in self.runners:
                if not runner.validation_snapshots:
                    continue
                validation_env = HandObjectEnv(
                    PathScene(self.cfg, runner.oid),
                    device=self.device,
                    dt=self.cfg.dt,
                    substeps=self.cfg.substeps,
                )
                try:
                    for stage, name in enumerate(("approach", "contact", "bearing")):
                        if name not in runner.validation_snapshots:
                            continue
                        response = paired_response(
                            self.wm,
                            validation_env,
                            runner.validation_snapshots[name],
                            runner.geometry[:1],
                            runner.context[:1],
                        )
                        quality = 1.0 if name == "approach" else response["action_response_trust"]
                        self.action_trust[stage].mul_(0.75).add_(0.25 * quality)
                        out[f"action_response_{name}"] = quality
                finally:
                    validation_env.close()
        self.wm_updates_done += 1
        with torch.no_grad():
            accepted = 0
            for h in sorted({1, 4, 8, 16, 32, self.cfg.horizon}):
                if h > self.cfg.horizon:
                    continue
                try:
                    b = self.validation.sample(min(512, self.cfg.batch_size), h, self.device)
                except ValueError:
                    continue
                report = dynamics_report(self.wm, b, horizons=(h,))
                r = report["horizons"][str(h)]
                for stage, name in enumerate(("approach", "contact", "bearing")):
                    v = r.get(name, {})
                    # Missing bearing samples cannot confer bearing trust.
                    quality = float(v.get("trust", 0.0)) * (
                        1.0 if stage == 0 else float(self.action_trust[stage])
                    )
                    if h <= max(4, self.imagination_horizon):
                        self.trust[stage].mul_(0.9).add_(0.1 * quality)
                    out[f"trust_{name}_{h}"] = quality
                out[f"validation_object_m_{h}"] = r["all"]["object_position_rmse_m"]
                out[f"validation_hand_m_{h}"] = r["all"]["wrist_position_rmse_m"]
                if r["all"]["normalized_error"] < self.cfg.max_model_error:
                    accepted = max(accepted, h)
            if accepted:
                if min(float(self.trust[1]), float(self.action_trust[1])) < 0.25:
                    accepted = min(4, accepted)
                self.imagination_horizon = max(1, accepted)
        out.update(wm_ready=float(accepted > 0), imagination_horizon=self.imagination_horizon)
        return out

    def critic_update(self):
        b = self.replay.sample(
            self.cfg.actor_batch_size or self.cfg.batch_size,
            1,
            self.device,
            history=self.cfg.history,
        )
        s, m = b["states"][0], b["tasks"][0]
        goals = future_goals(self.lib, s, b["clip"], m, self.cfg.future_frames)
        next_s, next_m = b["states"][1], b["tasks"][1]
        nh = torch.cat((b["history"][:, 1:], policy_features(next_s, next_m)[:, None]), 1)
        ng = future_goals(self.lib, next_s, b["clip"], next_m, self.cfg.future_frames)
        with torch.no_grad():
            target = b["reward"][0] + self.cfg.gamma * (~b["done"][0]).float() * self.critic(
                nh, ng, b["geometry"]
            )
        loss = F.smooth_l1_loss(self.critic(b["history"], goals, b["geometry"]), target)
        self.oc.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.oc.step()
        return float(loss.detach())

    def actor_update(self, iteration):
        logs = {}
        for _ in range(self.cfg.actor_updates):
            b = self.replay.sample(
                self.cfg.actor_batch_size or self.cfg.batch_size,
                1,
                self.device,
                history=self.cfg.history,
            )
            s, m = b["states"][0].detach(), b["tasks"][0].detach()
            hist = b["history"].detach()
            g, c, ids = b["geometry"], b["context"], b["clip"]
            anchor = (s[:, st.OP].detach(), s[:, st.OQ].detach())
            objective = s.new_zeros(len(s))
            survival = torch.ones_like(objective)
            components = [s.new_zeros(()) for _ in range(4)]
            actions = []
            previous_info = dict(b["previous_info"], dt=self.cfg.dt)
            with frozen(self.wm, self.critic):
                for h in range(self.imagination_horizon):
                    goals = future_goals(self.lib, s, ids, m, self.cfg.future_frames)
                    ref = self.lib.reference(ids, m, 1)
                    a = policy_action(self.actor, s, hist, goals, g, ref, task=m)
                    actions.append(a)
                    nxt, info = self.wm.step(s, a, c, g, True)
                    nm = update_task(
                        nxt,
                        m,
                        info,
                        g,
                        self.lib.grasp_frames[ids],
                        self.lib.lengths[ids] - 1,
                        self.cfg.dt,
                        self.reward.geometry,
                    )
                    r, terms = self.reward(
                        nxt, a, ref, nm, g, info, s[:, st.PA], anchor=anchor, trust=self.trust,
                        before=s, previous_info=previous_info,
                    )
                    previous_info = info
                    p = self.wm.failure_logits(nxt, g).sigmoid()
                    # Episode clock, never demonstration-end masking. Phase crossings
                    # retain state, memory and controller gradients in one graph.
                    active = (
                        nm[:, ELAPSED]
                        < (
                            self.lib.approach_lengths[ids].maximum(self.lib.lengths[ids])
                            + (self.cfg.grasp_timeout + self.cfg.hold_seconds) / self.cfg.dt
                        )
                    ).float()
                    objective = objective + self.cfg.gamma**h * survival * active * (r - 0.1 * p)
                    for k, key in enumerate(("loss_A", "loss_G", "loss_C", "loss_weights")):
                        components[k] = components[k] + terms[key].mean()
                    survival = survival * (1 - p) * active
                    hist = torch.cat((hist[:, 1:], policy_features(nxt, nm)[:, None]), 1)
                    s, m = nxt, nm
                goal = future_goals(self.lib, s, ids, m, self.cfg.future_frames)
                if self.cfg.ablation != "no_critic":
                    objective += (
                        self.cfg.gamma**self.imagination_horizon
                        * survival
                        * self.critic(hist, goal, g)
                        * self.trust.mean()
                    )
                loss = -objective.mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite BPTT loss")
                if self.actor_updates_done % self.cfg.gradient_every == 0:
                    for name, term in zip(("A", "G", "C", "weights"), components):
                        if not term.requires_grad:
                            logs[f"gradient_{name}"] = 0.0
                            continue
                        grad = torch.autograd.grad(
                            term, actions, retain_graph=True, allow_unused=True
                        )
                        valid = [x.square().sum() for x in grad if x is not None]
                        logs[f"gradient_{name}"] = (
                            float(torch.stack(valid).sum().sqrt()) if valid else 0.0
                        )
                self.oa.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
                if not torch.isfinite(norm):
                    raise FloatingPointError("nonfinite BPTT gradient")
                self.oa.step()
            self.actor_updates_done += 1
            logs.update(
                actor_loss=float(loss.detach()),
                actor_grad=float(norm),
                critic_loss=self.critic_update(),
            )
        return logs

    def save(self, iteration, path=None):
        path = Path(path or self.run / "latest.pt")
        ckpt = dict(
            version=CHECKPOINT_VERSION,
            schema=metadata(),
            iteration=iteration,
            physical_gpu=os.getenv("HANDMIMIC_PHYSICAL_GPU"),
            config=__import__("dataclasses").asdict(self.cfg),
            library=self.lib.paths,
            library_fingerprint=self.library_fingerprint,
            torch_rng=torch.get_rng_state(),
            numpy_rng=np.random.get_state(),
            python_rng=random.getstate(),
            imagination_horizon=self.imagination_horizon,
            trust=self.trust,
            actor_updates_done=self.actor_updates_done,
            sampler_score=self.lib.score,
            sampler_count=self.lib.count,
            wm_updates_done=self.wm_updates_done,
            action_trust=self.action_trust,
            cuda_rng=torch.cuda.get_rng_state(self.device)
            if str(self.device).startswith("cuda")
            else None,
            **{
                k: getattr(self, k).state_dict()
                for k in ("wm", "actor", "critic", "ow", "oa", "oc")
            },
        )
        temp = path.with_suffix(".tmp")
        torch.save(ckpt, temp)
        temp.replace(path)
        return path

    def resume(self, path):
        d = torch.load(path, map_location=self.device, weights_only=False)
        check_checkpoint(d)
        if d["library"] != self.lib.paths:
            raise ValueError("resume library mismatch")
        if d.get("library_fingerprint") != self.library_fingerprint:
            raise ValueError("resume reference content changed")
        for k in ("wm", "actor", "critic", "ow", "oa", "oc"):
            getattr(self, k).load_state_dict(d[k])
        self.lib.score.copy_(d["sampler_score"])
        self.lib.count.copy_(d["sampler_count"])
        self.trust.copy_(d["trust"])
        self.actor_updates_done = d["actor_updates_done"]
        self.action_trust.copy_(d["action_trust"])
        self.wm_updates_done = d["wm_updates_done"]
        torch.set_rng_state(d["torch_rng"].cpu())
        np.random.set_state(d["numpy_rng"])
        random.setstate(d["python_rng"])
        if d.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(d["cuda_rng"].cpu(), self.device)
        self.start = d["iteration"] + 1
        self.imagination_horizon = d["imagination_horizon"]

    def train(self):
        if not self.start:
            self.save(-1, self.run / "initial.pt")
        started = time.monotonic()
        last_checkpoint = started
        completed = self.start - 1
        try:
            for iteration in range(self.start, self.cfg.iterations):
                if self.cfg.max_minutes and time.monotonic() - started >= self.cfg.max_minutes * 60:
                    break
                t = time.monotonic()
                metrics = {}
                for runner in self.runners:
                    metrics.update(
                        runner.collect(
                            self.actor, self.reward, self.replay, self.validation, iteration
                        )
                    )
                metrics.update(self.wm_update())
                # Geometry/hand learning must start even with empty C and untrusted object dynamics.
                if iteration >= self.cfg.warmup_iterations:
                    metrics.update(self.actor_update(iteration))
                metrics.update(
                    iteration=iteration,
                    replay=self.replay.size,
                    seconds=time.monotonic() - t,
                    elapsed_seconds=time.monotonic() - started,
                    effective_actor_updates=self.actor_updates_done,
                    env_steps=(iteration - self.start + 1)
                    * self.cfg.collect_steps
                    * self.cfg.num_envs,
                )
                heartbeat = dict(
                    iteration=iteration,
                    elapsed_seconds=metrics["elapsed_seconds"],
                    budget_minutes=self.cfg.max_minutes,
                    env_steps=metrics["env_steps"],
                    num_envs=self.cfg.num_envs,
                    physical_gpu=os.getenv("HANDMIMIC_PHYSICAL_GPU"),
                    schema=metadata(),
                    metrics=metrics,
                )
                temp = self.run / "progress.tmp"
                temp.write_text(json.dumps(heartbeat, indent=2))
                temp.replace(self.run / "progress.json")
                print(json.dumps(metrics), flush=True)
                with (self.run / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps(metrics) + "\n")
                for k, v in metrics.items():
                    self.writer.add_scalar(k, v, iteration)
                completed = iteration
                if (
                    (iteration + 1) % self.cfg.checkpoint_every == 0
                    or time.monotonic() - last_checkpoint >= self.cfg.wall_checkpoint_minutes * 60
                ):
                    self.save(iteration)
                    last_checkpoint = time.monotonic()
                if iteration + 1 in (250, 500, 1000, 2500, 5000):
                    self.save(iteration, self.run / f"iteration_{iteration + 1:05d}.pt")
            final = self.save(completed, self.run / "final.pt")
            self.save(completed)
            (self.run / "training_result.json").write_text(
                json.dumps(
                    dict(
                        completed=completed + 1 >= self.cfg.iterations,
                        iteration=completed,
                        completed_iterations=completed + 1,
                        requested_iterations=self.cfg.iterations,
                        elapsed_seconds=time.monotonic() - started,
                        checkpoint=str(final),
                        effective_actor_updates=self.actor_updates_done,
                    ),
                    indent=2,
                )
            )
        finally:
            self.writer.close()
            for runner in self.runners:
                runner.env.close()
