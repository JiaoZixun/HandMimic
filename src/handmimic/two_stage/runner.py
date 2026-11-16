"""Real rollout collection and source-labelled A -> B simulator snapshot pools."""

import torch
from pathlib import Path
from .data import sha256

from ..models import state as st
from ..object_runner import reset_banks
from ..starts import SnapshotBank
from . import SCHEMA
from .env import TwoStageEnv
from .policy import observation
from .task import (
    STAGE,
    COMMON,
    RELEASE_TIME,
    initial_task,
    release_strength,
    update_task,
    transition_reward,
    potential,
    EVER_BORE,
)
from .world import regime


class HandoverPool(SnapshotBank):
    def save(self, path, library, cfg):
        data = (
            None if self.data is None else {k: v[: len(self)].cpu() for k, v in self.data.items()}
        )
        torch.save(
            dict(
                schema_version=SCHEMA,
                split=library.split,
                source_ids=library.names,
                hand=cfg.hand,
                count=len(self),
                data=data,
                data_manifest_sha256=sha256(Path(cfg.cache) / "manifest.json"),
            ),
            path,
        )

    @classmethod
    def load(cls, path, library, cfg):
        saved = torch.load(path, map_location=library.device, weights_only=False)
        if (
            saved.get("schema_version") != SCHEMA
            or saved["split"] != library.split
            or saved["source_ids"] != library.names
            or saved["hand"] != cfg.hand
            or saved.get("data_manifest_sha256") != sha256(Path(cfg.cache) / "manifest.json")
        ):
            raise ValueError("handover pool has incompatible schema, source split or morphology")
        if not saved["count"]:
            raise ValueError("stage B needs nonempty actual stage-A handovers")
        pool = cls(max(cfg.snapshot_capacity, saved["count"]))
        pool.data = saved["data"]
        pool.capacity = pool.clock = saved["count"]
        return pool


class TwoStageRunner:
    def __init__(
        self,
        cfg,
        library,
        policy,
        surface,
        n=None,
        evaluation=False,
        full_episode=False,
        stage_a=None,
    ):
        self.cfg, self.lib, self.policy, self.surface = cfg, library, policy, surface
        self.n = n or cfg.num_envs
        self.env = TwoStageEnv(library.object_dir / "scene.xml", cfg, self.n)
        self.ids = torch.zeros(self.n, device=cfg.device, dtype=torch.long)
        self.task = initial_task(st.initial_state(self.n, cfg.device))
        self.history = observation(self.env.state(), self.task)[:, None].repeat(1, cfg.history, 1)
        self.pool = HandoverPool(cfg.snapshot_capacity)
        self.start_pool = None
        self.evaluation = evaluation
        self.full_episode = full_episode
        self.stage_a = stage_a
        self.completed = []
        self.frame = torch.zeros_like(self.ids)
        self.episodes = torch.zeros_like(self.ids)
        self.probe_steps = torch.zeros_like(self.ids)
        self.probe_action = torch.zeros(self.n, 21, device=cfg.device)
        self.feedback_info = dict(
            target_surface_load=torch.zeros(self.n, 54, device=cfg.device),
            weight=torch.full(
                (self.n,), float(self.env.model.body_mass[self.env.obj]) * 9.81, device=cfg.device
            ),
            relative_contact_speed=torch.zeros(self.n, device=cfg.device),
        )
        self.bank, _, _ = reset_banks(cfg, library)
        if cfg.stage == "B" and not evaluation:
            self.start_pool = HandoverPool.load(cfg.handover_pool, library, cfg)
        self.reset(torch.arange(self.n, device=cfg.device))

    @torch.no_grad()
    def reset(self, rows, source_ids=None):
        if not len(rows):
            return
        ids = (
            torch.randint(len(self.lib.names), (len(rows),), device=self.env.device)
            if source_ids is None
            else source_ids
        )
        self.ids[rows] = ids
        self.env.reset(self.bank[ids, 0], rows)
        initial = self.env.state()[rows]
        self.task[rows] = initial_task(initial)
        self.history[rows] = observation(initial, self.task[rows])[:, None].expand(
            -1, self.cfg.history, -1
        )
        self.feedback_info["target_surface_load"][rows] = 0
        self.feedback_info["relative_contact_speed"][rows] = 0
        fixed = self.cfg.stage == "A"
        self.env.set_mode(fixed, initial[:, 37:44], 0.0, rows)
        if self.start_pool is not None and not self.full_episode:
            use = torch.rand(len(rows), device=rows.device) >= self.cfg.full_episode_probability
            selected = rows[use]
            if len(selected):
                snap = self.start_pool.sample(len(selected))
                self.env.restore(snap, selected)
                self.ids[selected] = snap["clip"]
                self.task[selected] = snap["task"]
                self.task[selected, STAGE] = 1
                self.task[selected, RELEASE_TIME] = 0
                self.task[selected, COMMON] = 0
                self.history[selected] = snap["history"]
                self.history[selected, -1] = observation(
                    self.env.state()[selected], self.task[selected]
                )
                self.feedback_info["target_surface_load"][selected] = snap["target_evidence"]
                self.feedback_info["relative_contact_speed"][selected] = snap[
                    "handover_relative_speed"
                ]
                strength = release_strength(self.task[selected], self.cfg)
                self.env.set_mode(False, strength=strength, ids=selected)
        self.frame[rows] = 0
        self.episodes[rows] += 1
        self.probe_steps[rows] = 0
        if self.env.region_reader is not None:
            self.env.region_reader.patches.copy_(self.lib.patches[self.ids])

    def conditions(self, state=None):
        state = self.env.state() if state is None else state
        return (
            self.lib.patches[self.ids],
            self.lib.confidence[self.ids],
            self.lib.supported_mask[self.ids],
            self.lib.future(state, self.ids, self.task),
        )

    @torch.no_grad()
    def step(self, reset_done=True):
        cfg = self.cfg
        state = self.env.state()
        ids = self.ids.clone()
        task = self.task.clone()
        history = self.history.clone()
        patches, confidence, support, future = self.conditions(state)
        action, raw, log_prob, value = self.policy.sample(
            history, patches, confidence, support, future, self.evaluation
        )
        on_policy = (task[:, STAGE] == 1) & (cfg.stage == "B")
        command_policy = self.policy
        memory, targets, endpoints = command_policy.execute(
            state, task, action, patches, confidence, self.lib.seed[ids]
        )
        # Full B episodes and final evaluation use a frozen trained A controller.
        approach = (task[:, STAGE] == 0) & (cfg.stage == "B")
        if approach.any() and self.stage_a is not None:
            a, _, _, _ = self.stage_a.sample(
                history, patches, confidence, support, future, self.evaluation
            )
            am, at, ae = self.stage_a.execute(
                state, task, a, patches, confidence, self.lib.seed[ids]
            )
            memory = torch.where(approach[:, None], am, memory)
            targets = torch.where(approach[:, None], at, targets)
            endpoints = torch.where(approach[:, None], ae, endpoints)
        _, terms = potential(self.surface, state, patches, confidence)
        complete_goal = (confidence[:, :3] > 0.01).any(-1) & (confidence[:, 3:15] > 0.01).any(-1)
        near = (terms["distance"] < cfg.near_distance) & complete_goal
        feedback = near & (task[:, STAGE] == 0) & cfg.near_feedback
        if feedback.any():
            controller = self.stage_a if self.stage_a is not None else self.policy
            fm, ft, _ = controller.execute(
                state,
                task,
                action,
                patches,
                confidence,
                feedback=True,
                feedback_info=self.feedback_info,
            )
            memory = torch.where(feedback[:, None], fm, memory)
            targets = torch.where(feedback[:, None], ft, targets)
            on_policy &= ~feedback
        # Persistent intervention branches are WM supervision only.
        if not self.evaluation and cfg.stage == "A":
            start = (
                (self.probe_steps == 0)
                & near
                & (torch.rand(self.n, device=state.device) < cfg.probe_probability)
            )
            if start.any():
                self.probe_steps[start] = cfg.probe_steps
                self.probe_action[start] = torch.randn_like(action[start]).tanh() * 0.3
            probing = self.probe_steps > 0
            if probing.any():
                pm, pt, _ = self.policy.execute(
                    state,
                    task,
                    (action + self.probe_action).clamp(-1, 1),
                    patches,
                    confidence,
                    self.lib.seed[ids],
                )
                memory = torch.where(probing[:, None], pm, memory)
                targets = torch.where(probing[:, None], pt, targets)
                self.probe_steps = (self.probe_steps - 1).clamp_min(0)
        strength = release_strength(task, cfg, self.evaluation)
        self.env.set_mode(self.env.fixed, strength=strength)
        after, info = self.env.step_targets(targets, memory)
        for key in self.feedback_info:
            self.feedback_info[key].copy_(info[key])
        next_task, events = update_task(state, after, task, info, self.lib, ids, cfg)
        # B uses only actual handovers. Frozen-A full episodes transition online;
        # dedicated A training ends successfully at the handover and resets home.
        handover = events["handover"]
        save = torch.nonzero(handover).flatten()
        self.task = next_task
        if len(save):
            handover_history = torch.cat(
                (history[:, 1:], observation(after, next_task)[:, None]), 1
            )
            self.pool.add(
                self.env,
                save,
                self.ids,
                self.frame,
                next_task,
                handover_history,
                0,
                extra={
                    "surface_evidence": info["surface_load"][save],
                    "target_evidence": info["target_surface_load"][save],
                    "handover_relative_speed": info["relative_contact_speed"][save],
                },
            )
        reward, _ = transition_reward(
            self.surface, state, after, task, next_task, info, events, patches, confidence, cfg
        )
        if cfg.stage == "A":
            events["terminated"] |= handover
        else:
            self.task[handover, STAGE] = 1
            self.task[handover, RELEASE_TIME] = 0
            self.task[handover, COMMON] = 0
            self.env.set_mode(False, strength=0.0, ids=save)
        self.history = torch.cat((history[:, 1:], observation(after, self.task)[:, None]), 1)
        _, _, _, next_value = self.policy.sample(
            self.history, patches, confidence, support, self.lib.future(after, ids, self.task), True
        )
        done = events["terminated"] | events["truncated"]
        info["certified_bearing"] = events["bearing"]
        entry = dict(
            state=state,
            next_state=after,
            task=task,
            next_task=self.task.clone(),
            history=history,
            next_history=self.history.clone(),
            ids=ids,
            context=self.env.context.clone(),
            action=memory,
            targets=targets,
            endpoint_action=action,
            raw_action=raw,
            endpoints=endpoints,
            log_prob=log_prob,
            value=value,
            next_value=next_value,
            reward=reward,
            terminated=events["terminated"],
            truncated=events["truncated"],
            handover=handover,
            bearing=events["bearing"],
            on_policy=on_policy,
            regime=regime(info, task[:, EVER_BORE] > 0),
        )
        for key in (
            "surface_load",
            "target_surface_load",
            "normal_load",
            "impulse",
            "angular_impulse",
            "contacts",
            "slip",
            "relative_contact_speed",
            "penetration",
            "self_collision_load",
            "peak_load",
            "target_common_fraction",
            "surface_common_fraction",
            "assistance_strength",
            "assistance_wrench",
            "assistance_work",
            "clearance",
            "hand_table",
            "opposed",
            "weight",
        ):
            entry[key] = info[key].clone()
        self.frame += 1
        for i in torch.nonzero(done).flatten().tolist():
            self.completed.append(
                dict(
                    source_id=self.lib.names[int(ids[i])],
                    task=self.task[i].cpu(),
                    handover=bool(handover[i]),
                    terminated=bool(events["terminated"][i]),
                    truncated=bool(events["truncated"][i]),
                )
            )
        if reset_done:
            self.reset(torch.nonzero(done).flatten())
        return entry, events

    def close(self):
        self.env.close()
