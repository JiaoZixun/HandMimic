"""Robot-geometry starts, real rollouts and complete dynamic state restoration."""

import torch
from .envs.physics import HandObjectEnv
from .models import state as st
from .object_task import (
    TASK_DIM,
    ELAPSED,
    TAU,
    task_timeouts,
    initial_task,
    update_task,
    features,
    HardTaskMonitor,
)
from .rotations import apply, conj, mul
from .starts import SnapshotBank, bearing_certificate
from .rewards import failure
from .endpoint_task import (
    ENDPOINT_TASK_DIM, endpoint_features, initial_endpoint_task, update_endpoint_task,
)
from .models.endpoint_policy import approach_gate, endpoint_probe


def empty_info(state, context, dt):
    n = len(state)
    info = {
        k: state.new_zeros(n, *shape)
        for k, shape in {
            "normal_load": (7,),
            "impulse": (7, 3),
            "slip": (7,),
            "clearance": (),
            "opposed": (),
            "penetration": (),
            "contacts": (7,),
            "hand_table": (),
        }.items()
    }
    info["weight"] = context[:, 0] * 9.81
    info["normal_load"][:, 6] = info["weight"]
    info["impulse"][:, 6, 2] = info["weight"] * dt
    info["dt"] = dt
    return info


def reset_banks(cfg, library):
    """Build stable desktop starts; robot wrist states never come from retargeted data."""
    env = HandObjectEnv(
        library.object_dir / "scene.xml",
        dt=cfg.dt,
        substeps=cfg.substeps,
        smooth_actions=True,
    )
    bank = []
    try:
        for clip in library.clips:
            initial = st.initial_state(1)
            initial[:, st.OQ] = clip["rest_quaternion"].cpu()
            initial[:, st.OP] = 0
            initial[:, st.OP.start + 2] -= env.clearance(initial)[0]
            initial[:, st.WP] = torch.tensor([-0.25, -0.2, 0.42])
            initial[:, st.TP] = initial[:, st.WP]
            action = torch.zeros(1, 12)
            action[:, 6:] = -1
            env.reset(initial)
            # Lying cans keep rolling after a short settle; wait for a real rest:
            # object displacement < 0.5 mm over 0.2 s (at most 6 s). Speed alone is
            # not used because resting contacts keep a few mm/s of solver jitter.
            still, window = 0, []
            for _ in range(300):
                settled, info = env.step(action)
                window = (window + [settled[0, st.OP].clone()])[-10:]
                still = len(window) == 10 and float((window[-1] - window[0]).norm()) < 5e-4
                if still:
                    break
            if not info["valid"].all() or env.clearance(settled)[0] < -0.002:
                raise ValueError("object failed tabletop settling")
            if not still:
                raise ValueError(f"object did not come to rest for {clip['source_id']}")
            settled[:, st.OV] = 0
            settled[:, st.OW] = 0
            home = settled.clone()
            if env.reset_clearance(home[0], hand_only=True) < -0.0005:
                raise ValueError(f"generic desktop hand start is in collision for {clip['source_id']}")
            bank.append(home[0])
        padded = torch.stack(bank)[:, None]
        return (
            padded.to(library.device),
            torch.ones(len(bank), device=library.device, dtype=torch.long),
            torch.zeros(len(bank), 1, device=library.device),
        )
    finally:
        env.close()


class ObjectRunner:
    def __init__(self, cfg, library, n):
        self.cfg, self.lib, self.n = cfg, library, n
        self.endpoint_mode = cfg.task == "endpoint_trajectory"
        self.feature_fn = endpoint_features if self.endpoint_mode else features
        self.initial_task_fn = initial_endpoint_task if self.endpoint_mode else initial_task
        task_dim = ENDPOINT_TASK_DIM if self.endpoint_mode else TASK_DIM
        self.env = HandObjectEnv(
            library.object_dir / "scene.xml",
            n,
            cfg.backend,
            cfg.device,
            cfg.dt,
            cfg.substeps,
            smooth_actions=True,
        )
        self.geometry = library.geometry.expand(n, -1)
        self.context = self.env.context
        self.ids = torch.zeros(n, device=cfg.device, dtype=torch.long)
        self.task = torch.zeros(n, task_dim, device=cfg.device)
        feature_dim = self.feature_fn(st.initial_state(1, cfg.device), self.task[:1]).shape[-1]
        self.history = torch.zeros(n, cfg.history, feature_dim, device=cfg.device)
        self.snapshots = SnapshotBank(cfg.snapshot_capacity)
        self.bank, self.bank_lengths, self.bank_elapsed = reset_banks(cfg, library)
        self.settle_bank()
        self.near_bank = self.build_near_bank() if self.endpoint_mode else None
        self.last_info = empty_info(st.initial_state(n, cfg.device), self.context, cfg.dt)
        self.certified = torch.zeros(n, device=cfg.device, dtype=torch.long)
        self.episodes = torch.zeros_like(self.certified)
        self.world_ids = torch.arange(n, device=cfg.device)
        self.monitor = None
        self.probe_remaining = torch.zeros(n, device=cfg.device, dtype=torch.long)
        self.probe_delta = torch.zeros(n, 24, device=cfg.device)
        self.restored_starts = torch.zeros(n, device=cfg.device, dtype=torch.bool)
        self.reset(self.world_ids)
        self.monitor = HardTaskMonitor(
            n,
            cfg.device,
            cfg,
            library,
            self.ids.clone(),
            self.env.state(),
            endpoint_progress=self.endpoint_mode,
        )
        self.episode_time = torch.zeros(n, device=cfg.device)

    @torch.no_grad()
    def settle_bank(self, seconds=3.0):
        """Re-settle the start bank in the training backend itself.

        Native and Warp MuJoCo rest a lying can at slightly different poses; a
        native-settled start then rolls for ~1 s on Warp before the hand arrives,
        which the pre-grasp disturbance cost would wrongly attribute to the policy.
        """
        count, device = len(self.bank), self.bank.device
        zeros = torch.zeros(self.n, 12, device=device)
        for first in range(0, count, self.n):
            rows = torch.arange(first, min(count, first + self.n), device=device)
            ids = torch.arange(len(rows), device=device)
            self.env.reset(self.bank[rows, 0].clone(), ids)
            hold = self.env.state()[:, st.TP.start:st.TJ.stop].clone()
            for _ in range(int(seconds / self.cfg.dt)):
                current, _ = self.env.step_targets(hold, zeros)
            settled = current[: len(rows)].clone()
            for part in (st.OV, st.OW, st.QD, st.WV, st.WW):
                settled[:, part] = 0
            self.bank[rows, 0] = settled

    @torch.no_grad()
    def build_near_bank(self, max_backoff=0.06):
        """Near-contact starts: the retargeted hand just outside its demonstrated grasp.

        The demonstration hand pose at the end of the hand reference (fingertips in
        the contact band) is moved from the demo object frame onto the settled
        simulated object. The palm is backed off along the object->palm axis in
        1 cm steps until the native query reports no hand contact, so no
        penetrating or pre-loaded contact is ever installed. These starts only
        put the hand where the free contact phase begins; the grasp itself and
        all load are produced by the policy in simulation.
        """
        states = getattr(self.lib, "near_contact_states", None)
        if not states:
            return None
        bank, valid = self.bank[:, 0].clone(), torch.zeros(len(self.bank), dtype=torch.bool)
        for clip, demo in enumerate(states):
            if demo is None:
                continue
            demo = demo.to(bank.device)
            home = bank[clip]
            relative_q = mul(conj(demo[st.OQ]), demo[st.WQ])
            relative_p = apply(conj(demo[st.OQ]), demo[st.WP] - demo[st.OP])
            wrist_q = mul(home[st.OQ], relative_q)
            wrist_p = home[st.OP] + apply(home[st.OQ], relative_p)
            away = wrist_p - home[st.OP]
            away = away / away.norm().clamp_min(1e-6)
            for step in range(int(max_backoff / 0.01) + 1):
                candidate = home.clone()
                candidate[st.WP] = wrist_p + away * 0.01 * step
                candidate[st.WQ] = wrist_q
                candidate[st.Q] = demo[st.Q]
                for part in (st.QD, st.WV, st.WW):
                    candidate[part] = 0
                candidate[st.TP], candidate[st.TQ] = candidate[st.WP], candidate[st.WQ]
                candidate[st.TJ] = demo[st.Q][st.DRIVES.to(demo.device)]
                candidate[st.PA] = 0
                if self.env.reset_clearance(candidate, hand_only=True) > 0.002:
                    bank[clip], valid[clip] = candidate, True
                    break
        return bank, valid.to(bank.device)

    @torch.no_grad()
    def reset(self, ids, iteration=0, clip_ids=None, home_only=False, seed=None):
        if not len(ids):
            return
        clips = self.lib.sample(len(ids)) if clip_ids is None else clip_ids
        choice = torch.zeros(len(ids), device=ids.device, dtype=torch.long)
        states = self.bank[clips, choice].clone()
        if seed is not None and seed > 0:
            gen = torch.Generator(device=states.device)
            gen.manual_seed(seed)
            shift = (torch.rand(len(ids), 3, device=states.device, generator=gen) - 0.5) * 0.02
            shift[:, 2] = 0
            from .rotations import exp

            yaw = (torch.rand(len(ids), device=states.device, generator=gen) - 0.5) * 0.20
            rot = exp(torch.stack((yaw * 0, yaw * 0, yaw), -1))
            states[:, st.OP] = apply(rot, states[:, st.OP]) + shift
            states[:, st.OQ] = mul(rot, states[:, st.OQ])
            states[:, st.WP] = apply(rot, states[:, st.WP]) + shift
            states[:, st.WQ] = mul(rot, states[:, st.WQ])
            states[:, st.TP] = apply(rot, states[:, st.TP]) + shift
            states[:, st.TQ] = mul(rot, states[:, st.TQ])
        if not home_only and self.near_bank is not None and self.cfg.near_start_probability > 0:
            near, near_valid = self.near_bank
            use = (torch.rand(len(ids), device=ids.device) < self.cfg.near_start_probability) & near_valid[clips]
            states = torch.where(use[:, None], near[clips], states)
        self.env.reset(states, ids)
        self.ids[ids] = clips
        current = self.env.state()[ids]
        self.task[ids] = self.initial_task_fn(current)
        self.task[ids, ELAPSED] = self.bank_elapsed[clips, choice]
        self.history[ids] = self.feature_fn(current, self.task[ids])[:, None].expand(
            -1, self.cfg.history, -1
        )
        self.certified[ids] = 0
        self.probe_remaining[ids] = 0
        self.restored_starts[ids] = False
        fresh = empty_info(current, self.context[ids], self.cfg.dt)
        for k, v in fresh.items():
            if torch.is_tensor(v):
                self.last_info[k][ids] = v
        # Restore only actual simulator contact states from the same source clip.
        if not home_only and self.cfg.dynamic_starts:
            mask = torch.rand(len(ids), device=ids.device) < self.cfg.snapshot_start_probability
            selected = ids[mask]
            stage = None if self.cfg.carry_starts else 1
            saved = self.snapshots.sample(len(selected), stage=stage, time_column=TAU) if len(selected) else None
            if saved is not None:
                self.env.restore(saved, selected)
                self.ids[selected] = saved["clip"]
                self.task[selected] = saved["task"]
                self.history[selected] = saved["history"]
                self.restored_starts[selected] = True
                # Forces are transient; evaluate the restored state on its next real step.
        if self.monitor is not None:
            self.monitor.reset(
                ids,
                self.ids[ids],
                self.env.state()[ids],
            )
            self.episode_time[ids] = 0
            if not home_only and self.cfg.dynamic_starts and saved is not None:
                self.monitor.restore(saved, selected)
                self.certified[selected] = saved["monitor_steps"]

    def timeout(self):
        return task_timeouts(self.task, self.cfg)

    def advance(self, before, nxt, info, estimator):
        evidence = self.bearing(info).to(nxt.dtype)
        self.episode_time += self.cfg.dt
        update = update_endpoint_task if self.endpoint_mode else update_task
        options = dict(certify_seconds=self.cfg.certify_steps * self.cfg.dt) if self.endpoint_mode else {}
        self.task = update(nxt, self.task, evidence, self.lib, self.ids, self.cfg.dt, **options)
        self.history = torch.cat((self.history[:, 1:], self.feature_fn(nxt, self.task)[:, None]), 1)
        return evidence

    def bearing(self, info):
        return bearing_certificate(info, self.cfg.lift_clearance, self.cfg.max_slip,
                                   require_opposition=not self.endpoint_mode)

    @torch.no_grad()
    def collect(self, actor, estimator, reward, replay, iteration):
        out = []
        for _ in range(self.cfg.collect_steps):
            s = self.env.state()
            m = self.task.clone()
            clip = self.ids.clone()
            goals = self.lib.endpoint_goals(s, clip, m) if self.endpoint_mode else self.lib.goals(s, clip, m)
            if self.endpoint_mode:
                reference = self.lib.hand_reference_at(clip, self.history[:, -1, :24])
                endpoints = actor.shared(self.history, goals, self.geometry, reference)
                noise = torch.randn_like(endpoints)
                noise[..., :18] *= 0.005 * self.cfg.noise / 0.1
                noise[..., 18:] *= 0.02 * self.cfg.noise / 0.1
                near, distance = approach_gate(self.history[:, -1], goals)
                contact_before = self.last_info["normal_load"][:, :6].amax(-1) > 0.02 * self.last_info["weight"]
                # Multi-step near-field branches in endpoint space (squeeze, release,
                # lift, shear). They pass the same adapter and execution limiter, so
                # replay stores the PD targets that were actually executed.
                trigger = ((near > 0.5) | contact_before) & (self.probe_remaining == 0)
                trigger &= torch.rand(self.n, device=s.device) < self.cfg.probe_probability
                count = int(trigger.sum())
                if count:
                    self.probe_remaining[trigger] = torch.randint(
                        max(1, self.cfg.probe_steps // 3), self.cfg.probe_steps + 1, (count,), device=s.device)
                    self.probe_delta[trigger] = endpoint_probe(
                        s[trigger], goals[trigger], self.cfg.probe_scale)
                probing = self.probe_remaining > 0
                endpoints = endpoints + noise + probing[:, None] * self.probe_delta
                self.probe_remaining.sub_(1).clamp_min_(0)
                action, targets = actor.execute(s, endpoints, self.history, goals)
                near_flag = probing
            else:
                action = actor(self.history, goals, self.geometry)
                noise = self.cfg.noise * torch.randn_like(action)
                action = torch.tanh(torch.atanh(action.clamp(-0.9999, 0.9999)) + noise)
                targets = None
                distance = reward.reach(s, self.geometry)[1]
                contact_before = self.last_info["normal_load"][:, :6].amax(-1) > 0.02 * self.last_info["weight"]
                trigger = ((distance < 0.06) | contact_before) & (self.probe_remaining == 0)
                trigger &= torch.rand(self.n, device=s.device) < self.cfg.probe_probability
                self.probe_remaining[trigger] = self.cfg.probe_steps
                self.probe_delta[trigger, :12] = torch.randn(int(trigger.sum()), 12, device=s.device) * 0.25
                near_flag = self.probe_remaining > 0
                action = torch.where(near_flag[:, None], (action + self.probe_delta[:, :12]).clamp(-1, 1), action)
                self.probe_remaining.sub_(1).clamp_min_(0)
            nxt, info = (
                self.env.step_targets(targets, action)
                if self.endpoint_mode
                else self.env.step(action)
            )
            info["dt"] = self.cfg.dt
            info["probe_type"] = near_flag.to(s.dtype)
            evidence = self.advance(s, nxt, info, estimator)
            failed = failure(nxt, clearance=info["clearance"]) | ~info["valid"]
            hard = self.bearing(info)
            self.certified = torch.where(hard, self.certified + 1, 0)
            # Hard training success is checked independently, never from estimator's soft hold.
            monitored = self.monitor.update(nxt, info, self.task[:, ELAPSED], task=self.task)
            success = monitored["success"]
            terminal_failure = failed | self.timeout()
            done = terminal_failure | success
            val, alive, terms = reward.transition(
                s,
                nxt,
                m,
                self.task,
                clip,
                self.geometry,
                self.last_info,
                info,
                action,
                success,
                terminal_failure,
            )
            replay.add_batch(
                self.world_ids,
                s,
                nxt,
                action,
                terminal_failure,
                done,
                info["valid"],
                info,
                clip,
                self.episodes,
                m,
                self.task,
                val,
            )
            replay.advance()
            contact = (info["normal_load"][:, :6].amax(-1) > 0.02 * info["weight"]) & ~done
            for stage, mask in (
                (0, (distance < 0.08) & ~contact & ~done),
                (1, contact),
                (2, (self.certified >= self.cfg.certify_steps) & ~done),
            ):
                candidates = mask.nonzero().flatten()
                selected = candidates[torch.randperm(len(candidates), device=s.device)[:4]]
                self.snapshots.add(
                    self.env, selected, self.ids, self.episodes, self.task, self.history, stage,
                    extra=self.monitor.snapshot(selected),
                )
            for key in self.last_info:
                if key in info and torch.is_tensor(self.last_info[key]):
                    self.last_info[key] = info[key].clone()
            terms.update(
                contact_fraction=contact.float(),
                bearing_fraction=hard.float(),
                opposed_contact_fraction=info["opposed"],
                clock_estimate=evidence,
                snapshot_count=s.new_full((self.n,), len(self.snapshots)),
                random_start_fraction=self.restored_starts.float(),
                reference_start_seconds=self.task[:, TAU],
                early_termination_fraction=(terminal_failure & (self.task[:, ELAPSED] < self.cfg.episode_seconds)).float(),
            )
            out.append({k: torch.nan_to_num(v).mean() for k, v in terms.items()})
            self.reset(done.nonzero().flatten(), iteration)
            self.episodes += done.long()
        return {k: float(torch.stack([x[k] for x in out]).mean()) for k in out[0]}
