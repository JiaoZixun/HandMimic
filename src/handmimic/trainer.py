"""SuperMimic-style online simulator replay + multi-step WM + differentiable control."""

from contextlib import contextmanager
from pathlib import Path
import json
import os
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from .data.library import MotionLibrary, future_goals, reference_action, goal_features
from .envs.physics import HandObjectEnv
from .models import WorldModel, Actor, Critic, state as st
from .replay import Replay, BatchedReplay, ValidationReplay
from .rewards import Rewards, failure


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


def policy_action(actor, s, history, goal, geometry, ref, scale):
    return (reference_action(s, ref) + scale * actor(history, goal, geometry)).clamp(-1, 1)


class Runner:
    def __init__(self, cfg, lib, oid, n):
        self.cfg, self.lib, self.oid = cfg, lib, oid
        root = Path(cfg.paths.cache) / "objects" / str(oid)
        self.env = HandObjectEnv(
            root / "scene.xml", n, cfg.backend, cfg.device, cfg.dt, cfg.substeps
        )
        self.geometry = torch.tensor(
            np.load(root / "points.npy").reshape(-1), device=cfg.device
        ).expand(n, -1)
        self.context = torch.tensor(
            [
                float(self.env.model.body_mass[self.env.obj]) / 0.15,
                0.8,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                cfg.dt / 0.02,
            ],
            device=cfg.device,
        ).expand(n, -1)
        self.ids = torch.zeros(n, device=cfg.device, dtype=torch.long)
        self.frames = torch.zeros_like(self.ids)
        self.history = torch.zeros(n, cfg.history, st.FEATURE_DIM, device=cfg.device)
        self.returns = torch.zeros(n, device=cfg.device)
        self.elapsed = torch.zeros(n, device=cfg.device)
        self.reset_banks = {}
        self.replay_ids = None
        self.reset(torch.arange(n, device=cfg.device))

    def reset_bank(self, clip):
        if clip in self.reset_banks:
            return self.reset_banks[clip]
        c = self.lib.clips[clip]
        contact = (c["contacts"].max(-1).values > 0.4).nonzero().flatten()
        end = int(contact[0]) if len(contact) else min(25, len(c["states"]))
        choices = (c["clearance"][: max(1, end)] > 0.003).nonzero().flatten().tolist()
        frames = sorted(set([0] + choices))
        states = []
        for f in frames:
            x = c["states"][f].clone()
            # Do not start with a hovering reference object. Put its lowest collision
            # vertex onto the table, retaining the source's initial resting orientation.
            base = c["states"][0]
            x[st.OP], x[st.OQ] = base[st.OP], base[st.OQ]
            m = self.env.model
            verts = []
            # MuJoCo stores mesh vertices in centered principal-axis frames. Recover
            # each geom transform using a native forward pass before measuring bottom.
            d = __import__("mujoco").MjData(m)
            d.qpos[self.env.oq : self.env.oq + 7] = x[37:44].cpu().numpy()
            __import__("mujoco").mj_forward(m, d)
            for g in range(m.ngeom):
                if m.geom_bodyid[g] != self.env.obj:
                    continue
                mid = m.geom_dataid[g]
                a, b = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                v = m.mesh_vert[a : a + b] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                verts.append(v)
            bottom = float(np.concatenate(verts)[:, 2].min())
            x[st.OP][2] += 0.001 - bottom
            # Reject penetrating RSI; back off the wrist, open fingers, and recheck.
            if self.env.reset_clearance(x) < -0.0005:
                q = self.env.model.qpos0[self.env.jq]
                x[st.Q] = torch.tensor(q, device=self.env.device, dtype=x.dtype)
                for _ in range(30):
                    x[st.WP][2] += 0.01
                    if self.env.reset_clearance(x) >= -0.0005:
                        break
                else:
                    raise RuntimeError("failed to find a non-penetrating reset")
            states.append(x)
        bank = (torch.tensor(frames, device=self.env.device), torch.stack(states))
        self.reset_banks[clip] = bank
        return bank

    def reset(self, ids, start_frame=None, clip_ids=None):
        n = len(ids)
        if not n:
            return
        clips = self.lib.sample(n, self.oid) if clip_ids is None else clip_ids
        frames = torch.empty(n, device=ids.device, dtype=torch.long)
        states = torch.empty(n, st.STATE_DIM, device=ids.device)
        for clip in clips.unique().tolist():
            mask = clips == clip
            bank_frames, bank_states = self.reset_bank(clip)
            if start_frame is None:
                choice = torch.randint(len(bank_frames), (int(mask.sum()),), device=ids.device)
            else:
                choice = torch.full(
                    (int(mask.sum()),),
                    int((bank_frames == start_frame).nonzero()[0]),
                    device=ids.device,
                    dtype=torch.long,
                )
            frames[mask], states[mask] = bank_frames[choice], bank_states[choice]
        self.env.reset(states, ids)
        self.ids[ids], self.frames[ids] = clips, frames
        current = self.env.state()[ids]
        self.history[ids] = st.features(current)[:, None].expand(-1, self.cfg.history, -1)
        self.returns[ids] = 0
        self.elapsed[ids] = 0

    @torch.no_grad()
    def collect_batched(self, actor, reward, replay, iteration):
        cfg = self.cfg
        logs = []
        for _ in range(cfg.collect_steps):
            s = self.env.state()
            goals = future_goals(self.lib, s, self.ids, self.frames + 1, cfg.future_frames)
            ref = self.lib.at(self.ids, self.frames + 1)
            a = policy_action(actor, s, self.history, goals, self.geometry, ref, cfg.residual_scale)
            a = (a + cfg.noise * torch.randn_like(a)).clamp(-1, 1)
            nxt, info = self.env.step(a)
            fail = failure(nxt, ref) | ~info["valid"]
            timeout = self.frames + 1 >= self.lib.lengths[self.ids] - 1
            done = fail | timeout
            value, terms = reward(
                nxt,
                a,
                ref,
                curriculum(cfg, iteration),
                cfg.ablation,
                contact_support=info["contacts"],
                previous_action=s[:, st.PA],
            )
            self.returns += torch.nan_to_num(value, nan=0.0)
            self.elapsed += 1
            logs.append({k: torch.nan_to_num(v).mean() for k, v in terms.items()})
            logs[-1]["contact_fraction"] = (info["contacts"].max(-1).values > 0).float().mean()
            logs[-1]["opposed_contact_fraction"] = (
                ((info["contacts"][:, 0] > 0) & (info["contacts"][:, 1:].max(-1).values > 0))
                .float()
                .mean()
            )
            logs[-1]["invalid_fraction"] = (~info["valid"]).float().mean()
            replay.add_batch(
                self.replay_ids,
                s,
                nxt,
                a,
                fail,
                done,
                info["valid"],
                info["contacts"],
                self.ids,
                self.frames,
            )
            replay.advance()
            self.frames += 1
            self.history = torch.cat(
                (self.history[:, 1:], st.features(torch.nan_to_num(nxt))[:, None]), 1
            )
            ended = done.nonzero().flatten()
            if len(ended):
                denom = self.lib.lengths[self.ids[ended]].float() * 4
                self.lib.update_score(self.ids[ended], self.returns[ended] / denom)
                self.reset(ended)
        return {k: float(torch.stack([x[k] for x in logs]).mean()) for k in logs[0]}

    @torch.no_grad()
    def collect(self, actor, reward, replay, validation, iteration):
        if isinstance(replay, BatchedReplay):
            return self.collect_batched(actor, reward, replay, iteration)
        cfg = self.cfg
        n = self.env.n
        segments = [
            dict(
                states=[],
                actions=[],
                failures=[],
                contacts=[],
                clip=int(self.ids[i]),
                frame=int(self.frames[i]),
            )
            for i in range(n)
        ]
        logs = []
        nsegments = 0

        def flush(i):
            nonlocal nsegments
            seg = segments[i]
            if seg["actions"]:
                target = validation if (iteration * n + i + nsegments) % 10 == 0 else replay
                target.add(
                    torch.stack(seg["states"]),
                    torch.stack(seg["actions"]),
                    torch.stack(seg["failures"]),
                    seg["clip"],
                    seg["frame"],
                    self.context[i],
                    self.geometry[i],
                    torch.stack(seg["contacts"]),
                )
                nsegments += 1
            segments[i] = dict(
                states=[],
                actions=[],
                failures=[],
                contacts=[],
                clip=int(self.ids[i]),
                frame=int(self.frames[i]),
            )

        for _ in range(cfg.collect_steps):
            s = self.env.state()
            goals = future_goals(self.lib, s, self.ids, self.frames + 1, cfg.future_frames)
            ref = self.lib.at(self.ids, self.frames + 1)
            a = policy_action(actor, s, self.history, goals, self.geometry, ref, cfg.residual_scale)
            a = (a + cfg.noise * torch.randn_like(a)).clamp(-1, 1)
            next_s, info = self.env.step(a)
            fail = failure(next_s, ref) | ~info["valid"]
            timeout = self.frames + 1 >= self.lib.lengths[self.ids] - 1
            r, terms = reward(
                next_s,
                a,
                ref,
                object_weight=curriculum(cfg, iteration),
                ablation=cfg.ablation,
                contact_support=info["contacts"],
                previous_action=s[:, st.PA],
            )
            self.returns += torch.nan_to_num(r, nan=0.0)
            self.elapsed += 1
            logs.append({k: float(torch.nan_to_num(v).mean()) for k, v in terms.items()})
            for i in range(n):
                seg = segments[i]
                if bool(info["valid"][i]):
                    if not seg["states"]:
                        seg["states"].append(s[i])
                    seg["states"].append(next_s[i])
                    seg["actions"].append(a[i])
                    seg["failures"].append(fail[i])
                    seg["contacts"].append(info["contacts"][i])
                if bool(fail[i] | timeout[i]):
                    flush(i)
            self.frames += 1
            self.history = torch.cat(
                (self.history[:, 1:], st.features(torch.nan_to_num(next_s))[:, None]), 1
            )
            done = (fail | timeout).nonzero().flatten()
            if len(done):
                # Failed steps count against the full remaining clip, preventing a
                # short failed episode from looking easy to the adaptive sampler.
                denom = (self.lib.lengths[self.ids[done]]).float() * 4
                self.lib.update_score(self.ids[done], self.returns[done] / denom)
                self.reset(done)
                for i in done.tolist():
                    segments[i].update(clip=int(self.ids[i]), frame=int(self.frames[i]))
        for i in range(n):
            flush(i)
        return {k: sum(d[k] for d in logs) / len(logs) for k in logs[0]}


def curriculum(cfg, iteration):
    return max(0.0, min(1.0, (iteration - cfg.warmup_iterations + 1) / max(1, cfg.ramp_iterations)))


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("high")
        self.device = cfg.device
        self.lib = MotionLibrary(cfg.paths.cache, object_id=cfg.object_id, device=cfg.device)
        if any(abs(c["dt"] - cfg.dt) > 1e-6 for c in self.lib.clips):
            raise ValueError("reference dt differs from config; prepare again with this config")
        self.wm = WorldModel(cfg.hidden, cfg.dt).to(cfg.device)
        self.actor = Actor(cfg.hidden, cfg.history, cfg.future_frames).to(cfg.device)
        self.critic = Critic(cfg.hidden, cfg.history, cfg.future_frames).to(cfg.device)
        self.ow = torch.optim.Adam(self.wm.parameters(), lr=cfg.lr_wm)
        self.oa = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor, betas=(0.9, 0.95))
        self.oc = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)
        if cfg.gpu_replay:
            self.replay = BatchedReplay(cfg.num_envs, cfg.replay_steps, cfg.device)
            self.validation = ValidationReplay(self.replay)
        else:
            self.replay = Replay(cfg.replay_capacity, cfg.seed)
            self.validation = Replay(max(10000, cfg.replay_capacity // 10), cfg.seed + 1)
        self.reward = Rewards()
        self.start = 0
        self.imagination_horizon = min(cfg.wm_window, cfg.horizon)
        objects = sorted(self.lib.object_ids)
        if cfg.gpu_replay and len(objects) != 1:
            raise ValueError("batched GPU replay currently requires one object bucket")
        self.runners = [
            Runner(cfg, self.lib, oid, max(1, cfg.num_envs // len(objects))) for oid in objects
        ]
        if cfg.gpu_replay:
            offset = 0
            for runner in self.runners:
                runner.replay_ids = torch.arange(offset, offset + runner.env.n, device=cfg.device)
                self.replay.bind(runner.replay_ids, runner.context, runner.geometry)
                offset += runner.env.n
        self.run = Path(cfg.run_dir)
        self.run.mkdir(parents=True, exist_ok=True)
        cfg.save(self.run / "config.yaml")
        self.writer = SummaryWriter(str(self.run / "tb"))

    def wm_update(self):
        cfg = self.cfg
        out = {}

        def failure_goals(b):
            offsets = torch.arange(1, len(b["actions"]) + 1, device=self.device)
            ids = b["clip"][None].expand(len(offsets), -1)
            refs = self.lib.at(ids, b["frame"][None] + offsets[:, None])
            return goal_features(b["states"][1:], refs)

        for _ in range(cfg.wm_updates):
            try:
                b = self.replay.sample(
                    cfg.wm_batch_size or cfg.batch_size, cfg.wm_window, self.device
                )
            except ValueError:
                return dict(wm_ready=0.0)
            loss, metrics = self.wm.window_loss(
                b["states"],
                b["actions"],
                b["context"],
                b["geometry"],
                b["failures"],
                b["contacts"],
                failure_goals(b),
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite WM loss")
            self.ow.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.wm.parameters(), 1.0)
            self.ow.step()
            out = {k: float(v) for k, v in metrics.items()}
        with torch.no_grad():
            from .diagnostics import dynamics_report

            try:
                heldout = self.validation.sample(
                    min(512, cfg.wm_batch_size or cfg.batch_size), cfg.wm_window, self.device
                )
                diagnostic = dynamics_report(self.wm, heldout, horizons=(cfg.wm_window,))
                result = diagnostic["horizons"][str(cfg.wm_window)]
                for group in ("all", "contact", "no_contact"):
                    for key, value in result[group].items():
                        out[f"physics_{group}_{key}"] = float(value)
                out["physics_contact_recall"] = diagnostic["contact_recall"]
                out["physics_contact_precision"] = diagnostic["contact_precision"]
            except ValueError:
                pass
            out["wm_ready"] = 0.0
            # Back off imagination length when long-range predictions are untrusted.
            # The critic supplies the value beyond the validated differentiable window.
            horizons = sorted(
                {
                    cfg.horizon,
                    min(cfg.horizon, cfg.wm_window),
                    min(cfg.horizon, max(1, cfg.wm_window // 2)),
                },
                reverse=True,
            )
            for horizon in horizons:
                try:
                    b = self.validation.sample(
                        cfg.wm_batch_size or cfg.batch_size, horizon, self.device
                    )
                except ValueError:
                    continue
                _, m = self.wm.window_loss(
                    b["states"],
                    b["actions"],
                    b["context"],
                    b["geometry"],
                    b["failures"],
                    b["contacts"],
                    failure_goals(b),
                )
                out["wm_validation"] = float(m["wm_kstep"])
                out["wm_validation_object"] = float(m["wm_object_kstep"])
                out["imagination_horizon"] = horizon
                if max(out["wm_validation"], out["wm_validation_object"]) < cfg.max_model_error:
                    out["wm_ready"] = 1.0
                    self.imagination_horizon = horizon
                    break
        return out

    def actor_update(self, iteration):
        cfg = self.cfg
        horizon = self.imagination_horizon
        logs = {}
        for _ in range(cfg.actor_updates):
            b = self.replay.sample(
                cfg.actor_batch_size or cfg.batch_size, 1, self.device, history=cfg.history
            )
            s = b["states"][0].detach()
            g = b["geometry"]
            c = b["context"]
            ids = b["clip"]
            frame = b["frame"]
            hist = b["history"].detach()
            trajectory = []
            survival = torch.ones(len(s), device=self.device)
            objective = 0.0
            with frozen(self.wm, self.critic):
                for h in range(horizon):
                    goals = future_goals(self.lib, s, ids, frame + h + 1, cfg.future_frames)
                    ref = self.lib.at(ids, frame + h + 1)
                    action = policy_action(self.actor, s, hist, goals, g, ref, cfg.residual_scale)
                    nxt = self.wm.step(s, action, c, g)
                    r, _ = self.reward(
                        nxt,
                        action,
                        ref,
                        curriculum(cfg, iteration),
                        cfg.ablation,
                        contact_support=self.wm.contact_logits(nxt, g).sigmoid(),
                        previous_action=s[:, st.PA],
                    )
                    p = self.wm.failure_logits(nxt, g, goal_features(nxt, ref)).sigmoid()
                    # Respect reference end; never bootstrap imagined repeated end frames.
                    active = (frame + h + 1 < self.lib.lengths[ids]).float()
                    discount = survival * active
                    objective = objective + (cfg.gamma**h) * discount * (r - 0.5 * p)
                    next_hist = torch.cat((hist[:, 1:], st.features(nxt)[:, None]), 1)
                    trajectory.append(
                        (
                            hist.detach(),
                            goals.detach(),
                            (r - 0.5 * p).detach(),
                            (1 - p).detach() * active,
                        )
                    )
                    survival = survival * (1 - p) * active
                    s, hist = nxt, next_hist
                goals = future_goals(self.lib, s, ids, frame + horizon + 1, cfg.future_frames)
                v = self.critic(hist, goals, g)
                terminal = torch.zeros_like(v) if cfg.ablation == "no_critic" else v
                objective = objective + cfg.gamma**horizon * survival * terminal
                loss = -objective.mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite imagination loss")
                self.oa.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
                if not torch.isfinite(norm):
                    raise FloatingPointError("nonfinite BPTT gradient")
                self.oa.step()
            # Lambda return targets from the same imagined rollout; fitting is detached.
            with torch.no_grad():
                values = [self.critic(hh, gg, g) for hh, gg, _, _ in trajectory] + [v.detach()]
                ret = v.detach()
                targets = []
                for t in reversed(range(len(trajectory))):
                    _, _, r, alive = trajectory[t]
                    ret = r + cfg.gamma * alive * (
                        (1 - cfg.gae_lambda) * values[t + 1] + cfg.gae_lambda * ret
                    )
                    targets.append(ret)
                targets = list(reversed(targets))
            vl = torch.stack(
                [
                    F.mse_loss(self.critic(hh, gg, g), target)
                    for (hh, gg, _, _), target in zip(trajectory, targets)
                ]
            ).mean()
            self.oc.zero_grad(set_to_none=True)
            vl.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
            self.oc.step()
            logs = dict(
                actor_loss=float(loss.detach()),
                critic_loss=float(vl.detach()),
                actor_grad=float(norm),
            )
        return logs

    def save(self, iteration, path=None):
        path = Path(path or self.run / "latest.pt")
        ckpt = dict(
            version=1,
            physical_gpu=os.getenv("HANDMIMIC_PHYSICAL_GPU"),
            iteration=iteration,
            wm=self.wm.state_dict(),
            actor=self.actor.state_dict(),
            critic=self.critic.state_dict(),
            ow=self.ow.state_dict(),
            oa=self.oa.state_dict(),
            oc=self.oc.state_dict(),
            sampler_score=self.lib.score,
            sampler_count=self.lib.count,
            library=self.lib.paths,
            config=__import__("dataclasses").asdict(self.cfg),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(self.device)
            if str(self.device).startswith("cuda")
            else None,
            imagination_horizon=self.imagination_horizon,
            numpy_rng=np.random.get_state(),
            python_rng=random.getstate(),
        )
        temporary = path.with_suffix(".tmp")
        torch.save(ckpt, temporary)
        temporary.replace(path)
        return path

    def resume(self, path):
        d = torch.load(path, map_location=self.device, weights_only=False)
        if d["library"] != self.lib.paths:
            raise ValueError("resume library mismatch")
        for key in ("wm", "actor", "critic", "ow", "oa", "oc"):
            getattr(self, key).load_state_dict(d[key])
        self.lib.score.copy_(d["sampler_score"])
        self.lib.count.copy_(d["sampler_count"])
        torch.set_rng_state(d["torch_rng"].cpu())
        np.random.set_state(d["numpy_rng"])
        random.setstate(d["python_rng"])
        self.start = d["iteration"] + 1
        self.imagination_horizon = d.get(
            "imagination_horizon", min(self.cfg.wm_window, self.cfg.horizon)
        )
        if d.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(d["cuda_rng"].cpu(), self.device)
        # Replay is intentionally recollected after resuming; the actor gate waits for it.

    def train(self):
        if self.start == 0:
            self.save(-1, self.run / "initial.pt")
        training_started = time.monotonic()
        last_checkpoint = training_started
        completed_iteration = self.start - 1
        try:
            for iteration in range(self.start, self.cfg.iterations):
                if (
                    self.cfg.max_minutes
                    and time.monotonic() - training_started >= self.cfg.max_minutes * 60
                ):
                    break
                t = time.monotonic()
                metrics = {}
                for r in self.runners:
                    metrics.update(
                        r.collect(self.actor, self.reward, self.replay, self.validation, iteration)
                    )
                metrics.update(self.wm_update())
                if metrics.get("wm_ready", 0) and iteration >= self.cfg.warmup_iterations:
                    metrics.update(self.actor_update(iteration))
                metrics.update(
                    iteration=iteration,
                    replay=self.replay.size,
                    seconds=time.monotonic() - t,
                    object_weight=curriculum(self.cfg, iteration),
                    elapsed_seconds=time.monotonic() - training_started,
                    env_steps=(iteration - self.start + 1)
                    * self.cfg.collect_steps
                    * sum(r.env.n for r in self.runners),
                )
                heartbeat = dict(
                    iteration=iteration,
                    elapsed_seconds=metrics["elapsed_seconds"],
                    budget_minutes=self.cfg.max_minutes,
                    env_steps=metrics["env_steps"],
                    num_envs=sum(r.env.n for r in self.runners),
                    physical_gpu=os.getenv("HANDMIMIC_PHYSICAL_GPU"),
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
                completed_iteration = iteration
                if (
                    (iteration + 1) % self.cfg.checkpoint_every == 0
                    or iteration + 1 == self.cfg.iterations
                    or time.monotonic() - last_checkpoint >= self.cfg.wall_checkpoint_minutes * 60
                ):
                    self.save(iteration)
                    last_checkpoint = time.monotonic()
                if self.cfg.eval_every and (iteration + 1) % self.cfg.eval_every == 0:
                    from .evaluate import evaluate

                    report = evaluate(self.cfg, self.actor, split="train", limit=3)
                    (self.run / f"eval_{iteration + 1:06d}.json").write_text(
                        json.dumps(report, indent=2)
                    )
            final_path = self.save(completed_iteration, self.run / "final.pt")
            self.save(completed_iteration)
            (self.run / "training_result.json").write_text(
                json.dumps(
                    dict(
                        completed=True,
                        iteration=completed_iteration,
                        elapsed_seconds=time.monotonic() - training_started,
                        budget_minutes=self.cfg.max_minutes,
                        checkpoint=str(final_path),
                        physical_gpu=os.getenv("HANDMIMIC_PHYSICAL_GPU"),
                    ),
                    indent=2,
                )
            )
        finally:
            self.writer.close()
            for r in self.runners:
                r.env.close()
