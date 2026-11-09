"""Online physics replay, causal WM supervision, target-critic TD(lambda) and BPTT."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from .data.object_reference import ObjectReferenceLibrary
from .envs.physics import HandObjectEnv
from .models import WorldModel
from .models.object_policy import ObjectActor, ObjectCritic
from .object_runner import ObjectRunner
from .object_task import (
    TASK_DIM,
    LATCH,
    BEARING,
    BearingEstimator,
    ObjectRewards,
    features,
    physical_bearing,
    update_task,
)
from .replay import BatchedReplay
from .schema import OBJECT_CHECKPOINT_VERSION, object_metadata, check_object_checkpoint
from .interventions import collect_interventions, paired_response_loss, response_report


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


def lambda_targets(reward, done, value, gamma, lam):
    result = torch.empty_like(reward)
    tail = value[-1]
    for i in range(len(reward) - 1, -1, -1):
        tail = reward[i] + gamma * (1 - done[i].to(reward.dtype)) * (
            (1 - lam) * value[i] + lam * tail
        )
        result[i] = tail
    return result


class ObjectTrajectoryTrainer:
    def __init__(self, cfg):
        self.cfg = cfg
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("high")
        self.device = torch.device(cfg.device)
        self.lib = ObjectReferenceLibrary(
            cfg.paths.cache,
            "train",
            cfg.device,
            cfg.dt,
            cfg.grasp_buffer_seconds,
            cfg.object_id,
        )
        latest_finish = (
            cfg.grasp_buffer_seconds
            + (self.lib.lengths - 1) * cfg.dt
            + cfg.hold_seconds
        )
        if latest_finish.max().item() > cfg.episode_seconds:
            raise ValueError(
                "grasp buffer, object trajectory, and terminal hold exceed episode_seconds"
            )
        self.wm = WorldModel(
            cfg.hidden,
            cfg.dt,
            "contact_rigid",
            cfg.substeps,
            projected_friction=True,
            smooth_actions=True,
        ).to(cfg.device)
        self.wm.interaction.configure_sdf(
            self.lib.object_dir / "geometry_v2.npz", cfg.device
        )
        if cfg.compile_world_model:
            self.wm.enable_compile(cfg.compile_mode)
        self.actor = ObjectActor(cfg.hidden, cfg.history, 4).to(cfg.device)
        self.critic = ObjectCritic(cfg.hidden, cfg.history, 4).to(cfg.device)
        self.target_critic = deepcopy(self.critic).eval()
        self.estimator = BearingEstimator().to(cfg.device)
        self.ow = torch.optim.Adam(self.wm.parameters(), lr=cfg.lr_wm)
        self.oa = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor, betas=(0.9, 0.95))
        self.oc = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)
        self.oe = torch.optim.Adam(self.estimator.parameters(), lr=cfg.lr_wm)
        self.runner = ObjectRunner(cfg, self.lib, cfg.num_envs)
        self.replay = BatchedReplay(
            cfg.num_envs,
            cfg.replay_steps,
            cfg.device,
            task_dim=TASK_DIM,
            feature_fn=features,
            stage_columns=(BEARING, LATCH),
            version=6,
        )
        self.replay.bind(self.runner.world_ids, self.runner.context, self.runner.geometry)
        self.reward = ObjectRewards(cfg, self.lib)
        self.run = Path(cfg.run_dir)
        self.run.mkdir(parents=True, exist_ok=True)
        cfg.save(self.run / "config.yaml")
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], text=True
        ).strip()
        source_files = (
            "src/handmimic/data/object_reference.py",
            "src/handmimic/object_task.py",
            "src/handmimic/object_runner.py",
            "src/handmimic/object_trainer.py",
            "src/handmimic/models/object_policy.py",
        )
        (self.run / "git_revision.json").write_text(
            json.dumps(
                dict(
                    revision=revision,
                    source_sha256={
                        name: hashlib.sha256((Path(__file__).resolve().parents[2] / name).read_bytes()).hexdigest()
                        for name in source_files
                    },
                ),
                indent=2,
            )
        )
        (self.run / "data_manifest.json").write_text(
            json.dumps(
                dict(
                    object_id=self.lib.object_id,
                    training_clips=[
                        dict(
                            source_id=clip["source_id"],
                            cache_path=path,
                            sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                            label_source=clip["label_source"],
                            label_sha256=clip["label_sha256"],
                        )
                        for clip, path in zip(self.lib.clips, self.lib.paths)
                    ],
                    validation_cache=str(Path(cfg.paths.cache) / "val"),
                    test_cache=str(Path(cfg.paths.cache) / "test"),
                    physical_gpu=os.getenv("HANDMIMIC_PHYSICAL_GPU") if self.device.type == "cuda" else None,
                ),
                indent=2,
            )
        )
        self.writer = SummaryWriter(str(self.run / "tb"))
        self.start = 0
        self.actor_updates = 0
        self.horizon = min(8, cfg.horizon)
        self.carry_ready = False
        self.response_env = None
        self.pairs = []
        self.validation_pairs = []
        self.last_validation = {}
        self.last_action_trust = 0.0

    def wm_update(self, iteration):
        metrics = {}
        for _ in range(self.cfg.wm_updates):
            b = self.replay.sample(
                self.cfg.wm_batch_size or self.cfg.batch_size, self.cfg.wm_window, self.device
            )
            loss, terms = self.wm.window_loss(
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
            if self.pairs:
                response = paired_response_loss(self.wm, random.choice(self.pairs))
                loss = loss + self.cfg.response_weight * response
                terms["paired_response_loss"] = response.detach()
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite object WM loss")
            self.ow.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.wm.parameters(), 1.0)
            self.ow.step()
            labels = physical_bearing(
                dict(
                    normal_load=b["normal_load"][0],
                    impulse=b["impulse"][0],
                    slip=b["slip"][0],
                    clearance=b["clearance"][0],
                    opposed=b["opposed"][0],
                    weight=b["weight"][0],
                    dt=self.cfg.dt,
                )
            ).detach()
            logits = self.estimator.logits(b["states"][0], b["states"][1])
            # Balanced calibration protects an all-negative estimator from missing rare bearing.
            weight = 1 + 9 * labels
            estimate_loss = (
                F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * weight
            ).mean()
            self.oe.zero_grad(set_to_none=True)
            estimate_loss.backward()
            self.oe.step()
            terms["evidence_loss"] = estimate_loss.detach()
            metrics = {k: float(v) for k, v in terms.items()}
        if iteration % self.cfg.response_every == 0:
            metrics.update(self.collect_pairs())
        if iteration % self.cfg.validation_every == 0:
            metrics.update(self.validate_world())
        return metrics

    @torch.no_grad()
    def collect_pairs(self):
        # Entire source clips are held out. Same-state branches never cross source partitions.
        r = self.runner
        n = min(self.cfg.response_batch_size, r.n)
        if self.response_env is None:
            self.response_env = HandObjectEnv(
                self.lib.object_dir / "scene.xml",
                n,
                self.cfg.backend,
                self.cfg.device,
                self.cfg.dt,
                self.cfg.substeps,
                smooth_actions=True,
            )
        result = {}
        for validation in (False, True):
            eligible = ((r.ids % 5 == 0) == validation).nonzero().flatten()
            if len(eligible) < n:
                continue
            # Include loaded and free states without assigning invented physical labels.
            load = r.last_info["normal_load"][eligible, :6].sum(-1)
            half = min(n // 2, len(eligible))
            order = torch.argsort(load, descending=True)[:half]
            extra = torch.randperm(len(eligible), device=self.device)[: n - half]
            ids = eligible[torch.cat((order, extra))]
            data = collect_interventions(
                self.response_env,
                r.env.snapshot(ids),
                r.geometry[ids],
                r.context[ids],
                self.cfg.response_steps,
            )
            data["source_clip"] = r.ids[ids].clone()
            pool = self.validation_pairs if validation else self.pairs
            pool.append(data)
            del pool[:-4]
            result["validation_pair_groups" if validation else "training_pair_groups"] = (
                len(pool) * n
            )
        return result

    @torch.no_grad()
    def validate_world(self):
        from .diagnostics import dynamics_report

        metrics = {}
        reports = {}
        accepted = 0
        for horizon in (1, 4, 8, 16, 32):
            if horizon > self.cfg.horizon and horizon > 8:
                continue
            try:
                b = self.replay.sample(
                    min(256, self.cfg.batch_size), horizon, self.device, validation=True
                )
            except ValueError:
                continue
            # Diagnostic group columns for legacy reporter are explicitly translated.
            b["tasks"] = torch.stack((b["tasks"][..., BEARING], b["tasks"][..., LATCH]), -1)
            report = dynamics_report(self.wm, b, (horizon,))["horizons"][str(horizon)]
            reports[str(horizon)] = report
            all_error = report["all"]["normalized_error"]
            metrics[f"validation_error_{horizon}"] = all_error
            if all_error < self.cfg.max_model_error:
                accepted = max(accepted, horizon)
        trust = []
        response_reports = []
        for pair in self.validation_pairs:
            response = response_report(self.wm, pair)
            response_reports.append(response)
            for v in response.values():
                if v["informative_count"]:
                    trust.append(v["direction_accuracy"])
        self.last_action_trust = sum(trust) / len(trust) if trust else 0.0
        # Missing/inaccurate contact response limits imagination, never rescales rewards.
        self.horizon = max(
            1, min(accepted or 4, 8 if self.last_action_trust < 0.8 else self.cfg.horizon)
        )
        self.last_validation = dict(
            horizons=reports,
            paired_response=response_reports,
            action_trust=self.last_action_trust,
            missing_bearing=not any(v.get("bearing", {}).get("count", 0) for v in reports.values()),
        )
        (self.run / "wm_validation.json").write_text(json.dumps(self.last_validation, indent=2))
        metrics.update(
            imagination_horizon=self.horizon, action_response_trust=self.last_action_trust
        )
        return metrics

    def critic_update(self):
        window = min(self.cfg.critic_window, self.cfg.wm_window)
        b = self.replay.sample(
            self.cfg.actor_batch_size or self.cfg.batch_size,
            window,
            self.device,
            history=self.cfg.history,
        )
        clip = b["clip"]
        geometry = b["geometry"]
        histories = [b["history"]]
        for i in range(window):
            histories.append(
                torch.cat(
                    (
                        histories[-1][:, 1:],
                        features(b["states"][i + 1], b["tasks"][i + 1])[:, None],
                    ),
                    1,
                )
            )
        with torch.no_grad():
            values = []
            for i in range(window):
                goals = self.lib.goals(b["states"][i + 1], clip, b["tasks"][i + 1])
                values.append(self.target_critic(histories[i + 1], goals, geometry))
            targets = lambda_targets(
                b["reward"], b["done"], torch.stack(values), self.cfg.gamma, self.cfg.gae_lambda
            )
        predictions = []
        for i in range(window):
            predictions.append(
                self.critic(
                    histories[i], self.lib.goals(b["states"][i], clip, b["tasks"][i]), geometry
                )
            )
        error = F.smooth_l1_loss(torch.stack(predictions), targets, reduction="none")
        age = torch.exp(-b["age"] / max(1, self.cfg.replay_steps))
        loss = (error * age[None]).mean()
        self.oc.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.oc.step()
        with torch.no_grad():
            for t, p in zip(self.target_critic.parameters(), self.critic.parameters()):
                t.lerp_(p, self.cfg.target_critic_tau)
        return float(loss.detach())

    def actor_update(self):
        b = self.replay.sample(
            self.cfg.actor_batch_size or self.cfg.batch_size,
            1,
            self.device,
            history=self.cfg.history,
        )
        state, task = b["states"][0].detach(), b["tasks"][0].detach()
        history = b["history"].detach()
        geometry = b["geometry"]
        context = b["context"]
        ids = b["clip"]
        old_info = dict(
            b["previous_info"],
            opposed=b["opposed"][0] * 0,
            penetration=b["penetration"][0] * 0,
            dt=self.cfg.dt,
        )
        survival = state.new_ones(len(state))
        objective = state.new_zeros(len(state))
        with frozen(self.wm, self.estimator, self.critic):
            for h in range(self.horizon):
                goals = self.lib.goals(state, ids, task)
                action = self.actor(history, goals, geometry)
                nxt, info = self.wm.step(state, action, context, geometry, True)
                evidence = (
                    physical_bearing(info)
                    if self.cfg.clock_evidence == "physics_diagnostic"
                    else self.estimator(state, nxt)
                )
                memory = update_task(nxt, task, evidence, self.lib, ids, self.cfg.dt)
                value, alive, terms = self.reward.transition(
                    state, nxt, task, memory, ids, geometry, old_info, info, action, imagined=True
                )
                objective = objective + self.cfg.gamma**h * survival * value
                survival = survival * alive
                history = torch.cat((history[:, 1:], features(nxt, memory)[:, None]), 1)
                state, task, old_info = nxt, memory, info
            objective = objective + self.cfg.gamma**self.horizon * survival * self.critic(
                history, self.lib.goals(state, ids, task), geometry
            )
            loss = -objective.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite object BPTT loss")
            self.oa.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            if not torch.isfinite(norm):
                raise FloatingPointError("nonfinite object Actor gradient")
            self.oa.step()
        self.actor_updates += 1
        return dict(actor_loss=float(loss.detach()), actor_grad=float(norm))

    def save(self, iteration, path=None):
        path = Path(path or self.run / "latest.pt")
        ckpt = dict(
            version=OBJECT_CHECKPOINT_VERSION,
            schema=object_metadata(),
            iteration=iteration,
            config=asdict(self.cfg),
            library=self.lib.paths,
            library_fingerprint={
                p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in self.lib.paths
            },
            horizon=self.horizon,
            actor_updates=self.actor_updates,
            torch_rng=torch.get_rng_state(),
            numpy_rng=np.random.get_state(),
            python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
            **{
                k: getattr(self, k).state_dict()
                for k in (
                    "wm",
                    "actor",
                    "critic",
                    "target_critic",
                    "estimator",
                    "ow",
                    "oa",
                    "oc",
                    "oe",
                )
            },
        )
        temp = path.with_suffix(".tmp")
        torch.save(ckpt, temp)
        temp.replace(path)
        return path

    def resume(self, path):
        d = torch.load(path, map_location=self.device, weights_only=False)
        check_object_checkpoint(d)
        if d["library_fingerprint"] != {
            p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in self.lib.paths
        }:
            raise ValueError("resume reference fingerprints changed")
        for k in ("wm", "actor", "critic", "target_critic", "estimator", "ow", "oa", "oc", "oe"):
            getattr(self, k).load_state_dict(d[k])
        torch.set_rng_state(d["torch_rng"].cpu())
        np.random.set_state(d["numpy_rng"])
        random.setstate(d["python_rng"])
        if d["cuda_rng"] is not None:
            torch.cuda.set_rng_state(d["cuda_rng"].cpu(), self.device)
        self.start = d["iteration"] + 1
        self.horizon = d["horizon"]
        self.actor_updates = d["actor_updates"]

    def train(self):
        if self.start == 0:
            self.save(-1, self.run / "initial.pt")
        started = time.monotonic()
        completed = self.start - 1
        try:
            for iteration in range(self.start, self.cfg.iterations):
                if self.cfg.max_minutes and time.monotonic() - started >= self.cfg.max_minutes * 60:
                    break
                tick = time.monotonic()
                metrics = self.runner.collect(
                    self.actor, self.estimator, self.reward, self.replay, iteration
                )
                metrics["collect_seconds"] = time.monotonic() - tick
                wm_started = time.monotonic()
                metrics.update(self.wm_update(iteration))
                metrics["wm_seconds"] = time.monotonic() - wm_started
                actor_started = time.monotonic()
                if iteration >= self.cfg.warmup_iterations:
                    metrics["critic_loss"] = self.critic_update()
                    for _ in range(self.cfg.actor_updates):
                        metrics.update(self.actor_update())
                metrics["actor_critic_seconds"] = time.monotonic() - actor_started
                metrics.update(
                    iteration=iteration,
                    seconds=time.monotonic() - tick,
                    elapsed_seconds=time.monotonic() - started,
                    env_steps=(iteration + 1) * self.cfg.collect_steps * self.cfg.num_envs,
                    imagination_horizon=self.horizon,
                    effective_actor_updates=self.actor_updates,
                )
                print(json.dumps(metrics), flush=True)
                with (self.run / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps(metrics) + "\n")
                tmp = self.run / "progress.tmp"
                tmp.write_text(json.dumps(metrics, indent=2))
                tmp.replace(self.run / "progress.json")
                for k, v in metrics.items():
                    self.writer.add_scalar(k, v, iteration)
                completed = iteration
                if (iteration + 1) % self.cfg.checkpoint_every == 0:
                    self.save(iteration)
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
                    env_steps_per_second=(
                        (iteration - self.start + 1)
                        * self.cfg.collect_steps
                        * self.cfg.num_envs
                        / max(time.monotonic() - started, 1e-6)
                    ),
                        checkpoint=str(final),
                    ),
                    indent=2,
                )
            )
        finally:
            self.writer.close()
            self.runner.env.close()
            if self.response_env is not None:
                self.response_env.close()
