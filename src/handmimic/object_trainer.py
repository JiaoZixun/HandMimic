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
from .interventions import CONTROL_NAMES, collect_interventions, paired_response_loss, response_report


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
            use_affordance=cfg.use_affordance,
        )
        latest_finish = (
            cfg.grasp_timeout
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
            "src/handmimic/envs/physics.py",
            "src/handmimic/envs/control.py",
            "src/handmimic/envs/contacts.py",
            "src/handmimic/interventions.py",
            "src/handmimic/replay.py",
        )
        (self.run / "git_revision.json").write_text(
            json.dumps(
                dict(
                    revision=revision,
                    torch_version=torch.__version__,
                    torch_cuda_version=torch.version.cuda,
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
        self.gradient_sources = None
        coverage = Path(cfg.paths.affordance_cache) / str(cfg.object_id) / "train" / "coverage.json"
        if cfg.use_affordance and not coverage.exists():
            raise FileNotFoundError("prepare-affordance must report label coverage before training")
        if coverage.exists():
            report = json.loads(coverage.read_text())
            (self.run / "label_coverage.json").write_text(json.dumps(report, indent=2))
            for item in report:
                print(json.dumps(dict(label_coverage=item, use_affordance=cfg.use_affordance)), flush=True)

    def sync_time(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.monotonic()

    def diagnostic_due(self, iteration, interval):
        return iteration + 1 >= self.cfg.warmup_iterations and (iteration + 1) % interval == 0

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
            if self.pairs and iteration % self.cfg.response_fit_every == 0:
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
        return metrics

    @torch.no_grad()
    def collect_pairs(self):
        # Entire source clips are held out. Same-state branches never cross source partitions.
        r = self.runner
        n = min(self.cfg.response_batch_size, r.n)
        if self.response_env is None:
            self.response_env = HandObjectEnv(
                self.lib.object_dir / "scene.xml",
                n * len(CONTROL_NAMES),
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
            if validation:
                self.gradient_sources = dict(snapshot=r.env.snapshot(ids), states=r.env.state()[ids],
                                             task=r.task[ids].clone(), history=r.history[ids].clone(),
                                             clip=r.ids[ids].clone(), geometry=r.geometry[ids], context=r.context[ids])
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

    def validate_gradient(self):
        """Equal action displacements along/against WM gradients, in held-out physics."""
        source = self.gradient_sources
        n, groups = len(source["clip"]), len(CONTROL_NAMES)
        from .object_runner import empty_info
        with torch.enable_grad(), frozen(self.wm, self.estimator, self.critic, self.actor):
            state, task = source["states"], source["task"]
            base = self.actor(source["history"], self.lib.goals(state, source["clip"], task), source["geometry"]).detach()
            differentiable_action = base.clone().requires_grad_()
            previous = empty_info(state, source["context"], self.cfg.dt)
            objective, survival = state.new_zeros(n), state.new_ones(n)
            for index in range(self.cfg.response_steps):
                predicted, info = self.wm._step(state, differentiable_action, source["context"], source["geometry"], True)
                memory = update_task(predicted, task, physical_bearing(info), self.lib, source["clip"], self.cfg.dt)
                value, continuation, _ = self.reward.transition(
                    state, predicted, task, memory, source["clip"], source["geometry"], previous,
                    info, differentiable_action, imagined=True)
                objective = objective + self.cfg.gamma**index * survival * value
                survival = survival * continuation
                state, task, previous = predicted, memory, info
            gradient = torch.autograd.grad(objective.sum(), differentiable_action)[0]
            norm = gradient.norm(dim=-1, keepdim=True)
            direction = gradient / norm.clamp_min(1e-8)
            radius = ((1 - base.abs()) / direction.abs().clamp_min(1e-8)).amin(-1, keepdim=True)
            radius = radius.clamp(max=self.cfg.gradient_epsilon) * 0.99
        with torch.no_grad():
            snapshot = {k: v.repeat(groups, *([1] * (v.ndim - 1))) for k, v in source["snapshot"].items()}
            self.response_env.restore(snapshot)
            state = self.response_env.state()
            task = source["task"].repeat(groups, 1)
            clip = source["clip"].repeat(groups)
            geometry = source["geometry"].repeat(groups, 1)
            actions = base.repeat(groups, 1)
            actions[:n] = base + radius * direction
            actions[n:2*n] = base - radius * direction
            total = state.new_zeros(len(state))
            previous = None
            alive = torch.ones_like(total)
            from .object_runner import empty_info
            from .starts import bearing_certificate
            from .rewards import failure
            previous = empty_info(state, source["context"].repeat(groups, 1), self.cfg.dt)
            for index in range(self.cfg.response_steps):
                nxt, info = self.response_env.step(actions)
                memory = update_task(nxt, task, bearing_certificate(info).float(), self.lib, clip, self.cfg.dt)
                failed = failure(nxt, clearance=info["clearance"]) | ~info["valid"]
                value, continuation, _ = self.reward.transition(
                    state, nxt, task, memory, clip, geometry, previous, info, actions,
                    success=torch.zeros_like(failed), failed=failed)
                total += self.cfg.gamma**index * alive * value
                alive *= continuation
                state, task, previous = nxt, memory, info
            delta = total[:n] - total[n:2*n]
            informative = (norm[:, 0] > 1e-8) & torch.isfinite(delta) & (delta.abs() > 1e-6)
            report = dict(samples=n, informative_count=int(informative.sum()), epsilon=self.cfg.gradient_epsilon,
                          parameterization="equal L2 action displacements within actuator bounds", actual_radius=radius[:, 0].tolist(),
                          positive_return=total[:n].tolist(), negative_return=total[n:2*n].tolist(),
                          return_difference=delta.tolist(),
                          direction_accuracy=float((delta[informative] > 0).float().mean()) if informative.any() else None)
            (self.run / "gradient_validation.json").write_text(json.dumps(report, indent=2))
            return dict(gradient_informative_count=report["informative_count"],
                        gradient_direction_accuracy=report["direction_accuracy"] or 0.0,
                        gradient_return_difference=float(delta.mean()))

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
                tick = self.sync_time()
                metrics = self.runner.collect(
                    self.actor, self.estimator, self.reward, self.replay, iteration
                )
                metrics["collect_seconds"] = self.sync_time() - tick
                wm_started = time.monotonic()
                metrics.update(self.wm_update(iteration))
                metrics["wm_seconds"] = self.sync_time() - wm_started
                diagnostic_started = time.monotonic()
                if self.diagnostic_due(iteration, self.cfg.response_every):
                    pair_started = time.monotonic()
                    metrics.update(self.collect_pairs())
                    metrics["response_collect_seconds"] = self.sync_time() - pair_started
                if self.diagnostic_due(iteration, self.cfg.validation_every):
                    metrics.update(self.validate_world())
                if self.gradient_sources is not None and self.diagnostic_due(iteration, self.cfg.gradient_every):
                    metrics.update(self.validate_gradient())
                metrics["diagnostic_seconds"] = self.sync_time() - diagnostic_started
                actor_started = time.monotonic()
                if iteration >= self.cfg.warmup_iterations:
                    metrics["critic_loss"] = self.critic_update()
                    for _ in range(self.cfg.actor_updates):
                        metrics.update(self.actor_update())
                metrics["actor_critic_seconds"] = self.sync_time() - actor_started
                metrics.update(
                    iteration=iteration,
                    seconds=time.monotonic() - tick,
                    elapsed_seconds=time.monotonic() - started,
                    env_steps=(iteration + 1) * self.cfg.collect_steps * self.cfg.num_envs,
                    imagination_horizon=self.horizon,
                    effective_actor_updates=self.actor_updates,
                    env_steps_per_second=self.cfg.collect_steps * self.cfg.num_envs / max(time.monotonic() - tick, 1e-6),
                    cuda_memory_gb=torch.cuda.max_memory_allocated(self.device) / 2**30 if self.device.type == "cuda" else 0,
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
