"""Online physics replay, causal WM supervision, target-critic TD(lambda) and BPTT."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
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
from .models.endpoint_policy import (
    EndpointPolicy, EndpointCritic, adapter_demo_loss, initialize_inspire_adapter, smooth_targets,
    targets_to_action,
)
from .object_runner import ObjectRunner
from .object_task import (
    TASK_DIM,
    LATCH,
    BEARING,
    BearingEstimator,
    ObjectRewards,
    features,
    update_task,
)
from .endpoint_task import (
    ENDPOINT_TASK_DIM, EndpointRewards, contact_absence_step, endpoint_features, update_endpoint_task,
)
from .replay import BatchedReplay
from .schema import (
    OBJECT_CHECKPOINT_VERSION, object_metadata, check_object_checkpoint,
    ENDPOINT_CHECKPOINT_VERSION, endpoint_metadata, check_endpoint_checkpoint,
)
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


def actor_update_allowed(contact_trust_min, last_action_trust):
    """A disabled gate always passes; missing trust waits for the existing validation."""
    return contact_trust_min <= 0 or (
        last_action_trust is not None and last_action_trust >= contact_trust_min
    )


class ObjectTrajectoryTrainer:
    def __init__(self, cfg):
        self.cfg = cfg
        if getattr(cfg, "allow_tf32", True):
            # Same-version speedup used by large SuperMimic-style MLP training.
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.endpoint_mode = cfg.task == "endpoint_trajectory"
        self.feature_fn = endpoint_features if self.endpoint_mode else features
        self.update_task_fn = update_endpoint_task if self.endpoint_mode else update_task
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
            require_fixed_intent=self.endpoint_mode,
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
        self.adapter_demos = None
        if self.endpoint_mode:
            self.actor = EndpointPolicy(cfg.hidden, cfg.history, 4).to(cfg.device)
            demos = self.lib.adapter_demonstrations()
            self.adapter_demos = None if demos is None else tuple(x.to(cfg.device) for x in demos)
            self.adapter_init_loss = initialize_inspire_adapter(
                self.actor, cfg.device, samples=16384, steps=1500, seed=cfg.seed + 1729,
                demos=self.adapter_demos,
            )
            self.critic = EndpointCritic(cfg.hidden, cfg.history, 4).to(cfg.device)
            if cfg.endpoint_shared_checkpoint:
                shared = torch.load(cfg.endpoint_shared_checkpoint, map_location=cfg.device, weights_only=False)
                check_endpoint_checkpoint(shared)
                self.actor.shared.load_state_dict({
                    name.removeprefix("shared."): value for name, value in shared["actor"].items()
                    if name.startswith("shared.")
                })
                self.critic.load_state_dict(shared["critic"])
            if cfg.endpoint_adapter_only:
                self.actor.freeze_shared()
                self.critic.requires_grad_(False)
        else:
            self.actor = ObjectActor(cfg.hidden, cfg.history, 4).to(cfg.device)
            self.critic = ObjectCritic(cfg.hidden, cfg.history, 4).to(cfg.device)
        self.target_critic = deepcopy(self.critic).eval()
        self.estimator = BearingEstimator().to(cfg.device)
        fused = dict(fused=True) if self.device.type == "cuda" else {}
        self.ow = torch.optim.Adam(self.wm.parameters(), lr=cfg.lr_wm, **fused)
        # The adapter is a morphology-specific map. It is trained only by FK consistency,
        # so the shared endpoint actor transfers by swapping the adapter.
        actor_params = (
            self.actor.shared.parameters() if self.endpoint_mode else self.actor.parameters()
        )
        self.oa = torch.optim.Adam(
            (p for p in actor_params if p.requires_grad), lr=cfg.lr_actor, betas=(0.9, 0.95), **fused
        )
        self.ok = (
            torch.optim.Adam(self.actor.adapter.parameters(), lr=cfg.lr_actor, **fused)
            if self.endpoint_mode else None
        )
        self.oc = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic, **fused)
        self.oe = torch.optim.Adam(self.estimator.parameters(), lr=cfg.lr_wm, **fused)
        self.runner = ObjectRunner(cfg, self.lib, cfg.num_envs)
        self.replay = BatchedReplay(
            cfg.num_envs,
            cfg.replay_steps,
            cfg.device,
            task_dim=ENDPOINT_TASK_DIM if self.endpoint_mode else TASK_DIM,
            feature_fn=self.feature_fn,
            stage_columns=(BEARING, LATCH),
            version=8 if self.endpoint_mode else 6,
        )
        self.replay.bind(self.runner.world_ids, self.runner.context, self.runner.geometry)
        self.reward = EndpointRewards(cfg, self.lib) if self.endpoint_mode else ObjectRewards(cfg, self.lib)
        self.run = Path(cfg.run_dir)
        self.run.mkdir(parents=True, exist_ok=True)
        cfg.save(self.run / "config.yaml")
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], text=True
        ).strip()
        source_files = (
            "src/handmimic/data/object_reference.py",
            "src/handmimic/data/contact_intent.py",
            "src/handmimic/data/contact_regions.py",
            "src/handmimic/endpoint_task.py",
            "src/handmimic/object_task.py",
            "src/handmimic/object_runner.py",
            "src/handmimic/object_trainer.py",
            "src/handmimic/models/object_policy.py",
            "src/handmimic/models/endpoint_policy.py",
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
                            intent_mode="contact_to_carry_intersection" if self.endpoint_mode else None,
                            fixed_intent_score=float(self.lib.fixed_intent_score[index]) if self.endpoint_mode else None,
                            fixed_intent_source_time=self.lib.fixed_intent_source_time[index].tolist() if self.endpoint_mode else None,
                            fixed_intent_source_frames=self.lib.fixed_intent_source_frames[index].tolist() if self.endpoint_mode else None,
                            fixed_intent_surface_count=self.lib.fixed_intent_surface_count[index].tolist() if self.endpoint_mode else None,
                        )
                        for index, (clip, path) in enumerate(zip(self.lib.clips, self.lib.paths))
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
        self.best_validation_score = None
        self.best_validation_iteration = None
        self.horizon = min(8, cfg.horizon)
        self.carry_ready = False
        self.response_env = None
        self.pairs = []
        self.validation_pairs = []
        self.last_validation = {}
        self.last_action_trust = 0.0
        self.gradient_sources = None
        if self.endpoint_mode:
            with (self.run / "adapter_initialization.json").open("w") as stream:
                json.dump(dict(method="reachable_random_Inspire_FK_supervision", samples=16384,
                               updates=1500, final_loss=self.adapter_init_loss), stream, indent=2)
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

    def goals(self, state, ids, task):
        return self.lib.endpoint_goals(state, ids, task) if self.endpoint_mode else self.lib.goals(state, ids, task)

    def hand_reference(self, state, ids):
        if not self.endpoint_mode:
            return None
        current = self.feature_fn(state, self.runner.task.new_zeros(len(state), self.runner.task.shape[-1]))
        return self.lib.hand_reference_at(ids, current[:, :24])

    def actor_step(self, history, goals, geometry, state, reference=None):
        if self.endpoint_mode:
            action, targets, endpoints = self.actor.act(history, goals, geometry, state, reference)
            return action, targets, endpoints
        return self.actor(history, goals, geometry), None, None

    def update_memory(self, state, task, evidence, ids):
        options = dict(certify_seconds=self.cfg.certify_steps * self.cfg.dt) if self.endpoint_mode else {}
        return self.update_task_fn(state, task, evidence, self.lib, ids, self.cfg.dt, **options)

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
            labels = self.reward.bearing(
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
                        self.feature_fn(b["states"][i + 1], b["tasks"][i + 1])[:, None],
                    ),
                    1,
                )
            )
        with torch.no_grad():
            values = []
            for i in range(window):
                goals = self.goals(b["states"][i + 1], clip, b["tasks"][i + 1])
                values.append(self.target_critic(histories[i + 1], goals, geometry))
            targets = lambda_targets(
                b["reward"], b["done"], torch.stack(values), self.cfg.gamma, self.cfg.gae_lambda
            )
        predictions = []
        for i in range(window):
            predictions.append(
                self.critic(
                    histories[i], self.goals(b["states"][i], clip, b["tasks"][i]), geometry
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
        if self.endpoint_mode:
            return self.validate_endpoint_gradient()
        source = self.gradient_sources
        n, groups = len(source["clip"]), len(CONTROL_NAMES)
        from .object_runner import empty_info
        with torch.enable_grad(), frozen(self.wm, self.estimator, self.critic, self.actor):
            state, task = source["states"], source["task"]
            base = self.actor_step(source["history"], self.goals(state, source["clip"], task), source["geometry"], state)[0].detach()
            differentiable_action = base.clone().requires_grad_()
            previous = empty_info(state, source["context"], self.cfg.dt)
            objective, survival = state.new_zeros(n), state.new_ones(n)
            for index in range(self.cfg.response_steps):
                predicted, info = self.wm._step(state, differentiable_action, source["context"], source["geometry"], True)
                memory = self.update_memory(predicted, task, self.reward.bearing(info), source["clip"])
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
            from .rewards import failure
            previous = empty_info(state, source["context"].repeat(groups, 1), self.cfg.dt)
            for index in range(self.cfg.response_steps):
                nxt, info = self.response_env.step(actions)
                memory = self.update_memory(nxt, task, self.runner.bearing(info).float(), clip)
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

    def validate_endpoint_gradient(self):
        """Compare +/- endpoint perturbations through the same adapter and PD targets."""
        source = self.gradient_sources
        n, groups = len(source["clip"]), len(CONTROL_NAMES)
        from .object_runner import empty_info
        from .rewards import failure

        scale = source["states"].new_tensor([0.01] * 18 + [0.08] * 6)
        with torch.enable_grad(), frozen(self.wm, self.estimator, self.critic, self.actor):
            state, task = source["states"], source["task"]
            base = self.actor.shared(source["history"], self.goals(state, source["clip"], task),
                                     source["geometry"],
                                     self.lib.hand_reference_at(source["clip"], source["history"][:, -1, :24])).detach()
            perturbation = torch.zeros_like(base, requires_grad=True)
            history = source["history"]
            objective, alive = state.new_zeros(n), state.new_ones(n)
            previous = empty_info(state, source["context"], self.cfg.dt)
            for step in range(self.cfg.response_steps):
                action, targets = self.actor.execute(
                    state, base + scale * perturbation, history,
                    self.goals(state, source["clip"], task))
                nxt, info = self.wm.step(state, action, source["context"], source["geometry"], True, targets)
                memory = self.update_memory(nxt, task, self.reward.bearing(info), source["clip"])
                value, continuation, _ = self.reward.transition(
                    state, nxt, task, memory, source["clip"], source["geometry"], previous,
                    info, action, imagined=True)
                objective = objective + self.cfg.gamma**step * alive * value
                alive = alive * continuation
                state, task, previous = nxt, memory, info
                history = torch.cat((history[:, 1:], self.feature_fn(nxt, memory)[:, None]), 1)
            gradient = torch.autograd.grad(objective.sum(), perturbation)[0]
            norm = gradient.norm(dim=-1, keepdim=True)
            direction = gradient / norm.clamp_min(1e-8)
        with torch.no_grad():
            self.response_env.restore({
                k: v.repeat(groups, *([1] * (v.ndim - 1))) for k, v in source["snapshot"].items()
            })
            state = self.response_env.state()
            task, clip = source["task"].repeat(groups, 1), source["clip"].repeat(groups)
            geometry, context = source["geometry"].repeat(groups, 1), source["context"].repeat(groups, 1)
            endpoints = base.repeat(groups, 1)
            history = source["history"].repeat(groups, 1, 1)
            endpoints[:n] += self.cfg.gradient_epsilon * direction * scale
            endpoints[n:2*n] -= self.cfg.gradient_epsilon * direction * scale
            total, alive = state.new_zeros(len(state)), state.new_ones(len(state))
            previous = empty_info(state, context, self.cfg.dt)
            for step in range(self.cfg.response_steps):
                action, targets = self.actor.execute(state, endpoints, history,
                                                     self.goals(state, clip, task))
                nxt, info = self.response_env.step_targets(targets, action)
                memory = self.update_memory(nxt, task, self.runner.bearing(info).float(), clip)
                failed = failure(nxt, clearance=info["clearance"]) | ~info["valid"]
                value, continuation, _ = self.reward.transition(
                    state, nxt, task, memory, clip, geometry, previous, info, action,
                    success=torch.zeros_like(failed), failed=failed)
                total += self.cfg.gamma**step * alive * value
                alive *= continuation
                state, task, previous = nxt, memory, info
                history = torch.cat((history[:, 1:], self.feature_fn(nxt, memory)[:, None]), 1)
            delta = total[:n] - total[n:2*n]
            informative = (norm[:, 0] > 1e-8) & torch.isfinite(delta) & (delta.abs() > 1e-6)
            report = dict(
                samples=n, informative_count=int(informative.sum()), epsilon=self.cfg.gradient_epsilon,
                parameterization="24D endpoints through shared adapter and explicit PD targets",
                endpoint_unit_scale=scale.tolist(), positive_return=total[:n].tolist(),
                negative_return=total[n:2*n].tolist(), return_difference=delta.tolist(),
                direction_accuracy=float((delta[informative] > 0).float().mean()) if informative.any() else None,
            )
            (self.run / "gradient_validation.json").write_text(json.dumps(report, indent=2))
            return dict(gradient_informative_count=report["informative_count"],
                        gradient_direction_accuracy=report["direction_accuracy"] or 0.0,
                        gradient_return_difference=float(delta.mean()))

    def actor_update(self):
        if not actor_update_allowed(self.cfg.contact_trust_min, getattr(self, "last_action_trust", None)):
            return dict(actor_skipped_trust=1)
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
        if self.endpoint_mode:
            contact_absent_steps = torch.zeros(len(state), device=state.device, dtype=torch.long)
            contact_confidence = self.reward._intent(ids)[..., 35:40]
        objective = state.new_zeros(len(state))
        with frozen(self.wm, self.estimator, self.critic):
            for h in range(self.horizon):
                goals = self.goals(state, ids, task)
                reference = self.lib.hand_reference_at(ids, history[:, -1, :24]) if self.endpoint_mode else None
                action, targets, endpoints = self.actor_step(history, goals, geometry, state, reference)
                if h == 0:
                    adapter_state, adapter_endpoints = state.detach(), endpoints.detach()
                nxt, info = self.wm.step(state, action, context, geometry, True, targets=targets)
                evidence = (
                    self.reward.bearing(info)
                    if self.cfg.clock_evidence == "physics_diagnostic"
                    else self.estimator(state, nxt)
                )
                memory = self.update_memory(nxt, task, evidence, ids)
                value, alive, terms = self.reward.transition(
                    state, nxt, task, memory, ids, geometry, old_info, info, action, imagined=True
                )
                objective = objective + self.cfg.gamma**h * survival * value
                survival = survival * alive
                if self.endpoint_mode:
                    local = self.reward.geometry.local(nxt, geometry)
                    _, edge, _ = self.reward.intent_terms(nxt, ids, local, signed=True)
                    contact_absent_steps, survival = contact_absence_step(
                        contact_absent_steps, survival, edge, contact_confidence,
                        info["normal_load"], info["weight"],
                    )
                history = torch.cat((history[:, 1:], self.feature_fn(nxt, memory)[:, None]), 1)
                state, task, old_info = nxt, memory, info
            objective = objective + self.cfg.gamma**self.horizon * survival * self.critic(
                history, self.goals(state, ids, task), geometry
            )
            loss = -objective.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite object BPTT loss")
            self.oa.zero_grad(set_to_none=True)
            loss.backward()
            # Task-return gradients reaching the adapter are discarded: the adapter is
            # trained only by FK consistency and demonstration shape.
            if self.endpoint_mode:
                self.actor.adapter.zero_grad(set_to_none=True)
            norm = torch.nn.utils.clip_grad_norm_(
                self.actor.shared.parameters() if self.endpoint_mode else self.actor.parameters(), 1.0)
            if not torch.isfinite(norm):
                raise FloatingPointError("nonfinite object Actor gradient")
            self.oa.step()
        metrics = dict(actor_loss=float(loss.detach()), actor_grad=float(norm), actor_skipped_trust=0)
        if self.ok is not None:
            # Updated after the Actor step: stepping it inside the rollout would modify
            # weights the BPTT graph still needs for backward.
            consistency, position = self.actor.adapter_consistency(adapter_state, adapter_endpoints)
            if self.adapter_demos is not None:
                pick = torch.randint(len(self.adapter_demos[0]), (len(adapter_state),), device=adapter_state.device)
                demo, _, drive = adapter_demo_loss(
                    self.actor, self.adapter_demos[0][pick], self.adapter_demos[1][pick])
                consistency = consistency + demo
                metrics["adapter_drive_error"] = float(drive.detach())
            self.ok.zero_grad(set_to_none=True)
            consistency.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.adapter.parameters(), 1.0)
            self.ok.step()
            metrics["adapter_fk_position"] = float(position.detach())
        self.actor_updates += 1
        return metrics

    def validate_endpoint(self, iteration):
        """Select checkpoints only from complete free-tabletop validation episodes."""
        from .object_evaluate import evaluate

        original_trials = self.cfg.eval_trials
        self.cfg.eval_trials = 1
        try:
            report = evaluate(
                self.cfg,
                checkpoint=self.run / "latest.pt",
                split="val",
                output=None,
            )
        finally:
            self.cfg.eval_trials = original_trials
        position = float(np.mean([x["object_position_rmse_m"] for x in report["clips"]]))
        angle = float(np.mean([x["object_rotation_rmse_rad"] for x in report["clips"]]))
        score = (
            report["transport_success_rate"],
            report["grasp_2s_success_rate"],
            -(position + 0.1 * angle),
        )
        row = dict(
            iteration=iteration,
            score=score,
            transport_success_rate=report["transport_success_rate"],
            grasp_2s_success_rate=report["grasp_2s_success_rate"],
            object_position_rmse_m=position,
            object_rotation_rmse_rad=angle,
            report=report,
        )
        with (self.run / "validation.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        if self.best_validation_score is None or score > self.best_validation_score:
            self.best_validation_score = score
            self.best_validation_iteration = iteration
            self.save(iteration, self.run / "best_val.pt")
        return dict(
            validation_transport_success=score[0],
            validation_grasp_2s_success=score[1],
            validation_position_rmse=position,
            validation_rotation_rmse=angle,
            validation_selected_iteration=self.best_validation_iteration,
        )

    def save(self, iteration, path=None):
        path = Path(path or self.run / "latest.pt")
        version = ENDPOINT_CHECKPOINT_VERSION if self.endpoint_mode else OBJECT_CHECKPOINT_VERSION
        schema = endpoint_metadata() if self.endpoint_mode else object_metadata()
        ckpt = dict(
            version=version,
            schema=schema,
            iteration=iteration,
            config=asdict(self.cfg),
            library=self.lib.paths,
            library_fingerprint={
                p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in self.lib.paths
            },
            horizon=self.horizon,
            actor_updates=self.actor_updates,
            best_validation_score=self.best_validation_score,
            best_validation_iteration=self.best_validation_iteration,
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
                    "ok",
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
        (check_endpoint_checkpoint if self.endpoint_mode else check_object_checkpoint)(d)
        if d["library_fingerprint"] != {
            p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in self.lib.paths
        }:
            raise ValueError("resume reference fingerprints changed")
        for k in ("wm", "actor", "critic", "target_critic", "estimator", "ow", "oa", "ok", "oc", "oe"):
            if k == "ok" and d.get("ok") is None:
                continue
            getattr(self, k).load_state_dict(d[k])
        torch.set_rng_state(d["torch_rng"].cpu())
        np.random.set_state(d["numpy_rng"])
        random.setstate(d["python_rng"])
        if d["cuda_rng"] is not None:
            torch.cuda.set_rng_state(d["cuda_rng"].cpu(), self.device)
        self.start = d["iteration"] + 1
        self.horizon = d["horizon"]
        self.actor_updates = d["actor_updates"]
        self.best_validation_score = tuple(d["best_validation_score"]) if d.get("best_validation_score") is not None else None
        self.best_validation_iteration = d.get("best_validation_iteration")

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
                metrics["actor_skipped_trust"] = 0
                if iteration >= self.cfg.warmup_iterations:
                    metrics["critic_loss"] = 0.0 if self.cfg.endpoint_adapter_only else self.critic_update()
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
                    if (
                        self.endpoint_mode
                        and (iteration + 1) % self.cfg.endpoint_validation_every == 0
                    ):
                        metrics = self.validate_endpoint(iteration)
                        with (self.run / "metrics.jsonl").open("a") as stream:
                            stream.write(json.dumps(dict(iteration=iteration, **metrics)) + "\n")
            final = self.save(completed, self.run / "final.pt")
            if self.endpoint_mode and (self.run / "best_val.pt").exists():
                shutil.copyfile(self.run / "best_val.pt", final)
                selected = torch.load(final, map_location="cpu", weights_only=False)
                self.best_validation_iteration = selected["iteration"]
            self.save(completed)
            (self.run / "training_result.json").write_text(
                json.dumps(
                    dict(
                        completed=completed + 1 >= self.cfg.iterations,
                        iteration=completed,
                        completed_iterations=completed + 1,
                        requested_iterations=self.cfg.iterations,
                        selected_validation_iteration=self.best_validation_iteration,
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
