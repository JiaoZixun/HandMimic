"""A: online WM/BPTT. B: fresh real PPO, optionally validated short imagination."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time

import torch
from torch.nn import functional as F

from ..models.endpoint_policy import initialize_inspire_adapter
from . import SCHEMA
from .library import ContactLibrary
from .surface import FunctionalSurface
from .policy import ContactPolicy, observation, gae, ppo_loss
from .replay import WindowReplay
from .runner import TwoStageRunner
from .task import STAGE, EVER_BORE, update_task, transition_reward, potential
from .world import ContactWorld, REGIMES, regime
from .data import sha256


def check_checkpoint(saved, cfg):
    if saved.get("schema_version") != SCHEMA or saved["config"]["hand"] != cfg.hand:
        raise ValueError("incompatible two-stage checkpoint; legacy checkpoints cannot be resumed")


def load_policy(path, cfg):
    saved = torch.load(path, map_location=cfg.device, weights_only=False)
    check_checkpoint(saved, cfg)
    if saved.get("data_manifest_sha256") != sha256(Path(cfg.cache) / "manifest.json"):
        raise ValueError("checkpoint and prepared data manifest differ")
    from .config import TwoStageConfig

    architecture = TwoStageConfig(**saved["config"])
    policy = ContactPolicy(architecture).to(cfg.device)
    policy.load_state_dict(saved["policy"])
    return policy, saved


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        random.seed(cfg.seed)
        self.run = Path(cfg.run_dir)
        if self.run.exists() and any(self.run.iterdir()):
            raise ValueError("use a new run directory; existing experiments are never overwritten")
        self.run.mkdir(parents=True, exist_ok=True)
        cfg.save(self.run / "config.yaml")
        self.lib = ContactLibrary(cfg)
        self.surface = FunctionalSurface(cfg.cache).to(cfg.device)
        self.policy = ContactPolicy(cfg).to(cfg.device)
        self.stage_a = None
        if cfg.stage == "B":
            self.stage_a, saved = load_policy(cfg.stage_a_checkpoint, cfg)
            if saved["config"]["stage"] != "A":
                raise ValueError("stage_a_checkpoint must be a stage-A policy")
            if any(
                saved["config"][k] != getattr(cfg, k) for k in ("hidden", "history", "dt", "hand")
            ):
                raise ValueError(
                    "stage A/B policy dimensions, morphology and control clock must match"
                )
            self.policy.load_state_dict(saved["policy"])
            self.stage_a.requires_grad_(False)
        else:
            # Only an explicit train command runs this calibration; prepare/check do not.
            initialize_inspire_adapter(self.policy.executor, cfg.device, steps=cfg.adapter_steps)
        self.policy.executor.requires_grad_(False)
        self.world = ContactWorld(cfg, self.surface).to(cfg.device)
        if cfg.stage == "B":
            self.world.load_state_dict(saved["world"])
        self.ow = torch.optim.Adam(self.world.parameters(), lr=cfg.lr)
        self.op = torch.optim.Adam(
            [p for p in self.policy.parameters() if p.requires_grad], lr=cfg.lr
        )
        self.runner = TwoStageRunner(cfg, self.lib, self.policy, self.surface, stage_a=self.stage_a)
        self.replay = WindowReplay(cfg.replay_capacity)
        self.validation = {}
        self.training_pairs = []
        self.counters = dict(
            real_transitions=0, imagined_transitions=0, ppo_updates=0, actor_updates=0
        )
        self.counters["intervention_transitions"] = 0
        self.counters["validation_transitions"] = 0
        root = Path(__file__).resolve().parents[3]
        files = list((root / "src/handmimic").rglob("*.py"))
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
        (self.run / "provenance.json").write_text(
            json.dumps(
                dict(
                    revision=revision,
                    source_sha256={
                        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in files
                    },
                    data_manifest_sha256=hashlib.sha256(
                        (Path(cfg.cache) / "manifest.json").read_bytes()
                    ).hexdigest(),
                    source_ids=self.lib.names,
                    physical_gpu=1,
                    config=asdict(cfg),
                ),
                indent=2,
            )
        )

    def conditions(self, batch):
        ids = batch["ids"]
        return (
            self.lib.patches[ids],
            self.lib.confidence[ids],
            self.lib.supported_mask[ids],
            self.lib.future(batch["state"], ids, batch["task"]),
        )

    def ppo_update(self, batch):
        cfg = self.cfg
        mask = batch["on_policy"]
        if not mask.any():
            return dict(ppo_samples=0)
        advantage, returns = gae(
            batch["reward"],
            batch["value"],
            batch["next_value"],
            batch["terminated"],
            batch["truncated"],
            cfg.gamma,
            cfg.gae_lambda,
        )
        # A-controller and handover boundaries are never included in B's surrogate.
        data = {k: v[mask] for k, v in batch.items()}
        adv = advantage[mask]
        adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
        ret = returns[mask]
        for _ in range(cfg.ppo_epochs):
            order = torch.randperm(len(adv), device=adv.device)
            for index in order.split(cfg.batch_size):
                b = {k: v[index] for k, v in data.items()}
                log_prob, entropy, value = self.policy.evaluate(
                    b["history"], *self.conditions(b), b["raw_action"]
                )
                loss = ppo_loss(
                    log_prob, b["log_prob"], adv[index], value, ret[index], entropy, cfg
                )
                self.op.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                self.op.step()
                self.counters["ppo_updates"] += 1
        return dict(ppo_loss=float(loss.detach()), ppo_samples=len(adv))

    def value_update(self, batch):
        data = {k: v.flatten(0, 1) for k, v in batch.items()}
        index = torch.randperm(len(data["state"]), device=data["state"].device)[
            : self.cfg.batch_size
        ]
        b = {k: v[index] for k, v in data.items()}
        with torch.no_grad():
            _, _, _, bootstrap = self.policy.sample(
                b["next_history"],
                self.lib.patches[b["ids"]],
                self.lib.confidence[b["ids"]],
                self.lib.supported_mask[b["ids"]],
                self.lib.future(b["next_state"], b["ids"], b["next_task"]),
                True,
            )
            target = b["reward"] + self.cfg.gamma * bootstrap * (~b["terminated"])
        _, _, value = self.policy.evaluate(b["history"], *self.conditions(b), b["raw_action"])
        loss = F.smooth_l1_loss(value, target)
        self.op.zero_grad(set_to_none=True)
        loss.backward()
        self.op.step()
        return float(loss.detach())

    def imagine(self):
        cfg = self.cfg
        b = self.replay.sample(cfg.batch_size, 1, cfg.device)
        state, task, history, ids, context = (
            b[k][0] for k in ("state", "task", "history", "ids", "context")
        )
        allowed = torch.tensor(
            [
                self.validation.get("regimes", {}).get(REGIMES[int(g)], {}).get("accepted", False)
                for g in b["regime"][0]
            ],
            device=state.device,
        )
        # Far A begins from the stable PD response prior. Contact imagination and
        # all B imagination require fresh held-out prediction AND action validation.
        if cfg.stage == "A":
            allowed |= (task[:, STAGE] == 0) & (b["regime"][0] == 0)
        else:
            allowed &= task[:, STAGE] == 1
        if not allowed.any():
            return dict(imagination_samples=0)
        state, task, history, ids, context = (
            x[allowed] for x in (state, task, history, ids, context)
        )
        for p in self.world.parameters():
            p.requires_grad_(False)
        try:
            objective = state.new_zeros(len(state))
            alive = state.new_ones(len(state))
            approved = torch.tensor(
                [
                    self.validation.get("regimes", {}).get(g, {}).get("accepted", False)
                    for g in REGIMES
                ],
                device=state.device,
            )
            for h in range(cfg.imagination_horizon):
                patches, confidence, support = (
                    self.lib.patches[ids],
                    self.lib.confidence[ids],
                    self.lib.supported_mask[ids],
                )
                action, _, _, _ = self.policy.sample(
                    history, patches, confidence, support, self.lib.future(state, ids, task), True
                )
                memory, targets, _ = self.policy.execute(
                    state, task, action, patches, confidence, self.lib.seed[ids]
                )
                nxt, info = self.world.step(
                    state,
                    memory,
                    targets,
                    context,
                    self.lib.geometry.expand(len(state), -1),
                    task,
                    patches,
                    confidence,
                )
                nt, events = update_task(state, nxt, task, info, self.lib, ids, cfg)
                reward, _ = transition_reward(
                    self.surface, state, nxt, task, nt, info, events, patches, confidence, cfg, True
                )
                # Recheck trust after every predicted transition. Entering an
                # unvalidated regime cannot collect its contact or bearing reward.
                phi1, terms = potential(self.surface, nxt, patches, confidence)
                info["certified_bearing"] = events["bearing"]
                group = regime(info, task[:, EVER_BORE] > 0)
                trusted = approved[group]
                if cfg.stage == "A":
                    trusted |= (group == 0) & (terms["distance"] > cfg.near_distance)
                    phi0, _ = potential(self.surface, state, patches, confidence)
                    reward = torch.where(trusted, reward, cfg.gamma * phi1 - phi0)
                else:
                    reward = reward * trusted
                objective = objective + cfg.gamma**h * alive * reward
                alive = alive * trusted * (~events["terminated"])
                if cfg.stage == "A":
                    alive = alive * (~events["handover"])
                history = torch.cat((history[:, 1:], observation(nxt, nt)[:, None]), 1)
                state, task = nxt, nt
            # Critic parameters are frozen only for the tail; derivatives through
            # its state input still train the actor.
            for p in self.policy.value.parameters():
                p.requires_grad_(False)
            for p in self.policy.value_body.parameters():
                p.requires_grad_(False)
            _, value = self.policy.encode(
                history, patches, confidence, support, self.lib.future(state, ids, task)
            )
            objective += cfg.gamma**cfg.imagination_horizon * alive * value
            loss = -objective.mean()
            self.op.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            self.op.step()
            self.counters["actor_updates"] += 1
            self.counters["imagined_transitions"] += len(state) * cfg.imagination_horizon
            return dict(imagination_loss=float(loss.detach()), imagination_samples=len(state))
        finally:
            for p in self.world.parameters():
                p.requires_grad_(True)
            for p in self.policy.value.parameters():
                p.requires_grad_(True)
            for p in self.policy.value_body.parameters():
                p.requires_grad_(True)

    def save(self, iteration):
        torch.save(
            dict(
                schema_version=SCHEMA,
                iteration=iteration,
                config=asdict(self.cfg),
                policy=self.policy.state_dict(),
                world=self.world.state_dict(),
                validation=self.validation,
                counters=self.counters,
                data_manifest_sha256=sha256(Path(self.cfg.cache) / "manifest.json"),
                optimizer_policy=self.op.state_dict(),
                optimizer_world=self.ow.state_dict(),
            ),
            self.run / "latest.pt",
        )
        self.runner.pool.save(self.run / "handovers.pt", self.lib, self.cfg)

    def train(self):
        cfg = self.cfg
        started = time.monotonic()
        try:
            for iteration in range(cfg.iterations):
                steps = [self.runner.step()[0] for _ in range(cfg.collect_steps)]
                batch = {k: torch.stack([s[k] for s in steps]) for k in steps[0]}
                self.replay.add(batch)
                self.counters["real_transitions"] += cfg.collect_steps * cfg.num_envs
                metrics = {}
                if (iteration + 1) % cfg.intervention_every == 0:
                    from .interventions import collect

                    pairs = collect(cfg, self.runner, self.policy, self.surface)
                    self.training_pairs.append(pairs)
                    del self.training_pairs[:-4]
                    self.counters["intervention_transitions"] += (
                        pairs["state"].shape[0] * pairs["state"].shape[1]
                    )
                wm_start = time.monotonic()
                for _ in range(cfg.wm_updates):
                    sample = self.replay.sample(cfg.batch_size, cfg.wm_window, cfg.device)
                    loss = self.world.loss(sample, self.lib)
                    if self.training_pairs:
                        from .interventions import paired_loss

                        pairs = random.choice(self.training_pairs)
                        loss = loss + cfg.paired_loss_weight * (
                            paired_loss(self.world, pairs, self.lib)
                            + 0.25 * self.world.loss(pairs, self.lib)
                        )
                    if not torch.isfinite(loss):
                        raise FloatingPointError("nonfinite WM loss")
                    self.ow.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.world.parameters(), 1.0)
                    self.ow.step()
                metrics.update(wm_loss=float(loss.detach()), wm_seconds=time.monotonic() - wm_start)
                actor_start = time.monotonic()
                if cfg.stage == "B" and cfg.stage_b_method in ("ppo", "hybrid"):
                    metrics.update(self.ppo_update(batch))
                else:
                    metrics["value_loss"] = self.value_update(batch)
                if iteration >= cfg.warmup_iterations and (
                    cfg.stage == "A" or cfg.stage_b_method in ("imagination", "hybrid")
                ):
                    metrics.update(self.imagine())
                if (iteration + 1) % cfg.validation_every == 0:
                    from .validation import validate

                    self.validation = validate(
                        cfg, self.policy, self.world, self.surface, self.stage_a
                    )
                    self.counters["validation_transitions"] += self.validation["real_transitions"]
                    (self.run / "wm_validation.json").write_text(
                        json.dumps(self.validation, indent=2)
                    )
                metrics.update(
                    iteration=iteration + 1,
                    actor_seconds=time.monotonic() - actor_start,
                    elapsed_seconds=time.monotonic() - started,
                    handovers=len(self.runner.pool),
                    **self.counters,
                )
                with (self.run / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps(metrics) + "\n")
                print(json.dumps(metrics), flush=True)
                if (iteration + 1) % cfg.checkpoint_every == 0:
                    self.save(iteration + 1)
            self.save(cfg.iterations)
            (self.run / "training_result.json").write_text(
                json.dumps(dict(completed=True, **self.counters), indent=2)
            )
        finally:
            self.runner.close()
