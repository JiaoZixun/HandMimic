"""Configuration deliberately separate from historical A/G/C experiments."""

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


@dataclass
class TwoStageConfig:
    functional_cache: str = "artifacts/functional_contact_002_palmar_v2_20261116"
    cache: str = "artifacts/two_stage_contact_002_v1"
    reference_cache: str = "artifacts/object_reference_002_v3"
    hand: str = "inspire"
    stage: str = "A"
    stage_a_checkpoint: str | None = None
    handover_pool: str | None = None
    device: str = "cuda:0"
    backend: str = "warp"
    seed: int = 1729
    run_dir: str = "runs/two_stage_contact_A"
    dt: float = 0.02
    substeps: int = 4
    num_envs: int = 256
    iterations: int = 500
    collect_steps: int = 64
    hidden: int = 256
    history: int = 3
    batch_size: int = 256
    replay_capacity: int = 32768
    wm_updates: int = 8
    wm_window: int = 8
    imagination_horizon: int = 4
    warmup_iterations: int = 4
    lr: float = 0.0002
    gamma: float = 0.9960079893439915
    gae_lambda: float = 0.95
    ppo_epochs: int = 4
    ppo_clip: float = 0.2
    entropy_weight: float = 0.001
    value_weight: float = 0.5
    stage_b_method: str = "ppo"
    near_feedback: bool = True
    near_distance: float = 0.025
    probe_probability: float = 0.15
    probe_steps: int = 6
    snapshot_capacity: int = 2048
    full_episode_probability: float = 0.25
    release_mode: str = "direct"
    assistance_seconds: float = 1.0
    assistance_force_limit: float = 2.0
    assistance_torque_limit: float = 0.1
    assistance_stiffness: float = 100.0
    assistance_damping: float = 5.0
    patch_samples: int = 16
    patch_radius: float = 0.015
    patch_threshold: float = 0.35
    minimum_patch_frames: int = 3
    candidate_mode: str = "functional"
    max_mapping_distance: float = 0.02
    contact_normal_cosine: float = 0.25
    handover_seconds: float = 0.12
    contact_min_weight: float = 0.02
    max_relative_speed: float = 0.05
    max_wrist_speed: float = 0.10
    max_joint_speed: float = 0.8
    max_penetration: float = 0.002
    max_peak_load_weight: float = 4.0
    max_impulse_weight_seconds: float = 0.08
    closure_margin: float = 0.03
    lift_clearance: float = 0.012
    max_slip: float = 0.05
    certify_seconds: float = 0.12
    hold_seconds: float = 2.0
    terminal_hold_seconds: float = 0.4
    episode_seconds: float = 14.0
    bearing_loss_seconds: float = 0.30
    success_reward: float = 15.0
    failure_cost: float = 8.0
    validation_every: int = 25
    intervention_every: int = 25
    paired_loss_weight: float = 0.2
    checkpoint_every: int = 25
    validation_pairs: int = 16
    min_informative_pairs: int = 8
    min_action_accuracy: float = 0.75
    max_wm_baseline_ratio: float = 1.0
    eval_trials: int = 3
    adapter_steps: int = 1500

    def validate(self):
        if self.hand != "inspire":
            raise ValueError(
                "first-round physics supports Inspire; other hands have data interfaces only"
            )
        if self.stage not in ("A", "B") or self.backend not in ("native", "warp"):
            raise ValueError("invalid stage/backend")
        if self.stage == "B" and (not self.stage_a_checkpoint or not self.handover_pool):
            raise ValueError("B requires an actual stage-A checkpoint and handover pool")
        if self.stage_b_method not in ("ppo", "imagination", "hybrid"):
            raise ValueError("invalid stage-B method")
        if self.release_mode not in ("direct", "decay"):
            raise ValueError("release_mode must be direct or decay")
        if self.candidate_mode not in ("functional", "strict", "shuffled", "union"):
            raise ValueError("unknown E0 candidate representation")
        for name in (
            "dt",
            "substeps",
            "num_envs",
            "iterations",
            "collect_steps",
            "batch_size",
            "wm_window",
            "wm_updates",
            "imagination_horizon",
            "patch_samples",
            "minimum_patch_frames",
            "validation_every",
            "intervention_every",
            "checkpoint_every",
            "snapshot_capacity",
            "handover_seconds",
            "assistance_seconds",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.imagination_horizon > self.wm_window or self.wm_window > self.collect_steps:
            raise ValueError("require imagination_horizon <= wm_window <= collect_steps")
        if self.replay_capacity < self.collect_steps * self.num_envs:
            raise ValueError("replay must hold a complete collection")
        if not 0 < self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("invalid discount/GAE")
        for name in ("probe_probability", "full_episode_probability", "min_action_accuracy"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"invalid probability: {name}")
        if (
            min(
                self.assistance_force_limit,
                self.assistance_torque_limit,
                self.assistance_stiffness,
                self.assistance_damping,
            )
            < 0
        ):
            raise ValueError("assistance parameters must be nonnegative")
        if self.episode_seconds <= self.hold_seconds or self.adapter_steps < 1:
            raise ValueError("invalid episode/adapter settings")
        return self

    @classmethod
    def load(cls, path, **overrides):
        values = yaml.safe_load(Path(path).read_text()) or {}
        return cls(**(values | {k: v for k, v in overrides.items() if v is not None})).validate()

    def save(self, path):
        Path(path).write_text(yaml.safe_dump(asdict(self), sort_keys=False))
