from dataclasses import asdict, dataclass, field
from pathlib import Path
import os
import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Paths:
    dataset: str = field(
        default_factory=lambda: os.getenv("DEX_YCB_DIR", "/data1/jiaozx/data/DexYCB_data")
    )
    retarget: str = field(
        default_factory=lambda: os.getenv("DEX_RETARGETING_DIR", "/data1/jiaozx/dex-retargeting")
    )
    object_assets: str = "/data1/jiaozx/DexEffect/assets/objects"
    affordance_cache: str = "artifacts/mano_object_regions_v1"
    mano_model: str = field(
        default_factory=lambda: os.getenv(
            "MANO_RIGHT_MODEL", "/data1/jiaozx/manopth/mano/models/MANO_RIGHT.pkl"
        )
    )
    cache: str = "artifacts/dexycb"
    label_cache: str = "artifacts/dexycb"


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    task: str = "contact_intent"
    seed: int = 0
    device: str = "cuda:1"
    backend: str = "warp"
    object_id: int | None = 1  # null: one geometry-conditioned WM across all prepared objects
    num_envs: int = 64
    dt: float = 0.02
    substeps: int = 10
    iterations: int = 2000
    collect_steps: int = 128
    wm_updates: int = 100
    actor_updates: int = 10
    batch_size: int = 256
    wm_window: int = 8
    horizon: int = 32
    future_frames: int = 10
    history: int = 3
    replay_capacity: int = 200000
    replay_steps: int = 512
    gpu_replay: bool = False
    hidden: int = 512
    lr_wm: float = 0.0003
    lr_actor: float = 0.0001
    lr_critic: float = 0.0003
    gamma: float = 0.99
    gae_lambda: float = 0.95
    warmup_iterations: int = 10
    ramp_iterations: int = 100
    noise: float = 0.1
    residual_scale: float = 0.3
    checkpoint_every: int = 25
    eval_every: int = 50
    max_model_error: float = 4.0
    ablation: str = "full"
    run_dir: str = "runs/default"
    max_minutes: float = 0.0
    wall_checkpoint_minutes: float = 10.0
    wm_batch_size: int | None = None
    actor_batch_size: int | None = None
    contact_trust_min: float = 0.0
    snapshot_capacity: int = 2048
    dynamic_starts: bool = True
    carry_starts: bool = True
    correct_approach: bool = True
    certify_steps: int = 6
    lift_clearance: float = 0.012
    max_slip: float = 0.05
    hold_seconds: float = 2.0
    grasp_timeout: float = 5.0
    bearing_loss_timeout: float = 0.30
    snapshot_start_probability: float = 0.50
    near_start_probability: float = 0.0
    probe_probability: float = 0.20
    probe_steps: int = 6
    probe_scale: float = 1.0
    gradient_every: int = 25
    response_every: int = 25
    validation_every: int = 25
    endpoint_validation_every: int = 50
    endpoint_adapter_only: bool = False
    endpoint_shared_checkpoint: str | None = None
    compile_world_model: bool = False
    compile_mode: str = "default"
    allow_tf32: bool = True
    profiling_every: int = 10
    model_variant: str = "contact_rigid"
    reference_time_scale: float = 1.0
    reference_max_speed: float = 0.5
    reference_max_angular_speed: float = 3.0
    task_start_clearance: float = 0.012
    grasp_buffer_seconds: float = 0.5
    episode_seconds: float = 12.0
    clock_evidence: str = "observable"
    response_batch_size: int = 32
    response_steps: int = 4
    response_weight: float = 0.2
    response_fit_every: int = 4
    gradient_epsilon: float = 0.10
    critic_window: int = 8
    target_critic_tau: float = 0.01
    success_reward: float = 15.0
    failure_cost: float = 8.0
    eval_trials: int = 3
    eval_seed: int = 1729
    sensor_noise: float = 0.0
    trajectory_training: bool = True
    use_affordance: bool = True

    def validate(self):
        if self.task not in ("contact_intent", "object_trajectory", "endpoint_trajectory"):
            raise ValueError("unknown task")
        if self.task == "endpoint_trajectory" and not self.use_affordance:
            raise ValueError("endpoint trajectory requires the fixed HOI contact-intent cache")
        if self.endpoint_adapter_only and (self.task != "endpoint_trajectory" or not self.endpoint_shared_checkpoint):
            raise ValueError("adapter-only training requires an endpoint shared checkpoint")
        if self.clock_evidence not in ("observable", "physics_diagnostic"):
            raise ValueError("unknown clock evidence source")
        if self.task in ("object_trajectory", "endpoint_trajectory"):
            if self.object_id is None or not 1 <= self.object_id <= 21:
                raise ValueError("object trajectory requires one YCB object_id in [1, 21]")
            if self.model_variant != "contact_rigid":
                raise ValueError("object and endpoint trajectories require contact_rigid")
            if self.future_frames != 4:
                raise ValueError("object trajectory uses current + 0.10/0.20/0.40 s goals")
            if self.episode_seconds <= self.hold_seconds or self.reference_time_scale < 1:
                raise ValueError("invalid object reference timing")
            if self.grasp_buffer_seconds < 0:
                raise ValueError("invalid object grasp schedule")
            if self.grasp_timeout <= 0 or self.bearing_loss_timeout <= 0:
                raise ValueError("object grasp and bearing-loss timeouts must be positive")
            if not 0 <= self.snapshot_start_probability <= 1 or not 0 <= self.probe_probability <= 1:
                raise ValueError("snapshot/probe probabilities must be in [0, 1]")
            if self.probe_steps < 1:
                raise ValueError("probe_steps must be positive")
            if self.endpoint_validation_every < 1:
                raise ValueError("endpoint validation interval must be positive")
            if (
                min(
                    self.response_steps,
                    self.response_batch_size,
                    self.critic_window,
                    self.eval_trials,
                )
                < 1
            ):
                raise ValueError("invalid response/critic/evaluation sizes")
        for k in (
            "num_envs",
            "substeps",
            "collect_steps",
            "batch_size",
            "wm_window",
            "horizon",
            "history",
            "future_frames",
        ):
            if getattr(self, k) < 1:
                raise ValueError(f"{k} must be positive")
        if self.collect_steps < self.wm_window:
            raise ValueError("collect_steps must be >= wm_window")
        if self.backend not in ("native", "warp"):
            raise ValueError("backend must be native or warp")
        if self.ablation not in ("full", "hand_only", "no_contact", "no_critic"):
            raise ValueError(f"unknown ablation: {self.ablation}")
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        if (
            self.snapshot_capacity < 1
            or self.certify_steps < 1
            or self.gradient_every < 1
            or self.response_every < 1
            or self.validation_every < 1
            or self.profiling_every < 1
            or self.response_fit_every < 1
        ):
            raise ValueError("invalid snapshot or diagnostic interval")
        if self.model_variant not in ("contact_rigid", "joint_mlp"):
            raise ValueError("unsupported dynamics variant")
        if self.max_minutes < 0 or self.wall_checkpoint_minutes <= 0:
            raise ValueError("invalid wall clock budget")
        if self.gpu_replay and self.replay_steps < max(self.horizon, self.wm_window) + self.history:
            raise ValueError("replay_steps must hold a complete prediction window and history")
        return self

    @classmethod
    def load(cls, path=None, **overrides):
        d = yaml.safe_load(Path(path).read_text()) if path else {}
        d = d or {}
        paths = Paths(**d.pop("paths", {}))
        return cls(
            paths=paths, **(d | {k: v for k, v in overrides.items() if v is not None})
        ).validate()

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(asdict(self), sort_keys=False))
