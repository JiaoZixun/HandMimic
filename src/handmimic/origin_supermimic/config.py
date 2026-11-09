from dataclasses import asdict, dataclass
from pathlib import Path
import yaml


@dataclass
class Config:
    cache: str = "artifacts/contact_intent_002_20261106"
    manifest: str = "artifacts/object_reference_002_v3/split_manifest.json"
    scene: str = "artifacts/contact_intent_002_20261106/objects/1/scene.xml"
    object_id: int = 1
    device: str = "cuda:0"  # launcher exposes physical GPU 1 only
    backend: str = "warp"
    seed: int = 0
    iterations: int = 500  # vector control steps, including public replay warmup
    num_envs: int = 4096
    dt: float = 0.02
    substeps: int = 4
    replay_steps: int = 1000
    replay_fill: int = 40
    utd: float = 0.4
    wm_window: int = 8
    wm_batches: int = 10
    wm_batch_size: int = 2048
    horizon: int = 32
    actor_batch_size: int = 4096
    history: int = 10
    future_frames: int = 10
    critic_epochs: int = 5
    critic_minibatches: int = 4
    lr: float = 2e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    action_noise: float = 0.1
    episode_steps: int = 500  # training timeout only (10 s)
    checkpoint_every: int = 50
    run_dir: str = "runs/origin_supermimic_002_master_chef_can_500_gpu1"
    checkpoint_imagination: bool = True

    @classmethod
    def load(cls, path):
        cfg = cls(**(yaml.safe_load(Path(path).read_text()) or {}))
        cfg.validate()
        return cfg

    def validate(self):
        for k in (
            "iterations",
            "num_envs",
            "substeps",
            "replay_steps",
            "wm_window",
            "wm_batches",
            "wm_batch_size",
            "horizon",
            "actor_batch_size",
            "history",
            "future_frames",
            "critic_epochs",
            "critic_minibatches",
            "episode_steps",
            "checkpoint_every",
        ):
            if getattr(self, k) < 1:
                raise ValueError(f"{k} must be positive")
        if self.replay_steps <= max(self.wm_window, self.history) + 2:
            raise ValueError("replay is too short")
        if self.replay_fill < self.wm_window + 1:
            raise ValueError("replay fill must provide complete windows")
        if self.backend not in ("native", "warp") or self.object_id != 1:
            raise ValueError("this formal configuration uses object 1 and native/warp")
        if self.dt != 0.02 or not 0 < self.utd <= 1 or not 0 < self.gamma < 1:
            raise ValueError("invalid control rate or update/discount setting")

    def save(self, path):
        Path(path).write_text(yaml.safe_dump(asdict(self), sort_keys=False))
