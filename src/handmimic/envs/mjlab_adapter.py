"""Production backend uses the existing DexEffect MJLab installation."""

from .physics import HandObjectEnv


def available():
    try:
        import mjlab  # noqa: F401

        return True
    except ImportError:
        return False


def build_bucket(scene, num_envs, device="cuda:1", **kwargs):
    return HandObjectEnv(scene, num_envs, backend="warp", device=device, **kwargs)
