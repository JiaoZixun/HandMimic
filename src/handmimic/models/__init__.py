"""Lazy exports keep geometry/state imports independent of network construction."""

from importlib import import_module

__all__ = ["WorldModel", "Actor", "Critic"]


def __getattr__(name):
    if name == "state":
        return import_module(".state", __name__)
    if name in __all__:
        module = ".world_model" if name == "WorldModel" else ".policy"
        return getattr(import_module(module, __name__), name)
    raise AttributeError(name)
