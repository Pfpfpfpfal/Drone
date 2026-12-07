from ...config import Config
from .apf import APFNavigator
from .base import Navigator, Neighbor, SubgoalNavigator
from .orca import ORCANavigator


def make_navigator(cfg: Config) -> Navigator:
    name = cfg.swarm.controller.navigator.type
    if name == "apf":
        return APFNavigator(cfg)
    if name == "orca":
        return ORCANavigator(cfg)
    raise ValueError(f"неизвестный навигатор: {name}")


__all__ = ["APFNavigator", "Navigator", "Neighbor", "ORCANavigator", "SubgoalNavigator", "make_navigator"]
