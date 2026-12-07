from ...config import Config
from .hungarian import HungarianRoleAllocator, NoRoles


def make_allocator(cfg: Config):
    return HungarianRoleAllocator(cfg) if cfg.swarm.controller.roles.type == "hungarian" else NoRoles()


__all__ = ["HungarianRoleAllocator", "NoRoles", "make_allocator"]
