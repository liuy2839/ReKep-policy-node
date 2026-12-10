"""ReKep policy: a standalone, benchmark-agnostic relational-keypoint manipulation policy.

Public API::

    from rekep_policy import load_config, build_policy

    policy = build_policy(load_config())
    policy.set_instruction("pick the red cube and place it in the blue region")
    action = policy.act(observation)   # observation: Observation or dict
"""

from __future__ import annotations

from .config import PolicyConfig, load_config
from .errors import PolicyError, UnreachablePose
from .factory import build_policy
from .policy import ReKepPolicy
from .profile import RobotProfile, load_robot_profile
from .schema import Observation, PolicyAction

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "PolicyConfig",
    "load_config",
    "build_policy",
    "ReKepPolicy",
    "Observation",
    "PolicyAction",
    "RobotProfile",
    "load_robot_profile",
    "PolicyError",
    "UnreachablePose",
]
