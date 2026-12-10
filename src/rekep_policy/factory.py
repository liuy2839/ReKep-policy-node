"""装配：把 profile、感知、规划器、执行器接成一个 ``ReKepPolicy``。

这里是唯一知道“默认用哪个实现”的地方。宿主想替换任何一层（自己的感知、
自己的 IK、缓存规划器），构造后直接替换属性即可，策略核心只依赖协议。
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from .config import PolicyConfig
from .ik import StubIK
from .perception import keypoints_from_observation  # noqa: F401  (re-export for hosts)
from .planner import plan as plan_constraints
from .policy import ReKepPolicy
from .profile import RobotProfile, load_robot_profile
from .scene_perception import DepthDinoPerception, SceneObjectPerception


class PlannerAdapter:
    """把 ``planner.plan`` 适配成策略协议（可固定来源与缓存目录）。"""

    def __init__(self, source: str | None = None, cache_dir: str | None = None) -> None:
        self.source = source or "template"
        self.cache_dir = cache_dir

    def plan(self, instruction: str, snapshot: dict[str, Any]) -> dict[str, Any]:
        return plan_constraints(
            instruction, snapshot, source=self.source, cache_dir=self.cache_dir
        )


class ExecutorAdapter:
    """包装 ``ReKepExecutor``，注入 IK、工作空间与执行节奏。"""

    def __init__(
        self,
        profile: RobotProfile,
        config: PolicyConfig,
        *,
        ik: Any = None,
        log: Any = None,
        solver_factory: Any = None,
        transform_utils: Any = None,
        interpolate: Any = None,
        reset_joint_pos: Any = None,
    ) -> None:
        from .executor import ExecutorConfig, IKAdapter, ReKepExecutor

        self._log = log or (lambda _m: None)
        self._ik = ik
        if reset_joint_pos is not None:
            reset_q = np.asarray(reset_joint_pos, dtype=float).reshape(-1)
        else:
            raw_reset = os.environ.get("REKEP_RESET_JOINT_POS")
            if raw_reset:
                import json

                reset_q = np.asarray(json.loads(raw_reset), dtype=float)
            else:
                reset_q = None
        executor_config = ExecutorConfig(**config.execution.to_kwargs())
        self._impl = ReKepExecutor(
            IKAdapter(self._ik.solve_ik_result),
            config=executor_config,
            solver_factory=solver_factory,
            transform_utils=transform_utils,
            interpolate=interpolate,
            reset_joint_pos=reset_q,
            bounds_min=profile.bounds_min or (-0.8, -1.0, 0.2),
            bounds_max=profile.bounds_max or (0.8, 0.6, 1.4),
        )

    @property
    def phases(self) -> list[dict[str, Any]]:
        return list(getattr(self._impl, "_phases", []) or [])

    def start_episode(self, plan: dict[str, Any], snapshot: dict[str, Any]) -> None:
        self._impl.start_episode(plan, snapshot)

    def step(self, world_state: dict[str, Any]) -> dict[str, Any]:
        return self._impl.step(world_state)

    def on_grasp_result(self, ok: bool) -> dict[str, Any]:
        return self._impl.on_grasp_result(ok)

    def on_release_done(self) -> dict[str, Any]:
        return self._impl.on_release_done()


def build_perception(config: PolicyConfig, log: Any = None):
    p = config.perception
    if p.backend == "dino":
        return DepthDinoPerception(
            image_topic=p.image_topic,
            depth_topic=p.depth_topic,
            ee_pose_prefix=p.ee_pose_prefix,
            arm_prefix=p.arm_prefix,
            proposer_config=p.proposer_config,
            seed=p.seed,
            log=log,
        )
    return SceneObjectPerception(
        movable_types=p.movable_types,
        region_types=p.region_types,
        ee_pose_prefix=p.ee_pose_prefix,
        arm_prefix=p.arm_prefix,
    )


def build_policy(
    config: PolicyConfig,
    *,
    ik: Any = None,
    log: Any = None,
    assume_grasp_success: bool = True,
    bounds_min: tuple[float, ...] | None = None,
    bounds_max: tuple[float, ...] | None = None,
    solver_factory: Any = None,
    transform_utils: Any = None,
    interpolate: Any = None,
    reset_joint_pos: Any = None,
) -> ReKepPolicy:
    """按配置装配策略。

    ``ik``：任意带 ``solve_ik_result`` 的对象；缺省为不做可达性约束的 StubIK。
    ``assume_grasp_success``：宿主没有抓取反馈时保持默认 True；仿真运行器用
    False，并在闭合后调用 ``policy.report_grasp(ok)``。
    """
    os.environ.setdefault("REKEP_ARTIFACT_DIR", str(config.artifact_dir))
    os.makedirs(os.environ["REKEP_ARTIFACT_DIR"], exist_ok=True)

    profile = load_robot_profile(config.profile)
    if bounds_min is not None:
        profile.bounds_min = tuple(float(v) for v in bounds_min)
    if bounds_max is not None:
        profile.bounds_max = tuple(float(v) for v in bounds_max)

    if ik is None:
        ik = StubIK(dof=len(profile.arm_action_names) or 7)
    elif not hasattr(ik, "solve_ik_result"):
        raise TypeError("ik 必须提供 solve_ik_result(pose_homo, ...)")

    perception = build_perception(config, log=log)
    planner = PlannerAdapter(config.resolve_plan_source(), config.cache_dir)
    executor = ExecutorAdapter(
        profile,
        config,
        ik=ik,
        log=log,
        solver_factory=solver_factory,
        transform_utils=transform_utils,
        interpolate=interpolate,
        reset_joint_pos=reset_joint_pos,
    )
    return ReKepPolicy(
        profile,
        perception,
        planner,
        executor,
        log=log or (lambda _m: None),
        assume_grasp_success=assume_grasp_success,
    )


__all__ = [
    "PlannerAdapter",
    "ExecutorAdapter",
    "build_perception",
    "build_policy",
]
