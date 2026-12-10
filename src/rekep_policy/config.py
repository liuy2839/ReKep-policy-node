"""策略配置：一份 YAML 描述用哪个 profile、哪种感知、规划来源与执行节奏。

路径字段相对 YAML 文件所在目录解析；未写时回落到仓库内默认值。所有字段都能用
环境变量覆盖（见 ``_ENV_OVERRIDES``），便于容器/服务化部署不改文件。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "policy.yaml"

PLAN_SOURCES = ("auto", "template", "vlm", "cache")
PERCEPTION_BACKENDS = ("scene_objects", "dino")


def _resolve(base: Path, value: str | Path | None, default: Path | None = None) -> Path | None:
    if value is None or str(value).strip() == "":
        return default
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: 顶层必须是 mapping，收到 {type(data).__name__}")
    return data


def _float_list(value: Any, default: tuple[float, ...]) -> tuple[float, ...]:
    if value is None:
        return default
    return tuple(float(v) for v in value)


@dataclass(frozen=True)
class PerceptionConfig:
    backend: str = "scene_objects"
    image_topic: str = "image/head"
    depth_topic: str = "depth/head"
    ee_pose_prefix: str = "ee_pose"
    arm_prefix: str = "arm_joint_state"
    movable_types: tuple[str, ...] = ("rigid",)
    region_types: tuple[str, ...] = ("geometry", "articulation")
    proposer_config: dict[str, Any] = field(default_factory=dict)
    seed: int = 0

    def __post_init__(self) -> None:
        if self.backend not in PERCEPTION_BACKENDS:
            raise ValueError(f"perception.backend 必须是 {PERCEPTION_BACKENDS}，收到 {self.backend!r}")


@dataclass(frozen=True)
class ExecutionConfig:
    orientation_mode: str = "current"
    # 宿主观测/动作的四元数顺序；参考求解器内部固定 xyzw，边界处转换
    quat_convention: str = "xyzw"
    constraint_tolerance: float = 0.10
    grasp_depth: float = 0.03
    interpolate_pos_step_size: float = 0.05
    interpolate_rot_step_size: float = 0.34
    subgoal_sampling_maxfun: int = 2000
    path_sampling_maxfun: int = 2000
    minimizer_maxiter: int = 100
    obstacle_radius: float = 0.06
    waypoint_tol_m: float = 0.015
    waypoint_max_hold: int = 8
    waypoint_stride: int = 2
    grasp_settle_max: int = 30
    settle_max: int = 15
    stage_frame_budget: int = 0
    max_stages: int = 0
    loop_plan: bool = False
    max_loops: int = 0
    fast_mode: bool = False
    seed: int = 0

    def __post_init__(self) -> None:
        if self.quat_convention not in ("xyzw", "wxyz"):
            raise ValueError(
                f"execution.quat_convention 必须是 xyzw/wxyz，收到 {self.quat_convention!r}"
            )

    def to_kwargs(self) -> dict[str, Any]:
        return {
            "orientation_mode": self.orientation_mode,
            "quat_convention": self.quat_convention,
            "constraint_tolerance": self.constraint_tolerance,
            "grasp_depth": self.grasp_depth,
            "interpolate_pos_step_size": self.interpolate_pos_step_size,
            "interpolate_rot_step_size": self.interpolate_rot_step_size,
            "subgoal_sampling_maxfun": self.subgoal_sampling_maxfun,
            "path_sampling_maxfun": self.path_sampling_maxfun,
            "minimizer_maxiter": self.minimizer_maxiter,
            "obstacle_radius": self.obstacle_radius,
            "waypoint_tol_m": self.waypoint_tol_m,
            "waypoint_max_hold": self.waypoint_max_hold,
            "waypoint_stride": self.waypoint_stride,
            "grasp_settle_max": self.grasp_settle_max,
            "settle_max": self.settle_max,
            "stage_frame_budget": self.stage_frame_budget,
            "max_stages": self.max_stages,
            "loop_plan": self.loop_plan,
            "max_loops": self.max_loops,
            "fast_mode": self.fast_mode,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class SimConfig:
    scene: Path = REPO_ROOT / "assets" / "franka-panda" / "tabletop_panda.xml"
    width: int = 420
    height: int = 320
    max_frames: int = 900
    video: bool = True
    video_dir: Path | None = None
    bounds_min: tuple[float, float, float] = (0.10, -0.50, 0.0)
    bounds_max: tuple[float, float, float] = (0.85, 0.45, 1.20)
    camera: dict[str, Any] | None = None


@dataclass(frozen=True)
class PolicyConfig:
    profile: Path
    plan_source: str = "auto"
    instruction: str = ""
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    artifact_dir: Path = REPO_ROOT / ".rekep-artifacts"
    cache_dir: Path | None = None
    source_path: Path | None = None

    def __post_init__(self) -> None:
        if self.plan_source not in PLAN_SOURCES:
            raise ValueError(f"plan_source 必须是 {PLAN_SOURCES}，收到 {self.plan_source!r}")

    def resolve_plan_source(self) -> str:
        """``auto``：配置了 VLM key 就走 VLM，否则退回确定性模板。"""
        if self.plan_source != "auto":
            return self.plan_source
        if os.environ.get("REKEP_VLM_API_KEY") or os.environ.get("OPENAI_API_KEY"):
            return "vlm"
        return "template"

    def summary(self) -> str:
        return (
            f"profile={self.profile.name} plan={self.resolve_plan_source()} "
            f"perception={self.perception.backend} ee_prefix={self.perception.ee_pose_prefix} "
            f"orientation={self.execution.orientation_mode} sim={self.sim.scene.name}"
        )


_ENV_OVERRIDES = {
    "plan_source": "REKEP_PLAN_SOURCE",
    "perception_backend": "REKEP_PERCEPTION",
    "artifact_dir": "REKEP_ARTIFACT_DIR",
    "cache_dir": "REKEP_PLAN_CACHE",
}


def load_config(path: str | Path | None = None) -> PolicyConfig:
    config_path = Path(path or os.environ.get("REKEP_POLICY_CONFIG") or DEFAULT_CONFIG).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"策略配置不存在：{config_path}")
    data = _read_yaml(config_path)
    base = config_path.parent

    policy = data.get("policy") or {}
    perception_raw = data.get("perception") or {}
    execution_raw = data.get("execution") or {}
    sim_raw = data.get("sim") or {}

    profile = _resolve(base, policy.get("profile"))
    if profile is None or not profile.is_file():
        raise FileNotFoundError(f"policy.profile 不存在：{profile}")

    plan_source = str(
        os.environ.get(_ENV_OVERRIDES["plan_source"]) or policy.get("plan_source") or "auto"
    ).strip()
    perception_backend = str(
        os.environ.get(_ENV_OVERRIDES["perception_backend"])
        or perception_raw.get("backend")
        or "scene_objects"
    ).strip()
    artifact_dir = _resolve(
        base,
        os.environ.get(_ENV_OVERRIDES["artifact_dir"]) or data.get("artifact_dir"),
        default=REPO_ROOT / ".rekep-artifacts",
    )
    cache_dir = _resolve(
        base, os.environ.get(_ENV_OVERRIDES["cache_dir"]) or data.get("cache_dir")
    )
    if cache_dir is not None and not cache_dir.is_dir():
        cache_dir = None

    perception = PerceptionConfig(
        backend=perception_backend,
        image_topic=str(perception_raw.get("image_topic", "image/head")),
        depth_topic=str(perception_raw.get("depth_topic", "depth/head")),
        ee_pose_prefix=str(perception_raw.get("ee_pose_prefix", "ee_pose")),
        arm_prefix=str(perception_raw.get("arm_prefix", "arm_joint_state")),
        movable_types=tuple(perception_raw.get("movable_types") or ("rigid",)),
        region_types=tuple(perception_raw.get("region_types") or ("geometry", "articulation")),
        proposer_config=dict(perception_raw.get("dino") or {}),
        seed=int(perception_raw.get("seed", 0)),
    )

    _EXECUTION_KEYS = (
        "orientation_mode",
        "quat_convention",
        "constraint_tolerance",
        "grasp_depth",
        "interpolate_pos_step_size",
        "interpolate_rot_step_size",
        "subgoal_sampling_maxfun",
        "path_sampling_maxfun",
        "minimizer_maxiter",
        "obstacle_radius",
        "waypoint_tol_m",
        "waypoint_max_hold",
        "waypoint_stride",
        "grasp_settle_max",
        "settle_max",
        "stage_frame_budget",
        "max_stages",
        "loop_plan",
        "max_loops",
        "fast_mode",
        "seed",
    )
    execution_values = {
        key: execution_raw.get(key, _execution_default(key)) for key in _EXECUTION_KEYS
    }
    if os.environ.get("REKEP_ORIENTATION_MODE"):
        execution_values["orientation_mode"] = os.environ["REKEP_ORIENTATION_MODE"].strip()
    if os.environ.get("REKEP_QUAT_CONVENTION"):
        execution_values["quat_convention"] = os.environ["REKEP_QUAT_CONVENTION"].strip().lower()
    execution = ExecutionConfig(**execution_values)

    sim = SimConfig(
        scene=_resolve(base, sim_raw.get("scene"), default=SimConfig.scene) or SimConfig.scene,
        width=int(sim_raw.get("width", SimConfig.width)),
        height=int(sim_raw.get("height", SimConfig.height)),
        max_frames=int(sim_raw.get("max_frames", SimConfig.max_frames)),
        video=bool(sim_raw.get("video", SimConfig.video)),
        video_dir=_resolve(base, sim_raw.get("video_dir")),
        bounds_min=_float_list(sim_raw.get("bounds_min"), SimConfig.bounds_min),
        bounds_max=_float_list(sim_raw.get("bounds_max"), SimConfig.bounds_max),
        camera=sim_raw.get("camera"),
    )

    return PolicyConfig(
        profile=profile,
        plan_source=plan_source,
        instruction=str(policy.get("instruction") or ""),
        perception=perception,
        execution=execution,
        sim=sim,
        artifact_dir=artifact_dir or (REPO_ROOT / ".rekep-artifacts"),
        cache_dir=cache_dir,
        source_path=config_path,
    )


def _execution_default(key: str) -> Any:
    defaults = ExecutionConfig()
    return getattr(defaults, key)
