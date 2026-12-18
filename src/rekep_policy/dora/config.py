"""Dora 对接配置：``policy.yaml`` 里的 ``dora:`` 段描述端口映射、观测装配与输出格式。

Dora 对接本身不绑定任何 benchmark：端口名、图像/深度/附加观测通道、状态分量名、
输出格式全部可配；策略算法参数仍在同一份 ``policy.yaml`` 里。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_POLICY_CONFIG = REPO_ROOT / "configs" / "policy.yaml"

SYNCHRONIZATION_MODES = ("legacy_lockstep", "correlated_observation")
ACTION_FORMATS = ("auto", "joint_command", "json", "array")
EXTRA_OBSERVATION_FIELDS = (
    "scene_objects",
    "keypoints",
    "camera_info",
    "is_grasping",
    "metadata",
)


def _mapping(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{key} 必须是 mapping")
    return value


def _check_unknown(data: dict[str, Any], allowed: tuple[str, ...], where: str) -> None:
    extra = sorted(set(data) - set(allowed))
    if extra:
        raise ValueError(f"{where} 含未知字段: {extra}")


def _str_map(raw: Any, field_name: str) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{field_name} 必须是 mapping（Dora 端口 → 观测键）")
    out: dict[str, str] = {}
    for key, value in raw.items():
        k, v = str(key).strip(), str(value).strip()
        if not k or not v:
            raise ValueError(f"{field_name} 的端口名和观测键不能为空")
        if k in out:
            raise ValueError(f"{field_name} 端口重复: {k}")
        out[k] = v
    if len(set(out.values())) != len(out):
        raise ValueError(f"{field_name} 不能把多个端口映射到同一个观测键")
    return out


def _positive_int(value: Any, name: str, *, allow_zero: bool = True) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} 必须是整数")
    if value < 0 or (not allow_zero and value == 0):
        raise ValueError(f"{name} 必须{'≥ 0' if allow_zero else '> 0'}，收到 {value}")
    return value


@dataclass(frozen=True)
class InputsConfig:
    """Dora 输入端口映射。

    - ``tick`` / ``command`` / ``state`` / ``result``：固定语义端口名（可改）
    - ``grasp_feedback``：抓取反馈端口；置空字符串禁用
    - ``images``：Dora 端口 → ``Observation.images`` 主题（RGB 图像）
    - ``depths``：Dora 端口 → ``Observation.depths`` 主题（深度图）
    - ``extras``：Dora 端口 → 观测附加字段（``scene_objects`` / ``keypoints`` /
      ``camera_info`` / ``is_grasping`` / ``metadata``）
    """

    tick: str = "tick"
    command: str = "policy_command"
    state: str = "proprio_state"
    result: str = "benchmark_result"
    grasp_feedback: str = "grasp_feedback"
    images: dict[str, str] = field(default_factory=dict)
    depths: dict[str, str] = field(default_factory=dict)
    extras: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        scalar_ports = {
            "tick": self.tick,
            "command": self.command,
            "state": self.state,
            "result": self.result,
        }
        for name, port in scalar_ports.items():
            if not isinstance(port, str) or not port.strip():
                raise ValueError(f"inputs.{name} 必须是非空端口名")
        if not isinstance(self.grasp_feedback, str):
            raise ValueError("inputs.grasp_feedback 必须是字符串（空字符串禁用）")
        for name, mapping in (
            ("images", self.images),
            ("depths", self.depths),
            ("extras", self.extras),
        ):
            if not isinstance(mapping, dict):
                raise ValueError(f"inputs.{name} 必须是 mapping")
            for port, value in mapping.items():
                if not isinstance(port, str) or not port.strip():
                    raise ValueError(f"inputs.{name} 的端口名不能为空")
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"inputs.{name}.{port} 的观测键不能为空")
        unknown_extras = [v for v in self.extras.values() if v not in EXTRA_OBSERVATION_FIELDS]
        if unknown_extras:
            raise ValueError(
                f"inputs.extras 含未知观测字段 {unknown_extras}；"
                f"允许 {list(EXTRA_OBSERVATION_FIELDS)}"
            )
        ports = [self.tick, self.command, self.state, self.result]
        if self.grasp_feedback:
            ports.append(self.grasp_feedback)
        ports.extend(self.images)
        ports.extend(self.depths)
        ports.extend(self.extras)
        duplicates = sorted({p for p in ports if ports.count(p) > 1})
        if duplicates:
            raise ValueError(f"输入端口名重复: {duplicates}")

    @property
    def required_observation_ports(self) -> tuple[str, ...]:
        return (
            self.state,
            *self.images,
            *self.depths,
            *self.extras,
        )


@dataclass(frozen=True)
class OutputsConfig:
    action: str = "action"
    state: str = "policy_state"
    error: str = "policy_error"
    status: str = "policy_command_status"
    action_format: str = "auto"  # auto | joint_command | json | array

    def __post_init__(self) -> None:
        for name in ("action", "state", "error", "status"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise ValueError(f"outputs.{name} 必须是字符串（空字符串禁用）")
        if self.action_format not in ACTION_FORMATS:
            raise ValueError(
                f"outputs.action_format 必须是 {list(ACTION_FORMATS)}，收到 {self.action_format!r}"
            )
        if not self.action:
            raise ValueError("outputs.action 不能为空")


@dataclass(frozen=True)
class ObservationConfig:
    state_names: tuple[str, ...] = ()
    synchronization: str = "legacy_lockstep"
    require_identity: bool | None = None

    def __post_init__(self) -> None:
        if self.synchronization not in SYNCHRONIZATION_MODES:
            raise ValueError(
                f"observation.synchronization 必须是 {list(SYNCHRONIZATION_MODES)}，"
                f"收到 {self.synchronization!r}"
            )
        expected = self.synchronization == "correlated_observation"
        require = expected if self.require_identity is None else bool(self.require_identity)
        if require != expected:
            raise ValueError(
                "observation.require_identity 必须与 synchronization 一致："
                "correlated_observation ↔ true，legacy_lockstep ↔ false"
            )
        object.__setattr__(self, "require_identity", require)
        names = tuple(str(n) for n in self.state_names)
        if any(not n.strip() for n in names):
            raise ValueError("observation.state_names 不能含空名字")
        if len(set(names)) != len(names):
            raise ValueError("observation.state_names 不能有重名")
        object.__setattr__(self, "state_names", names)


@dataclass(frozen=True)
class RuntimeConfig:
    inference_deadline_ms: int = 120000
    feedback_timeout_ms: int = 5000
    observation_timeout_ms: int = 60000
    exit_on_result: bool = True

    def __post_init__(self) -> None:
        for name in ("inference_deadline_ms", "feedback_timeout_ms", "observation_timeout_ms"):
            _positive_int(getattr(self, name), f"runtime.{name}", allow_zero=True)
        if type(self.exit_on_result) is not bool:
            raise ValueError("runtime.exit_on_result 必须是布尔值")


@dataclass(frozen=True)
class DoraNodeConfig:
    policy_id: str = "default"
    auto_start: bool = False
    policy_config: Path = field(default_factory=lambda: REPO_ROOT / "configs" / "policy.yaml")
    assume_grasp_success: bool = True
    emit_chunk_end: bool = False
    chunk_end_sentinel: float = 1.0
    inputs: InputsConfig = field(default_factory=InputsConfig)
    outputs: OutputsConfig = field(default_factory=OutputsConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    source_path: Path | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.policy_id, str) or not self.policy_id.strip():
            raise ValueError("node.policy_id 必须是非空字符串")
        for name in ("auto_start", "assume_grasp_success", "emit_chunk_end"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"node.{name} 必须是布尔值")
        try:
            sentinel = float(self.chunk_end_sentinel)
        except (TypeError, ValueError) as exc:
            raise ValueError("node.chunk_end_sentinel 必须是有限数") from exc
        if sentinel != sentinel or sentinel in (float("inf"), float("-inf")):
            raise ValueError("node.chunk_end_sentinel 必须是有限数")
        object.__setattr__(self, "chunk_end_sentinel", sentinel)
        object.__setattr__(self, "policy_config", Path(self.policy_config).expanduser())

    @classmethod
    def from_mapping(
        cls,
        raw: dict[str, Any],
        *,
        base_dir: Path | str = REPO_ROOT,
        policy_config: str | Path | None = None,
    ) -> "DoraNodeConfig":
        if not isinstance(raw, dict):
            raise ValueError("dora 配置必须是 mapping")
        _check_unknown(raw, ("node", "inputs", "outputs", "observation", "runtime"), "dora")
        base = Path(base_dir)
        node = _mapping(raw, "node")
        _check_unknown(
            node,
            (
                "policy_id",
                "auto_start",
                "assume_grasp_success",
                "emit_chunk_end",
                "chunk_end_sentinel",
            ),
            "dora.node",
        )
        inputs_raw = _mapping(raw, "inputs")
        _check_unknown(
            inputs_raw,
            ("tick", "command", "state", "result", "grasp_feedback", "images", "depths", "extras"),
            "inputs",
        )
        outputs_raw = _mapping(raw, "outputs")
        _check_unknown(
            outputs_raw,
            ("action", "state", "error", "status", "action_format"),
            "outputs",
        )
        obs_raw = _mapping(raw, "observation")
        _check_unknown(
            obs_raw,
            ("state_names", "synchronization", "require_identity"),
            "observation",
        )
        runtime_raw = _mapping(raw, "runtime")
        _check_unknown(
            runtime_raw,
            (
                "inference_deadline_ms",
                "feedback_timeout_ms",
                "observation_timeout_ms",
                "exit_on_result",
            ),
            "runtime",
        )

        if policy_config is not None:
            policy_path = Path(policy_config).expanduser()
            if not policy_path.is_absolute():
                policy_path = (base / policy_path).resolve()
        else:
            policy_path = DEFAULT_POLICY_CONFIG

        state_names = obs_raw.get("state_names") or []
        if not isinstance(state_names, list):
            raise ValueError("observation.state_names 必须是字符串列表")

        return cls(
            policy_id=str(node.get("policy_id", "default")),
            auto_start=bool(node.get("auto_start", False)),
            policy_config=policy_path,
            assume_grasp_success=bool(node.get("assume_grasp_success", True)),
            emit_chunk_end=bool(node.get("emit_chunk_end", False)),
            chunk_end_sentinel=float(node.get("chunk_end_sentinel", 1.0)),
            inputs=InputsConfig(
                tick=str(inputs_raw.get("tick", InputsConfig.tick)),
                command=str(inputs_raw.get("command", InputsConfig.command)),
                state=str(inputs_raw.get("state", InputsConfig.state)),
                result=str(inputs_raw.get("result", InputsConfig.result)),
                grasp_feedback=str(inputs_raw.get("grasp_feedback", InputsConfig.grasp_feedback)),
                images=_str_map(inputs_raw.get("images"), "inputs.images"),
                depths=_str_map(inputs_raw.get("depths"), "inputs.depths"),
                extras=_str_map(inputs_raw.get("extras"), "inputs.extras"),
            ),
            outputs=OutputsConfig(
                action=str(outputs_raw.get("action", OutputsConfig.action)),
                state=str(outputs_raw.get("state", OutputsConfig.state)),
                error=str(outputs_raw.get("error", OutputsConfig.error)),
                status=str(outputs_raw.get("status", OutputsConfig.status)),
                action_format=str(outputs_raw.get("action_format", OutputsConfig.action_format)),
            ),
            observation=ObservationConfig(
                state_names=tuple(str(n) for n in state_names),
                synchronization=str(
                    obs_raw.get("synchronization", ObservationConfig.synchronization)
                ),
                require_identity=obs_raw.get("require_identity"),
            ),
            runtime=RuntimeConfig(
                inference_deadline_ms=int(
                    runtime_raw.get("inference_deadline_ms", RuntimeConfig.inference_deadline_ms)
                ),
                feedback_timeout_ms=int(
                    runtime_raw.get("feedback_timeout_ms", RuntimeConfig.feedback_timeout_ms)
                ),
                observation_timeout_ms=int(
                    runtime_raw.get("observation_timeout_ms", RuntimeConfig.observation_timeout_ms)
                ),
                exit_on_result=bool(
                    runtime_raw.get("exit_on_result", RuntimeConfig.exit_on_result)
                ),
            ),
        )

    @classmethod
    def load(cls, path: str | Path | None = None) -> "DoraNodeConfig":
        """从策略 YAML（默认 ``configs/policy.yaml``）读取其中的 ``dora:`` 段。"""
        config_path = Path(
            path or os.environ.get("REKEP_POLICY_CONFIG") or DEFAULT_POLICY_CONFIG
        ).expanduser().resolve()
        if not config_path.is_file():
            raise FileNotFoundError(f"策略配置不存在：{config_path}")
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{config_path}: 顶层必须是 mapping")
        dora_raw = data.get("dora") or {}
        if not isinstance(dora_raw, dict):
            raise ValueError(f"{config_path}: dora 必须是 mapping")
        config = cls.from_mapping(
            dora_raw, base_dir=config_path.parent, policy_config=config_path
        )
        object.__setattr__(config, "source_path", config_path)
        return config

    def summary(self) -> str:
        return (
            f"policy_id={self.policy_id} policy_config={self.policy_config.name} "
            f"sync={self.observation.synchronization} "
            f"action_format={self.outputs.action_format} "
            f"images={list(self.inputs.images)} depths={list(self.inputs.depths)} "
            f"extras={list(self.inputs.extras)}"
        )


__all__ = [
    "ACTION_FORMATS",
    "DEFAULT_POLICY_CONFIG",
    "DoraNodeConfig",
    "EXTRA_OBSERVATION_FIELDS",
    "InputsConfig",
    "ObservationConfig",
    "OutputsConfig",
    "RuntimeConfig",
    "SYNCHRONIZATION_MODES",
]
