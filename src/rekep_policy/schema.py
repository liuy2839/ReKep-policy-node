"""与宿主无关的观测 / 动作数据结构。

策略核心只认识普通 dict（与历史实现兼容）；这一层负责把 Python 对象或 JSON
载荷变成那个 dict，并把策略输出的动作向量包成可读结果。HTTP 服务、CLI 和
宿主 SDK 都走这里，避免各自实现一套字段约定。

观测最小字段：

- ``state`` + ``state_names``：宿主状态向量及分量名（profile 按名字取值）
- ``scene_objects``：物体列表 ``{name, type, position, quat_wxyz}``（可选）
- ``images`` / ``depths``：``{topic: HxWxC / HxW}``（DINOv2 感知需要）
- ``camera_info``：``{depth_topic: {intrinsics, extrinsics}}``（DINOv2 感知需要）
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np


def _decode_array(value: Any) -> np.ndarray:
    """接受 list、``{"b64": ...}``、``{"npy_b64": ...}`` 三种线上形态。"""
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, Mapping):
        if "npy_b64" in value:
            import io

            return np.load(io.BytesIO(base64.b64decode(value["npy_b64"])), allow_pickle=False)
        if "b64" in value:
            raw = base64.b64decode(value["b64"])
            return np.frombuffer(raw, dtype=value.get("dtype", "uint8")).reshape(value["shape"])
        if "data" in value:
            return _decode_array(value["data"])
    return np.asarray(value)


def _encode_array(value: np.ndarray) -> Any:
    """JSON 友好编码：数值小就用 list，大图用 base64。"""
    arr = np.asarray(value)
    if arr.size <= 4096:
        return arr.tolist()
    import io

    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return {"npy_b64": base64.b64encode(buf.getvalue()).decode("ascii")}


@dataclass
class Observation:
    state: np.ndarray
    state_names: list[str]
    images: dict[str, np.ndarray] = field(default_factory=dict)
    depths: dict[str, np.ndarray] = field(default_factory=dict)
    scene_objects: list[dict[str, Any]] | None = None
    camera_info: dict[str, Any] | None = None
    keypoints: list[list[float]] | None = None
    is_grasping: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.state = np.asarray(self.state, dtype=np.float64).reshape(-1)
        self.state_names = [str(n) for n in self.state_names]
        if self.state.size and len(self.state_names) != self.state.size:
            raise ValueError(
                f"state 长度 {self.state.size} 与 state_names 长度 {len(self.state_names)} 不一致"
            )

    def to_obs(self) -> dict[str, Any]:
        """策略核心使用的 dict 形态（与旧 runner 的观测约定一致）。"""
        obs: dict[str, Any] = {
            "state": self.state,
            "state_names": list(self.state_names),
            "images": dict(self.images),
            "depths": dict(self.depths),
        }
        if self.scene_objects is not None:
            obs["scene_objects"] = self.scene_objects
        if self.camera_info is not None:
            obs["camera_info"] = self.camera_info
        if self.keypoints is not None:
            obs["keypoints"] = self.keypoints
        if self.is_grasping is not None:
            obs["is_grasping"] = self.is_grasping
        if self.metadata:
            obs["metadata"] = self.metadata
        return obs

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Observation":
        state = _decode_array(payload.get("state", []))
        return cls(
            state=state,
            state_names=list(payload.get("state_names") or []),
            images={k: _decode_array(v) for k, v in (payload.get("images") or {}).items()},
            depths={k: _decode_array(v) for k, v in (payload.get("depths") or {}).items()},
            scene_objects=payload.get("scene_objects"),
            camera_info=payload.get("camera_info"),
            keypoints=payload.get("keypoints"),
            is_grasping=payload.get("is_grasping"),
            metadata=dict(payload.get("metadata") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "state": _encode_array(self.state),
            "state_names": self.state_names,
            "images": {k: _encode_array(v) for k, v in self.images.items()},
            "depths": {k: _encode_array(v) for k, v in self.depths.items()},
        }
        if self.scene_objects is not None:
            out["scene_objects"] = self.scene_objects
        if self.camera_info is not None:
            out["camera_info"] = self.camera_info
        if self.keypoints is not None:
            out["keypoints"] = self.keypoints
        if self.is_grasping is not None:
            out["is_grasping"] = self.is_grasping
        if self.metadata:
            out["metadata"] = self.metadata
        return out


@dataclass
class PolicyAction:
    """一步动作：``values`` 已按 profile 的 action_names 排好序。

    ``values is None`` 表示本帧没有动作（求解中 / 等待宿主回告），宿主可保持
    上一帧命令。
    """

    values: np.ndarray | None
    names: list[str]
    intent: dict[str, Any] = field(default_factory=dict)
    done: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": None if self.values is None else np.asarray(self.values, dtype=float).tolist(),
            "action_names": list(self.names),
            "intent": self.intent,
            "done": bool(self.done),
        }


def observation_from_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """HTTP / CLI 入口：完整观测 → 策略 dict。"""
    return Observation.from_dict(payload).to_obs()
