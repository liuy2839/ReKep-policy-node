"""Dora / Arrow / Forge 消息编解码（纯函数，不持有 Node）。

优先使用 ``forge_msgs`` 的正式消息类型（``PolicyCommand`` / ``JointState`` /
``Image`` / ``JointCommand`` / ``PolicyCommandStatus``）；未安装时按同布局的
Arrow 数据或通用 JSON 解码，方便本地测试与非 Forge 宿主。

协议字段约定（与 PhyAgentOS Forge 数据面一致）：

- ``PolicyCommand``：``policy_id, command, request_id, inputs_json``
- ``JointState``：``name, position, velocity, effort``（也接受通用 JSON/数组）
- ``Image``：``height, width, encoding, step, data``
- 输出 ``JointCommand``：``name, mode='position', position, effort``
"""

from __future__ import annotations

import base64
import io
import json
from typing import Any

import numpy as np

from .config import OutputsConfig


# ---------------------------------------------------------------- text / json
def decode_text(value: Any) -> str:
    """把 Dora 传来的 JSON 文本负载还原成 str（str/bytes/list[int]/Arrow）。"""
    if value is None:
        raise ValueError("负载为空")
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return _decode_arrow_bytes(raw)
    if isinstance(value, np.ndarray):
        if value.dtype == np.uint8:
            return decode_text(value.tobytes())
        return decode_text(value.tolist())
    if hasattr(value, "to_pylist"):
        return _decode_rows(value.to_pylist())
    if hasattr(value, "as_py"):
        return decode_text(value.as_py())
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(v, int) for v in value):
            return bytes(int(v) for v in value).decode("utf-8")
        if len(value) == 1:
            return decode_text(value[0])
    raise TypeError(f"无法解码的负载类型：{type(value)!r}")


def _decode_rows(rows: Any) -> str:
    if not isinstance(rows, list):
        raise TypeError(f"期望行列表，收到 {type(rows)!r}")
    if len(rows) != 1:
        raise ValueError(f"期望单行负载，收到 {len(rows)} 行")
    row = rows[0]
    if isinstance(row, dict):
        if len(row) != 1:
            raise ValueError(f"期望单列负载，收到列 {sorted(row)}")
        return decode_text(next(iter(row.values())))
    return decode_text(row)


def _decode_arrow_bytes(raw: bytes) -> str:
    import pyarrow as pa

    batch = pa.ipc.open_stream(raw).read_next_batch()
    if batch.num_rows != 1 or batch.num_columns < 1:
        raise ValueError(
            f"期望 1 行 1 列，收到 {batch.num_rows} 行 {batch.num_columns} 列"
        )
    return str(batch.column(0)[0].as_py())


def decode_json(value: Any) -> Any:
    """``decode_text`` + ``json.loads``（也接受已经是 dict/list 的负载）。"""
    if isinstance(value, dict):
        return value
    obj = _try_json_object(value)
    if obj is not None:
        return obj
    return json.loads(decode_text(value))


def _try_json_object(value: Any) -> Any | None:
    """尝试把负载解释成 JSON 对象/数组；不是 JSON 形态时返回 None。"""
    if isinstance(value, dict):
        return value
    if isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, np.ndarray) and value.dtype != np.uint8:
        return value
    if isinstance(value, str):
        return json.loads(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
    if hasattr(value, "to_pylist"):
        rows = value.to_pylist()
        if len(rows) == 1 and isinstance(rows[0], str):
            return json.loads(rows[0])
        if isinstance(rows, list) and rows and not isinstance(rows[0], dict):
            return rows
        return None
    if hasattr(value, "as_py"):
        return _try_json_object(value.as_py())
    return None


# ----------------------------------------------------------------- arrow helpers
def _to_batch(value: Any):
    import pyarrow as pa

    if isinstance(value, pa.RecordBatch):
        return value
    if isinstance(value, pa.Table):
        batches = value.to_batches()
        if not batches:
            raise ValueError("Arrow table 为空")
        return batches[0]
    if isinstance(value, pa.StructArray):
        return pa.RecordBatch.from_arrays(
            [value.field(i) for i in range(value.type.num_fields)],
            names=[value.type.field(i).name for i in range(value.type.num_fields)],
        )
    if isinstance(value, (bytes, bytearray, memoryview)):
        return pa.ipc.open_stream(bytes(value)).read_next_batch()
    raise TypeError(f"无法解析的 Arrow 负载类型：{type(value)!r}")


def _cell(batch: Any, name: str) -> Any:
    if batch.num_rows != 1:
        raise ValueError(f"Arrow 消息应为 1 行，收到 {batch.num_rows} 行")
    if batch.num_columns == 0 or name not in batch.schema.names:
        raise ValueError(f"Arrow 消息缺少列 {name!r}")
    value = batch[name][0]
    return value.as_py() if hasattr(value, "as_py") else value


def _optional_cell(batch: Any, name: str, default: Any = None) -> Any:
    if batch.num_rows != 1:
        raise ValueError(f"Arrow 消息应为 1 行，收到 {batch.num_rows} 行")
    if batch.num_columns == 0 or name not in batch.schema.names:
        return default
    value = batch[name][0]
    return value.as_py() if hasattr(value, "as_py") else value


def _array_from_value(value: Any) -> np.ndarray:
    """通用数值数组：list / ndarray / npy_b64 / {b64,dtype,shape}。"""
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, dict):
        if "npy_b64" in value:
            raw = base64.b64decode(value["npy_b64"])
            return np.load(io.BytesIO(raw), allow_pickle=False)
        if "b64" in value:
            raw = base64.b64decode(value["b64"])
            arr = np.frombuffer(raw, dtype=value.get("dtype", "uint8"))
            shape = value.get("shape")
            return arr.reshape(shape) if shape is not None else arr
        if "data" in value:
            return _array_from_value(value["data"])
    if hasattr(value, "to_pylist"):
        value = value.to_pylist()
    if hasattr(value, "as_py"):
        value = value.as_py()
    return np.asarray(value)


# ------------------------------------------------------------------- commands
def decode_policy_command(value: Any) -> dict[str, Any]:
    """解码 ``PolicyCommand``：返回 ``{policy_id, command, request_id, inputs}``。"""
    if value is None:
        raise ValueError("policy_command 负载为空")

    generic = _try_json_object(value)
    if isinstance(generic, dict):
        return _normalize_command(generic)

    try:
        from forge_msgs import PolicyCommand
    except ImportError:
        PolicyCommand = None  # type: ignore[assignment]

    if PolicyCommand is not None:
        try:
            command = PolicyCommand.from_arrow(value)
            inputs = json.loads(command.inputs_json or "{}")
            if not isinstance(inputs, dict):
                raise ValueError("inputs_json 必须是 JSON 对象")
            return {
                "policy_id": str(command.policy_id),
                "command": str(command.command),
                "request_id": str(command.request_id or ""),
                "inputs": inputs,
            }
        except Exception:  # noqa: BLE001 - 非 Forge 布局时走通用 Arrow 回退
            pass

    batch = _to_batch(value)
    inputs = json.loads(str(_optional_cell(batch, "inputs_json", "{}") or "{}"))
    if not isinstance(inputs, dict):
        raise ValueError("inputs_json 必须是 JSON 对象")
    return {
        "policy_id": str(_cell(batch, "policy_id")),
        "command": str(_cell(batch, "command")),
        "request_id": str(_optional_cell(batch, "request_id", "") or ""),
        "inputs": inputs,
    }


def _normalize_command(raw: dict[str, Any]) -> dict[str, Any]:
    policy_id = str(raw.get("policy_id") or "")
    command = str(raw.get("command") or "")
    if not policy_id or not command:
        raise ValueError("命令缺少 policy_id 或 command")
    inputs = raw.get("inputs")
    if inputs is None and raw.get("inputs_json") is not None:
        inputs = json.loads(str(raw["inputs_json"]))
    if inputs is None:
        inputs = {
            k: v
            for k, v in raw.items()
            if k not in ("policy_id", "command", "request_id", "inputs", "inputs_json")
        }
    if not isinstance(inputs, dict):
        raise ValueError("命令 inputs 必须是 JSON 对象")
    return {
        "policy_id": policy_id,
        "command": command,
        "request_id": str(raw.get("request_id") or ""),
        "inputs": inputs,
    }


# --------------------------------------------------------------- joint state
def decode_joint_state(value: Any) -> tuple[list[str] | None, np.ndarray]:
    """解码状态：返回 ``(state_names | None, float64 向量)``。

    支持 Forge ``JointState``、``{state, state_names}`` / ``{name, position}``、
    纯数值数组以及 ``{"npy_b64": ...}``。
    """
    if value is None:
        raise ValueError("state 负载为空")

    generic = _try_json_object(value)
    if isinstance(generic, dict):
        if "position" in generic and "name" in generic:
            names = [str(n) for n in generic["name"]]
            positions = _array_from_value(generic["position"])
            return _finish_state(names, positions)
        if "state" in generic:
            positions = _array_from_value(generic["state"])
            raw_names = generic.get("state_names") or generic.get("name")
            names = [str(n) for n in raw_names] if raw_names is not None else None
            return _finish_state(names, positions)
        if "npy_b64" in generic or "b64" in generic:
            return _finish_state(None, _array_from_value(generic))
        raise ValueError("state JSON 缺少 state/position 字段")
    if isinstance(generic, list):
        return _finish_state(None, _array_from_value(generic))
    if isinstance(generic, np.ndarray):
        return _finish_state(None, generic)

    try:
        from forge_msgs import JointState
    except ImportError:
        JointState = None  # type: ignore[assignment]

    if JointState is not None:
        try:
            state = JointState.from_arrow(value)
            return _finish_state(list(state.name or []), np.asarray(state.position or []))
        except Exception:  # noqa: BLE001 - 非 Forge 布局时走通用 Arrow 回退
            pass

    batch = _to_batch(value)
    names = _optional_cell(batch, "name", None) or []
    positions = _optional_cell(batch, "position", None) or []
    return _finish_state([str(n) for n in names], _array_from_value(positions))


def _finish_state(names: list[str] | None, positions: Any) -> tuple[list[str] | None, np.ndarray]:
    arr = np.asarray(positions, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("state 不能为空")
    if not np.all(np.isfinite(arr)):
        raise ValueError("state 含非有限值")
    if names is not None:
        names = [str(n) for n in names]
        if names:
            if len(names) != arr.size:
                raise ValueError(
                    f"state 维度 {arr.size} 与 state_names 长度 {len(names)} 不一致"
                )
            if len(set(names)) != len(names):
                raise ValueError("state_names 不能有重名")
        else:
            names = None
    return names, arr


# --------------------------------------------------------------------- images
def decode_image(value: Any) -> np.ndarray:
    """解码图像/深度负载。

    返回 HxWx3 uint8（RGB，灰度会复制三通道）或二维深度数组
    （``32FC1`` → float32，``16UC1`` / ``mono16`` → uint16）。
    """
    if value is None:
        raise ValueError("图像负载为空")
    if isinstance(value, np.ndarray):
        return value.copy()
    generic = _try_json_object(value)
    if isinstance(generic, dict) and ("npy_b64" in generic or "b64" in generic):
        return _array_from_value(generic)
    if isinstance(generic, list):
        return _array_from_value(generic)
    if isinstance(generic, dict) and {"height", "width", "encoding", "data"} <= set(generic):
        step = generic.get("step")
        if step is None:
            step = int(generic["width"]) * _channels_for_encoding(str(generic["encoding"]))
        return _convert_encoding(
            _frame_from_fields(
                int(generic["height"]),
                int(generic["width"]),
                str(generic["encoding"]),
                int(step),
                generic["data"],
            ),
            str(generic["encoding"]),
        )

    inspect = None
    encoding = None
    frame = None
    try:
        from forge_msgs import Image
    except ImportError:
        Image = None  # type: ignore[assignment]
    if Image is not None:
        try:
            inspect = Image.from_arrow(value)
            encoding = str(inspect.encoding)
            frame = inspect.to_numpy() if hasattr(inspect, "to_numpy") else None
            if frame is None:
                frame = _frame_from_fields(
                    inspect.height, inspect.width, encoding, inspect.step, inspect.data
                )
        except Exception:  # noqa: BLE001 - 兼容手写/旧布局 Arrow 消息
            inspect = None
            encoding = None
            frame = None
    if frame is None:
        batch = _to_batch(value)
        height = int(_cell(batch, "height"))
        width = int(_cell(batch, "width"))
        encoding = str(_cell(batch, "encoding"))
        step = int(_cell(batch, "step"))
        data = _cell(batch, "data")
        frame = _frame_from_fields(height, width, encoding, step, data)

    return _convert_encoding(np.asarray(frame), encoding)


def _channels_for_encoding(encoding: str) -> int:
    if encoding in ("rgba8", "bgra8"):
        return 4
    if encoding in ("rgb8", "bgr8"):
        return 3
    return 1


def _frame_from_fields(height: int, width: int, encoding: str, step: int, data: Any) -> np.ndarray:
    raw = bytes(data) if not isinstance(data, bytes) else data
    if encoding in ("32FC1", "32SC1"):
        dtype = "<f4" if encoding == "32FC1" else "<i4"
        itemsize = 4
        channels = 1
    elif encoding in ("16UC1", "mono16"):
        dtype = "<u2"
        itemsize = 2
        channels = 1
    else:
        dtype = "uint8"
        itemsize = 1
        channels = 3 if encoding in ("rgb8", "bgr8", "rgba8", "bgra8") else 1
    if encoding in ("rgba8", "bgra8"):
        channels = 4
    item = np.dtype(dtype)
    if step == width * channels * item.itemsize:
        arr = np.frombuffer(raw, dtype=item, count=height * width * channels)
        arr = arr.reshape(height, width, channels)
        if channels == 1:
            arr = arr[..., 0]
    else:
        arr = np.ndarray(
            (height, width, channels),
            dtype=item,
            buffer=raw,
            strides=(step, channels * item.itemsize, item.itemsize),
        ).copy()
        if channels == 1:
            arr = arr[..., 0]
    return arr


def _convert_encoding(frame: np.ndarray, encoding: str) -> np.ndarray:
    if encoding in ("rgb8", "RGB8"):
        return frame
    if encoding in ("bgr8", "BGR8"):
        return frame[..., ::-1]
    if encoding in ("rgba8", "RGBA8"):
        return frame[..., :3]
    if encoding in ("bgra8", "BGRA8"):
        return frame[..., [2, 1, 0]]
    if encoding in ("mono8", "8UC1", "MONO8"):
        if frame.ndim == 2:
            return np.repeat(frame[..., None], 3, axis=-1)
        return frame
    if encoding == "32FC1":
        return frame.astype(np.float32)
    if encoding in ("16UC1", "mono16"):
        return frame.astype(np.uint16)
    if encoding == "32SC1":
        return frame.astype(np.int32)
    raise ValueError(f"不支持的图像编码：{encoding!r}")


# ------------------------------------------------------------------ booleans
def decode_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    generic = _try_json_object(value)
    if isinstance(generic, bool):
        return generic
    if isinstance(generic, dict):
        for key in ("ok", "success", "grasped", "value"):
            if key in generic:
                return decode_bool(generic[key])
    if isinstance(generic, (int, float)) and generic in (0, 1):
        return bool(generic)
    if isinstance(generic, str):
        text = generic.strip().lower()
        if text in ("1", "true", "yes", "ok", "success"):
            return True
        if text in ("0", "false", "no", "fail", "failed"):
            return False
    raise ValueError("无法把负载解析为布尔值")


# ------------------------------------------------------------------- encoders
def encode_json(payload: Any) -> Any:
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    try:
        import pyarrow as pa

        return pa.array([text])
    except ImportError:
        return text


def encode_action(
    values: Any,
    names: list[str] | tuple[str, ...],
    config: OutputsConfig,
    *,
    emit_chunk_end: bool = False,
    chunk_end_sentinel: float = 1.0,
) -> Any:
    """动作向量 → Forge ``JointCommand``（或 JSON / 数值数组，按配置回退）。"""
    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    name_list = [str(n) for n in names]
    if vector.size != len(name_list):
        raise ValueError(f"动作维度 {vector.size} 与 action_names 长度 {len(name_list)} 不一致")
    if not np.all(np.isfinite(vector)):
        raise ValueError("动作含非有限值（NaN/Inf）")
    positions = [float(v) for v in vector]
    effort = [float(chunk_end_sentinel)] * len(name_list) if emit_chunk_end else []

    if config.action_format in ("auto", "joint_command"):
        try:
            from forge_msgs import JointCommand
        except ImportError:
            if config.action_format == "joint_command":
                raise RuntimeError(
                    "outputs.action_format=joint_command 需要安装 forge-msgs（pip install -e '.[dora]'）"
                )
        else:
            return JointCommand(
                name=name_list,
                mode="position",
                position=positions,
                effort=effort,
            ).to_arrow()

    if config.action_format == "array":
        import pyarrow as pa

        return pa.array([positions], type=pa.list_(pa.float64()))

    return encode_json(
        {
            "name": name_list,
            "mode": "position",
            "position": positions,
            "effort": effort,
        }
    )


def encode_command_status(payload: dict[str, Any]) -> Any:
    """命令回执 → Forge ``PolicyCommandStatus``（或 JSON 回退）。"""
    policy_id = str(payload.get("policy_id") or "")
    command = str(payload.get("command") or "")
    status = str(payload.get("status") or "done")
    message = str(payload.get("message") or "")
    request_id = str(payload.get("request_id") or "")
    outputs = payload.get("outputs") or {}
    if isinstance(outputs, str):
        outputs_json = outputs
        outputs_dict = json.loads(outputs) if outputs else {}
    else:
        outputs_dict = dict(outputs)
        outputs_json = json.dumps(outputs_dict, ensure_ascii=False, separators=(",", ":"))

    try:
        from forge_msgs import PolicyCommandStatus
    except ImportError:
        return encode_json(
            {
                "policy_id": policy_id,
                "command": command,
                "request_id": request_id,
                "status": status,
                "message": message,
                "outputs": outputs_dict,
                "outputs_json": outputs_json,
            }
        )
    return PolicyCommandStatus(
        policy_id=policy_id,
        command=command,
        request_id=request_id,
        status=status,
        message=message,
        outputs_json=outputs_json,
    ).to_arrow()


__all__ = [
    "decode_bool",
    "decode_image",
    "decode_joint_state",
    "decode_json",
    "decode_policy_command",
    "decode_text",
    "encode_action",
    "encode_command_status",
    "encode_json",
]
