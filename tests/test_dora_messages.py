"""Dora / Arrow / Forge 消息编解码（含 forge_msgs 缺失时的回退路径）。"""

from __future__ import annotations

import base64
import io
import json
import sys

import numpy as np
import pyarrow as pa
import pytest

from rekep_policy.dora.config import OutputsConfig
from rekep_policy.dora.messages import (
    decode_bool,
    decode_image,
    decode_joint_state,
    decode_json,
    decode_policy_command,
    decode_text,
    encode_action,
    encode_command_status,
    encode_json,
)


def _policy_command_batch(policy_id="default", command="start", request_id="", inputs=None):
    return pa.RecordBatch.from_pydict(
        {
            "policy_id": pa.array([policy_id]),
            "command": pa.array([command]),
            "request_id": pa.array([request_id]),
            "inputs_json": pa.array([json.dumps(inputs or {})]),
        }
    )


def _joint_state_batch(names, positions):
    return pa.RecordBatch.from_pydict(
        {
            "name": pa.array([list(names)]),
            "position": pa.array([list(positions)], type=pa.list_(pa.float64())),
            "velocity": pa.array([[]], type=pa.list_(pa.float64())),
            "effort": pa.array([[]], type=pa.list_(pa.float64())),
        }
    )


def _image_batch(frame: np.ndarray, encoding: str):
    height, width = frame.shape[:2]
    channels = 1 if frame.ndim == 2 else frame.shape[2]
    raw = np.ascontiguousarray(frame).tobytes()
    return pa.RecordBatch.from_pydict(
        {
            "height": pa.array([height], type=pa.uint32()),
            "width": pa.array([width], type=pa.uint32()),
            "encoding": pa.array([encoding]),
            "step": pa.array([width * channels * frame.dtype.itemsize], type=pa.uint32()),
            "data": pa.array([raw], type=pa.large_binary()),
        }
    )


def test_decode_text_and_json_forms():
    assert decode_text("hello") == "hello"
    assert decode_text(b'{"a": 1}') == '{"a": 1}'
    assert decode_text([123, 125]) == "{}"
    assert decode_text(pa.array(['{"ok": true}'])) == '{"ok": true}'
    assert decode_json(b'{"ok": true}') == {"ok": True}
    assert decode_json({"already": "dict"}) == {"already": "dict"}
    assert decode_json(pa.array(["[1, 2]"])) == [1, 2]


def test_decode_policy_command_arrow_generic_and_fallback(monkeypatch):
    batch = _policy_command_batch(
        policy_id="default",
        command="set_instruction",
        request_id="r1",
        inputs={"instruction": "pick cube"},
    )
    expected = {
        "policy_id": "default",
        "command": "set_instruction",
        "request_id": "r1",
        "inputs": {"instruction": "pick cube"},
    }
    assert decode_policy_command(batch) == expected
    # 通用 JSON 命令
    generic = decode_policy_command(json.dumps({"policy_id": "p", "command": "start"}))
    assert generic["policy_id"] == "p"
    assert generic["inputs"] == {}
    # forge_msgs 不可用时，按同布局 Arrow 回退
    monkeypatch.setitem(sys.modules, "forge_msgs", None)
    assert decode_policy_command(batch) == expected
    with pytest.raises(ValueError, match="policy_id"):
        decode_policy_command(json.dumps({"command": "start"}))


def test_decode_policy_command_with_forge_msgs():
    pytest.importorskip("forge_msgs")
    from forge_msgs import PolicyCommand

    batch = PolicyCommand.from_inputs(
        policy_id="default", command="reset_scene", inputs={"instruction": "x"}, request_id="r2"
    ).to_arrow()
    assert decode_policy_command(batch) == {
        "policy_id": "default",
        "command": "reset_scene",
        "request_id": "r2",
        "inputs": {"instruction": "x"},
    }


def test_decode_joint_state_arrow_generic_and_fallback(monkeypatch):
    batch = _joint_state_batch(["a", "b"], [0.1, 0.2])
    names, arr = decode_joint_state(batch)
    assert names == ["a", "b"]
    assert arr == pytest.approx([0.1, 0.2])

    names, arr = decode_joint_state({"state": [1, 2, 3], "state_names": ["x", "y", "z"]})
    assert names == ["x", "y", "z"]
    assert arr == pytest.approx([1, 2, 3])

    names, arr = decode_joint_state([1.5, 2.5])
    assert names is None
    assert arr == pytest.approx([1.5, 2.5])

    names, arr = decode_joint_state(pa.array([4.0, 5.0]))
    assert names is None
    assert arr == pytest.approx([4.0, 5.0])

    raw = io.BytesIO()
    np.save(raw, np.array([6.0, 7.0]))
    names, arr = decode_joint_state({"npy_b64": base64.b64encode(raw.getvalue()).decode()})
    assert names is None
    assert arr == pytest.approx([6.0, 7.0])

    monkeypatch.setitem(sys.modules, "forge_msgs", None)
    assert decode_joint_state(batch)[1] == pytest.approx([0.1, 0.2])
    with pytest.raises(ValueError, match="非有限"):
        decode_joint_state([1.0, float("nan")])
    with pytest.raises(ValueError, match="不一致"):
        decode_joint_state({"state": [1, 2], "state_names": ["x"]})


def test_decode_joint_state_with_forge_msgs():
    pytest.importorskip("forge_msgs")
    from forge_msgs import JointState

    batch = JointState(name=["a", "b"], position=[0.1, 0.2]).to_arrow()
    names, arr = decode_joint_state(batch)
    assert names == ["a", "b"]
    assert arr == pytest.approx([0.1, 0.2])


def test_decode_image_rgb_depth_and_fallback(monkeypatch):
    rgb = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    batch = _image_batch(rgb, "rgb8")
    assert np.array_equal(decode_image(batch), rgb)
    assert np.array_equal(decode_image(_image_batch(rgb[..., ::-1].copy(), "bgr8")), rgb)

    depth = np.array([[1.5, 2.0], [2.5, 3.0]], dtype=np.float32)
    depth_batch = _image_batch(depth, "32FC1")
    decoded_depth = decode_image(depth_batch)
    assert decoded_depth.dtype == np.float32
    assert np.allclose(decoded_depth, depth)

    mono = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    mono_batch = _image_batch(mono, "mono8")
    assert decode_image(mono_batch).shape == (2, 2, 3)
    assert np.array_equal(decode_image(mono_batch)[..., 0], mono)

    monkeypatch.setitem(sys.modules, "forge_msgs", None)
    assert np.array_equal(decode_image(batch), rgb)
    assert np.allclose(decode_image(depth_batch), depth)

    with pytest.raises(ValueError, match="不支持"):
        decode_image(_image_batch(rgb, "bogus"))


def test_decode_image_with_forge_msgs():
    pytest.importorskip("forge_msgs")
    from forge_msgs import Image

    rgb = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    out = decode_image(Image.from_numpy(rgb, encoding="rgb8").to_arrow())
    assert np.array_equal(out, rgb)
    bgr = Image.from_numpy(rgb[..., ::-1].copy(), encoding="bgr8").to_arrow()
    assert np.array_equal(decode_image(bgr), rgb)


def test_decode_bool_forms():
    assert decode_bool(True) is True
    assert decode_bool(0) is False
    assert decode_bool(json.dumps({"ok": True})) is True
    assert decode_bool(b"false") is False
    assert decode_bool(pa.array(['{"grasped": true}'])) is True
    with pytest.raises(ValueError):
        decode_bool({"unrelated": 1})


def test_encode_json_and_action_formats_fallback(monkeypatch):
    encoded = encode_json({"state": "READY"})
    assert json.loads(encoded[0].as_py()) == {"state": "READY"}

    names = ["a", "b"]
    monkeypatch.setitem(sys.modules, "forge_msgs", None)
    auto_config = OutputsConfig(action_format="auto")
    fallback = encode_action([1.0, 2.0], names, auto_config)
    decoded = json.loads(fallback[0].as_py())
    assert decoded["name"] == names
    assert decoded["position"] == pytest.approx([1.0, 2.0])
    assert decoded["effort"] == []

    json_config = OutputsConfig(action_format="json")
    payload = json.loads(
        encode_action([3.0, 4.0], names, json_config, emit_chunk_end=True)[0].as_py()
    )
    assert payload["position"] == pytest.approx([3.0, 4.0])
    assert payload["effort"] == pytest.approx([1.0, 1.0])

    arr_config = OutputsConfig(action_format="array")
    arr = encode_action([5.0, 6.0], names, arr_config)
    assert arr.to_pylist() == [[5.0, 6.0]]

    with pytest.raises(RuntimeError, match="forge-msgs"):
        encode_action([1.0, 2.0], names, OutputsConfig(action_format="joint_command"))
    with pytest.raises(ValueError, match="维度"):
        encode_action([1.0], names, auto_config)
    with pytest.raises(ValueError, match="非有限"):
        encode_action([float("nan"), 1.0], names, auto_config)


def test_encode_action_joint_command_with_forge_msgs():
    pytest.importorskip("forge_msgs")
    from forge_msgs import JointCommand

    names = ["a", "b"]
    value = encode_action(
        [1.0, 2.0], names, OutputsConfig(action_format="auto"), emit_chunk_end=True
    )
    command = JointCommand.from_arrow(value)
    assert command.name == names
    assert command.mode == "position"
    assert command.position == pytest.approx([1.0, 2.0])
    assert command.effort == pytest.approx([1.0, 1.0])


def test_encode_command_status_forge_and_fallback(monkeypatch):
    payload = {
        "policy_id": "default",
        "command": "describe",
        "request_id": "r1",
        "status": "done",
        "message": "",
        "outputs": {"action_names": ["a", "b"]},
    }
    monkeypatch.setitem(sys.modules, "forge_msgs", None)
    decoded = json.loads(encode_command_status(payload)[0].as_py())
    assert decoded["status"] == "done"
    assert decoded["outputs"] == {"action_names": ["a", "b"]}

    pytest.importorskip("forge_msgs")
    from forge_msgs import PolicyCommandStatus

    # importorskip 恢复不了已 monkeypatch 的模块，直接构造状态校验正式路径
    monkeypatch.undo()
    status = PolicyCommandStatus.from_arrow(encode_command_status(payload))
    assert status.policy_id == "default"
    assert status.command == "describe"
    assert status.status == "done"
    assert json.loads(status.outputs_json) == {"action_names": ["a", "b"]}
