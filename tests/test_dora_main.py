"""Dora 入口：事件循环、出站编码与错误映射（注入假 Node / 假策略）。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa

from rekep_policy.dora.config import (
    DoraNodeConfig,
    InputsConfig,
    ObservationConfig,
    OutputsConfig,
    RuntimeConfig,
)
from rekep_policy.dora.main import run_node

ROOT = Path(__file__).resolve().parents[1]
ACTION_NAMES = tuple(f"ee_pose.{i}" for i in range(7)) + ("gripper.0",)
STATE = [0.3, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0, -1.0]
POSE_ACTION = [0.4, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0, -1.0]
SCENE_OBJECTS = [{"name": "red_cube", "type": "rigid", "position": [0.4, 0.0, 0.1]}]


def command_batch(policy_id="default", command="start", request_id="", inputs=None):
    return pa.RecordBatch.from_pydict(
        {
            "policy_id": pa.array([policy_id]),
            "command": pa.array([command]),
            "request_id": pa.array([request_id]),
            "inputs_json": pa.array([json.dumps(inputs or {})]),
        }
    )


def state_batch(names, positions):
    return pa.RecordBatch.from_pydict(
        {
            "name": pa.array([list(names)]),
            "position": pa.array([list(positions)], type=pa.list_(pa.float64())),
            "velocity": pa.array([[]], type=pa.list_(pa.float64())),
            "effort": pa.array([[]], type=pa.list_(pa.float64())),
        }
    )


def image_batch(rgb: np.ndarray):
    height, width = rgb.shape[:2]
    return pa.RecordBatch.from_pydict(
        {
            "height": pa.array([height], type=pa.uint32()),
            "width": pa.array([width], type=pa.uint32()),
            "encoding": pa.array(["rgb8"]),
            "step": pa.array([width * 3], type=pa.uint32()),
            "data": pa.array([rgb.tobytes()], type=pa.large_binary()),
        }
    )


class FakeService:
    def __init__(self) -> None:
        self.instruction = "pick the red cube"
        self.policy = SimpleNamespace(
            profile=SimpleNamespace(action_names=ACTION_NAMES, action_space="ee")
        )
        self.acts: list[dict] = []
        self.grasps: list[bool] = []

    def set_instruction(self, payload):
        self.instruction = payload["instruction"]
        return {"ok": True}

    def reset(self, payload):
        if payload.get("instruction"):
            self.instruction = payload["instruction"]
        return {"ok": True}

    def act(self, observation):
        self.acts.append(observation)
        return {
            "action": POSE_ACTION,
            "action_names": list(ACTION_NAMES),
            "intent": {"type": "cartesian", "gripper": "open"},
            "done": False,
            "finished": False,
            "plan": {
                "plan_id": "p1",
                "num_stages": 2,
                "source": "template",
                "grasp_keypoints": [0, -1],
                "release_keypoints": [-1, 0],
            },
        }

    def report_grasp(self, payload):
        self.grasps.append(bool(payload["ok"]))
        return {"ok": True}


class FakeNode:
    """按生成器逐个产出事件；send_output 记录到 self.outputs。"""

    def __init__(self, factory):
        self.outputs: list[tuple] = []
        self._factory = factory

    def __iter__(self):
        yield from self._factory(self)

    def send_output(self, port, value, metadata=None):
        self.outputs.append((port, value, metadata or {}))


def make_config(*, action_format="json", inputs=None):
    return DoraNodeConfig(
        policy_id="default",
        policy_config=ROOT / "configs" / "policy.yaml",
        inputs=inputs
        or InputsConfig(
            images={"image/head": "image/head"},
            extras={"scene_objects": "scene_objects"},
        ),
        outputs=OutputsConfig(action_format=action_format),
        observation=ObservationConfig(state_names=ACTION_NAMES),
        runtime=RuntimeConfig(
            inference_deadline_ms=5000,
            feedback_timeout_ms=0,
            observation_timeout_ms=0,
            exit_on_result=True,
        ),
    )


def test_run_node_end_to_end_with_worker_thread():
    config = make_config(action_format="json")
    service = FakeService()
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)

    def events(node):
        yield {"type": "INPUT", "id": "policy_command", "value":
               command_batch(command="start")}
        yield {"type": "INPUT", "id": "policy_command", "value":
               command_batch(command="set_instruction",
                             inputs={"instruction": "pick the red cube"})}
        yield {"type": "INPUT", "id": "policy_command", "value":
               command_batch(command="reset_scene")}
        yield {"type": "INPUT", "id": "proprio_state", "value":
               state_batch(ACTION_NAMES, STATE)}
        yield {"type": "INPUT", "id": "image/head", "value": image_batch(rgb)}
        yield {"type": "INPUT", "id": "scene_objects", "value":
               json.dumps(SCENE_OBJECTS)}
        deadline = time.monotonic() + 3
        while not any(port == "action" for port, _, _ in node.outputs):
            assert time.monotonic() < deadline, "worker did not produce action"
            time.sleep(0.001)
            yield {"type": "INPUT", "id": "tick"}
        yield {"type": "INPUT", "id": "grasp_feedback", "value": '{"ok": true}'}
        yield {"type": "INPUT", "id": "benchmark_result", "value": b""}
        yield {"type": "STOP"}

    node = FakeNode(events)
    rc = run_node(config, node=node, service=service, log=lambda _m: None)
    assert rc == 0
    ports = [port for port, _, _ in node.outputs]
    assert "action" in ports
    assert "policy_state" in ports
    assert "policy_command_status" in ports
    assert "policy_error" not in ports
    action_payload = json.loads(
        [value for port, value, _ in node.outputs if port == "action"][0][0].as_py()
    )
    assert action_payload["name"] == list(ACTION_NAMES)
    assert action_payload["position"] == POSE_ACTION
    action_meta = [meta for port, _, meta in node.outputs if port == "action"][0]
    assert action_meta["intent_type"] == "cartesian"
    assert "action_id" in action_meta
    assert service.grasps == [True]
    assert len(service.acts) == 1
    assert service.acts[0]["scene_objects"][0]["name"] == "red_cube"
    # benchmark_result 后进入 DONE 并退出
    states = [
        json.loads(value[0].as_py())
        for port, value, _ in node.outputs
        if port == "policy_state"
    ]
    assert any(state["state"] == "DONE" for state in states)


def test_run_node_invalid_payload_fails_closed():
    config = make_config()
    node = FakeNode(
        lambda _node: iter(
            [
                {"type": "INPUT", "id": "policy_command", "value": "not-json"},
                {"type": "STOP"},
            ]
        )
    )
    rc = run_node(config, node=node, service=FakeService(), log=lambda _m: None)
    assert rc == 1
    errors = [
        json.loads(value[0].as_py())
        for port, value, _ in node.outputs
        if port == "policy_error"
    ]
    assert errors and errors[-1]["code"] == "invalid_input"


def test_run_node_transport_error_and_exit_on_result_false():
    config = make_config()
    node = FakeNode(lambda _node: iter([{"type": "ERROR", "error": "transport"}]))
    assert run_node(config, node=node, service=FakeService(), log=lambda _m: None) == 1
    errors = [
        json.loads(value[0].as_py())
        for port, value, _ in node.outputs
        if port == "policy_error"
    ]
    assert errors[-1]["code"] == "transport_error"

    # exit_on_result=false：收到 result 后不退出，继续处理 STOP 返回 0
    config2 = make_config()
    from dataclasses import replace

    config2 = replace(
        config2,
        runtime=replace(config2.runtime, exit_on_result=False),
    )
    node2 = FakeNode(
        lambda _node: iter(
            [
                {"type": "INPUT", "id": "benchmark_result", "value": b""},
                {"type": "INPUT", "id": "tick"},
                {"type": "STOP"},
            ]
        )
    )
    assert run_node(config2, node=node2, service=FakeService(), log=lambda _m: None) == 0
    states = [
        json.loads(value[0].as_py())
        for port, value, _ in node2.outputs
        if port == "policy_state"
    ]
    assert any(state["state"] == "DONE" for state in states)


def test_run_node_default_action_format_uses_forge_when_available():
    import pytest

    pytest.importorskip("forge_msgs")
    from forge_msgs import JointCommand

    config = make_config(action_format="auto")
    service = FakeService()
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)

    def events(node):
        yield {"type": "INPUT", "id": "policy_command", "value":
               command_batch(command="start")}
        yield {"type": "INPUT", "id": "policy_command", "value":
               command_batch(command="set_instruction",
                             inputs={"instruction": "pick"})}
        yield {"type": "INPUT", "id": "policy_command", "value":
               command_batch(command="reset_scene")}
        yield {"type": "INPUT", "id": "proprio_state", "value":
               state_batch(ACTION_NAMES, STATE)}
        yield {"type": "INPUT", "id": "image/head", "value": image_batch(rgb)}
        yield {"type": "INPUT", "id": "scene_objects", "value":
               json.dumps(SCENE_OBJECTS)}
        deadline = time.monotonic() + 3
        while not any(port == "action" for port, _, _ in node.outputs):
            assert time.monotonic() < deadline
            time.sleep(0.001)
            yield {"type": "INPUT", "id": "tick"}
        yield {"type": "STOP"}

    node = FakeNode(events)
    assert run_node(config, node=node, service=service, log=lambda _m: None) == 0
    action_value = [value for port, value, _ in node.outputs if port == "action"][0]
    command = JointCommand.from_arrow(action_value)
    assert command.name == list(ACTION_NAMES)
    assert command.position == POSE_ACTION
