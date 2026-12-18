"""Dora 运行时：观测装配、生命周期状态机、身份对齐、超时与错误上报。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rekep_policy.errors import PolicyError
from rekep_policy.dora.config import (
    DoraNodeConfig,
    InputsConfig,
    ObservationConfig,
    OutputsConfig,
    RuntimeConfig,
)
from rekep_policy.dora.runtime import DoraPolicyRuntime

ROOT = Path(__file__).resolve().parents[1]
ACTION_NAMES = tuple(f"ee_pose.{i}" for i in range(7)) + ("gripper.0",)
STATE = [0.3, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0, -1.0]
POSE_ACTION = [0.4, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0, -1.0]
SCENE_OBJECTS = [{"name": "red_cube", "type": "rigid", "position": [0.4, 0.0, 0.1]}]


class Clock:
    def __init__(self) -> None:
        self.value = 10.0

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


class FakeWorker:
    def __init__(self) -> None:
        self.busy = False
        self.jobs: list[tuple] = []
        self.result = None
        self.closed = False

    def submit(self, token, observation):
        assert not self.busy
        self.busy = True
        self.jobs.append((token, observation))

    def complete(self, response=None, error=None):
        token = self.jobs[-1][0]
        if response is None and error is None:
            response = action_response()
        self.result = (token, response, error)

    def poll(self):
        result, self.result = self.result, None
        if result is not None:
            self.busy = False
        return result

    def close(self):
        self.closed = True


class FakeService:
    def __init__(self) -> None:
        self.instruction = "pick the red cube"
        self.policy = SimpleNamespace(
            profile=SimpleNamespace(action_names=ACTION_NAMES, action_space="ee")
        )
        self.acts: list[dict] = []
        self.instructions: list[dict] = []
        self.resets: list[dict] = []
        self.grasps: list[bool] = []
        self.errors: list[BaseException] = []

    def set_instruction(self, payload):
        self.instruction = payload["instruction"]
        self.instructions.append(payload)
        return {"ok": True}

    def reset(self, payload):
        if payload.get("instruction"):
            self.instruction = payload["instruction"]
        self.resets.append(payload)
        return {"ok": True}

    def act(self, observation):
        self.acts.append(observation)
        if self.errors:
            raise self.errors.pop(0)
        return action_response()

    def report_grasp(self, payload):
        self.grasps.append(bool(payload["ok"]))
        return {"ok": True, "grasp": bool(payload["ok"]), "next": {"type": "done"}}


def action_response(values=None, intent_type="cartesian", done=False, plan=None):
    return {
        "action": list(values if values is not None else POSE_ACTION),
        "action_names": list(ACTION_NAMES),
        "intent": {"type": intent_type},
        "done": bool(done),
        "finished": bool(done),
        "plan": plan
        if plan is not None
        else {
            "plan_id": "p1",
            "num_stages": 2,
            "source": "template",
            "grasp_keypoints": [0, -1],
            "release_keypoints": [-1, 0],
        },
    }


def make_config(
    *,
    sync="legacy_lockstep",
    state_names=ACTION_NAMES,
    runtime=None,
    auto_start=False,
    assume_grasp_success=True,
    outputs=None,
    include_ports=True,
):
    inputs = (
        InputsConfig(
            images={"image/head": "image/head"},
            extras={"scene_objects": "scene_objects"},
        )
        if include_ports
        else InputsConfig()
    )
    return DoraNodeConfig(
        policy_id="default",
        auto_start=auto_start,
        policy_config=ROOT / "configs" / "policy.yaml",
        assume_grasp_success=assume_grasp_success,
        inputs=inputs,
        outputs=outputs or OutputsConfig(),
        observation=ObservationConfig(
            state_names=tuple(state_names), synchronization=sync
        ),
        runtime=runtime
        or RuntimeConfig(
            inference_deadline_ms=0,
            feedback_timeout_ms=0,
            observation_timeout_ms=0,
            exit_on_result=True,
        ),
    )


def make_rig(config=None, service=None, worker=None):
    service = service or FakeService()
    worker = worker or FakeWorker()
    clock = Clock()
    outputs: list[tuple] = []

    def emit(port, payload, metadata):
        outputs.append((port, payload, metadata))

    runtime = DoraPolicyRuntime(
        config or make_config(),
        service,
        emit,
        log=lambda _m: None,
        clock=clock,
        worker=worker,
    )
    return runtime, service, worker, outputs, clock


def sent(outputs, port):
    return [payload for p, payload, _ in outputs if p == port]


def feed_frame(runtime, *, metadata=None, last_action_id=None, state=STATE):
    meta = dict(metadata or {})
    if last_action_id is not None:
        meta["last_action_id"] = last_action_id
    runtime.observe("proprio_state", state, meta)
    runtime.observe("image/head", np.zeros((2, 2, 3), dtype=np.uint8), meta)
    runtime.observe("scene_objects", json.dumps(SCENE_OBJECTS), meta)


def start_episode(runtime, *, instruction="pick the red cube"):
    runtime.command("default", "start", {})
    runtime.command("default", "set_instruction", {"instruction": instruction})
    runtime.command("default", "reset_scene", {})


def identity(step=0, *, epoch="epoch1", episode="task0", version=1):
    return {
        "episode_id": episode,
        "epoch": epoch,
        "obs_id": f"{epoch}:{step}",
        "step_id": step,
        "instruction_version": version,
    }


def test_legacy_lockstep_flow_and_implicit_ack():
    runtime, _service, worker, outputs, _clock = make_rig()
    assert runtime.phase == "IDLE"

    runtime.command("default", "start", {})
    runtime.command("default", "set_instruction", {"instruction": "pick the red cube"})
    assert runtime.phase == "WAIT_RESET"
    runtime.command("default", "reset_scene", {})
    assert runtime.phase == "WAIT_OBSERVATION"
    assert any(s["command"] == "reset_scene" and s["status"] == "done"
               for s in sent(outputs, "policy_command_status"))

    # 不完整观测不触发推理
    runtime.observe("proprio_state", STATE, {})
    runtime.observe("image/head", np.zeros((2, 2, 3), dtype=np.uint8), {})
    assert worker.jobs == []
    runtime.observe("scene_objects", json.dumps(SCENE_OBJECTS), {})
    assert len(worker.jobs) == 1
    assert runtime.phase == "INFER"

    payload = worker.jobs[0][1]
    assert payload["state_names"] == list(ACTION_NAMES)
    assert payload["state"] == pytest.approx(STATE)
    assert payload["images"]["image/head"].shape == (2, 2, 3)
    assert payload["scene_objects"][0]["name"] == "red_cube"

    worker.complete(action_response())
    runtime.tick()
    actions = sent(outputs, "action")
    assert len(actions) == 1
    assert actions[0]["values"] == pytest.approx(POSE_ACTION)
    assert actions[0]["names"] == list(ACTION_NAMES)
    assert actions[0]["intent"] == {"type": "cartesian"}
    assert runtime.phase == "WAIT_ACK"
    action_meta = [m for p, _, m in outputs if p == "action"][0]
    action_id = action_meta["action_id"]
    assert action_meta["intent_type"] == "cartesian"
    assert action_meta["episode_id"] == "legacy"
    assert action_meta["step_id"] == 0

    states = sent(outputs, "policy_state")
    assert any(s["state"] == "WAIT_ACK" and s["action_id"] == action_id for s in states)
    assert any(s.get("plan", {}).get("plan_id") == "p1" for s in states)

    # 下一帧完整观测隐式确认上一动作，并触发下一次推理
    feed_frame(runtime)
    assert len(worker.jobs) == 2
    assert len(runtime.history) == 1
    assert runtime.history[0]["action_id"] == action_id

    worker.complete(action_response(values=[0.0] * 8, intent_type="close_gripper"))
    runtime.tick()
    close_actions = sent(outputs, "action")
    assert len(close_actions) == 2
    assert close_actions[-1]["intent"] == {"type": "close_gripper"}


def test_auto_start_legacy_accepts_observation_without_commands():
    runtime, _service, worker, _outputs, _clock = make_rig(make_config(auto_start=True))
    assert runtime.phase == "WAIT_OBSERVATION"
    feed_frame(runtime)
    assert len(worker.jobs) == 1


def test_correlated_identity_early_parts_and_ack():
    config = make_config(sync="correlated_observation")
    runtime, _service, worker, outputs, _clock = make_rig(config)
    runtime.command("default", "start", {})
    runtime.command("default", "set_instruction", {"instruction": "pick the red cube"})

    # 观测先于 reset_scene 到达：按身份缓存，reset 绑定后回放
    meta0 = identity(0)
    runtime.observe("proprio_state", STATE, meta0)
    runtime.observe("image/head", np.zeros((2, 2, 3), dtype=np.uint8), meta0)
    runtime.observe("scene_objects", json.dumps(SCENE_OBJECTS), meta0)
    assert worker.jobs == []

    runtime.command("default", "reset_scene", identity(0))
    assert runtime.phase == "INFER"
    assert len(worker.jobs) == 1
    assert worker.jobs[0][1]["metadata"]["episode_id"] == "task0"

    worker.complete(action_response())
    runtime.tick()
    actions = [(payload, metadata) for p, payload, metadata in outputs if p == "action"]
    assert len(actions) == 1
    _, action_meta = actions[0]
    action_id = action_meta["action_id"]
    assert action_meta["epoch"] == "epoch1"
    assert action_meta["step_id"] == 0
    assert action_meta["episode_id"] == "task0"
    assert action_meta["instruction_version"] == 1
    assert action_meta["row_index"] == 0

    # 下一帧缺少 last_action_id -> 严格模式失败并停止动作
    feed_frame(runtime, metadata=identity(1))
    assert runtime.failed
    errors = sent(outputs, "policy_error")
    assert errors[-1]["code"] == "invalid_feedback"
    assert errors[-1]["step_id"] == 1
    assert len(worker.jobs) == 1

    # 另一回合：正确 ack 被接受并推进到下一帧推理
    runtime2, _svc2, worker2, outputs2, _clock2 = make_rig(make_config(sync="correlated_observation"))
    runtime2.command("default", "start", {})
    runtime2.command("default", "set_instruction", {"instruction": "pick the red cube"})
    runtime2.command("default", "reset_scene", identity(0))
    feed_frame(runtime2, metadata=identity(0))
    worker2.complete(action_response())
    runtime2.tick()
    action_id2 = [m for p, _, m in outputs2 if p == "action"][0]["action_id"]
    feed_frame(runtime2, metadata=identity(1), last_action_id=action_id2)
    assert not runtime2.failed
    assert len(worker2.jobs) == 2
    assert len(runtime2.history) == 1
    assert runtime2.history[0]["action_id"] == action_id2
    assert worker2.jobs[-1][1]["metadata"]["step_id"] == 1

    # 缺身份的严格 reset 直接报错
    runtime3, _svc3, _worker3, outputs3, _clock3 = make_rig(make_config(sync="correlated_observation"))
    runtime3.command("default", "start", {})
    runtime3.command("default", "set_instruction", {"instruction": "pick"})
    runtime3.command("default", "reset_scene", {})
    assert runtime3.failed
    errors3 = sent(outputs3, "policy_error")
    assert errors3[-1]["code"] == "missing_identity"


def test_state_names_validation_and_relabel():
    config = make_config(state_names=("a", "b"), include_ports=False)
    runtime, _service, worker, outputs, _clock = make_rig(config)
    runtime.command("default", "start", {})
    runtime.command("default", "set_instruction", {"instruction": "pick"})
    runtime.command("default", "reset_scene", {})
    runtime.observe("proprio_state", [1.0, 2.0], {})
    assert len(worker.jobs) == 1
    assert worker.jobs[0][1]["state_names"] == ["a", "b"]

    runtime2, _svc2, _worker2, outputs2, _clock2 = make_rig(config)
    runtime2.command("default", "start", {})
    runtime2.command("default", "set_instruction", {"instruction": "pick"})
    runtime2.command("default", "reset_scene", {})
    runtime2.observe(
        "proprio_state", {"name": ["x", "y"], "position": [1.0, 2.0]}, {}
    )
    assert runtime2.failed
    assert sent(outputs2, "policy_error")[-1]["code"] == "invalid_observation"


def test_describe_grasp_feedback_and_policy_id_filter():
    runtime, service, _worker, outputs, _clock = make_rig()
    runtime.command("other", "start", {})
    assert outputs == []

    runtime.command("default", "describe", {}, request_id="req-1")
    statuses = sent(outputs, "policy_command_status")
    assert len(statuses) == 1
    assert statuses[0]["command"] == "describe"
    assert statuses[0]["status"] == "done"
    contract = statuses[0]["outputs"]
    assert contract["policy_id"] == "default"
    assert contract["action_names"] == list(ACTION_NAMES)
    assert contract["action_type"] == "ee"
    assert contract["state_names"] == list(ACTION_NAMES)

    runtime.grasp_feedback(True)
    assert service.grasps == [True]
    states = sent(outputs, "policy_state")
    assert states[-1]["grasp_ok"] is True


def test_policy_error_from_step_is_reported():
    service = FakeService()
    service.errors = [PolicyError("NO_INSTRUCTION", "宿主未下发任务指令")]
    runtime, _service, worker, outputs, _clock = make_rig(service=service)
    runtime.command("default", "start", {})
    runtime.command("default", "set_instruction", {"instruction": "pick"})
    runtime.command("default", "reset_scene", {})
    feed_frame(runtime)
    worker.complete(error=PolicyError("NO_INSTRUCTION", "宿主未下发任务指令"))
    runtime.tick()
    assert runtime.failed
    errors = sent(outputs, "policy_error")
    assert errors[-1]["code"] == "no_instruction"
    assert errors[-1]["policy_code"] == "NO_INSTRUCTION"
    assert sent(outputs, "action") == []


def test_timeouts_fail_once():
    # 推理超时
    config = make_config(
        runtime=RuntimeConfig(
            inference_deadline_ms=10,
            feedback_timeout_ms=0,
            observation_timeout_ms=0,
        )
    )
    runtime, _svc, worker, outputs, clock = make_rig(config)
    start_episode(runtime)
    feed_frame(runtime)
    assert runtime.phase == "INFER"
    clock.advance(0.02)
    runtime.tick()
    runtime.tick()
    assert runtime.failed
    assert [e["code"] for e in sent(outputs, "policy_error")] == ["inference_timeout"]
    assert worker.busy  # 未完成的后台结果后续到达也会被 token/generation 丢弃

    # 抓取/动作确认超时
    config = make_config(
        runtime=RuntimeConfig(
            inference_deadline_ms=0, feedback_timeout_ms=10, observation_timeout_ms=0
        )
    )
    runtime, _svc, worker, outputs, clock = make_rig(config)
    start_episode(runtime)
    feed_frame(runtime)
    worker.complete(action_response())
    runtime.tick()
    assert len(sent(outputs, "action")) == 1
    clock.advance(0.02)
    runtime.tick()
    assert [e["code"] for e in sent(outputs, "policy_error")] == ["feedback_timeout"]

    # 首帧观测超时
    config = make_config(
        runtime=RuntimeConfig(
            inference_deadline_ms=0, feedback_timeout_ms=0, observation_timeout_ms=10
        )
    )
    runtime, _svc, _worker, outputs, clock = make_rig(config)
    start_episode(runtime)
    clock.advance(0.02)
    runtime.tick()
    assert [e["code"] for e in sent(outputs, "policy_error")] == ["observation_timeout"]


def test_unsupported_command_and_result_end_state():
    runtime, _svc, _worker, outputs, _clock = make_rig()
    runtime.command("default", "start", {})
    runtime.command("default", "jump", {})
    assert runtime.failed
    assert sent(outputs, "policy_error")[-1]["code"] == "unsupported_command"
    assert sent(outputs, "policy_command_status")[-1]["status"] == "error"

    runtime2, _svc2, _worker2, outputs2, _clock2 = make_rig()
    runtime2.command("default", "start", {})
    runtime2.result()
    assert runtime2.phase == "DONE"
    assert sent(outputs2, "policy_state")[-1]["state"] == "DONE"


def test_new_instruction_clears_previous_task_plan_history_and_static_obs():
    runtime, _service, worker, outputs, _clock = make_rig(make_config(include_ports=False))
    runtime.command("default", "start", {})
    runtime.command(
        "default",
        "set_instruction",
        {"instruction": "task1", "scene_objects": SCENE_OBJECTS},
    )
    runtime.command("default", "reset_scene", {})
    runtime.observe("proprio_state", STATE, {})
    assert len(worker.jobs) == 1
    assert worker.jobs[0][1]["scene_objects"] == SCENE_OBJECTS
    worker.complete(action_response(plan={
        "plan_id": "old-plan",
        "num_stages": 2,
        "source": "template",
        "grasp_keypoints": [0, -1],
        "release_keypoints": [-1, 0],
    }))
    runtime.tick()
    assert sent(outputs, "policy_state")[-1]["plan"]["plan_id"] == "old-plan"
    runtime.observe("proprio_state", STATE, {})
    assert len(runtime.history) == 1

    outputs.clear()
    runtime.command("default", "set_instruction", {"instruction": "task2"})
    assert runtime._last_plan is None
    assert len(runtime.history) == 0
    assert "plan" not in sent(outputs, "policy_state")[-1]

    # 旧任务尚未返回的后台结果即使完成，也不能触发新任务动作。
    worker.complete(action_response())
    runtime.tick()
    runtime.command("default", "reset_scene", {})
    runtime.observe("proprio_state", STATE, {})
    payload = worker.jobs[-1][1]
    assert "scene_objects" not in payload
    assert "plan" not in sent(outputs, "policy_state")[-1]


def test_early_observations_from_previous_task_are_not_replayed():
    legacy, _service, worker, _outputs, _clock = make_rig()
    legacy.command("default", "start", {})
    feed_frame(legacy)
    assert legacy.legacy_early
    assert worker.jobs == []
    legacy.command("default", "set_instruction", {"instruction": "task1"})
    assert legacy.legacy_early == {}
    legacy.command("default", "reset_scene", {})
    assert worker.jobs == []

    strict, _service2, worker2, _outputs2, _clock2 = make_rig(
        make_config(sync="correlated_observation")
    )
    strict.command("default", "start", {})
    feed_frame(strict, metadata=identity(0, episode="old-task"))
    assert strict.early_parts
    assert worker2.jobs == []
    strict.command("default", "set_instruction", {"instruction": "task2"})
    assert strict.early_parts == {}
    strict.command("default", "reset_scene", identity(0, episode="old-task"))
    assert worker2.jobs == []


def test_failure_clears_task_history_plan_and_ignores_late_observations():
    runtime, _service, worker, outputs, _clock = make_rig(
        make_config(sync="correlated_observation")
    )
    runtime.command("default", "start", {})
    runtime.command("default", "set_instruction", {"instruction": "task1"})
    runtime.command("default", "reset_scene", identity(0))
    feed_frame(runtime, metadata=identity(0))
    worker.complete(action_response())
    runtime.tick()
    action_id = [m for p, _, m in outputs if p == "action"][-1]["action_id"]
    feed_frame(runtime, metadata=identity(1), last_action_id=action_id)
    assert len(runtime.history) == 1
    assert runtime._last_plan is not None
    worker.complete(action_response())
    runtime.tick()

    feed_frame(runtime, metadata=identity(2), last_action_id="wrong-action")
    assert runtime.failed
    assert sent(outputs, "policy_error")[-1]["code"] == "invalid_feedback"
    assert len(runtime.history) == 0
    assert runtime._last_plan is None
    assert runtime.early_parts == {}

    jobs_before = len(worker.jobs)
    feed_frame(runtime, metadata=identity(3))
    assert len(runtime.early_parts) == 0
    assert len(worker.jobs) == jobs_before
