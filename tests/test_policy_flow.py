"""策略核心状态机：用 fake 感知/规划/执行器验证时序与抓取反馈。"""

from __future__ import annotations

import numpy as np

from rekep_policy.policy import ReKepPolicy
from rekep_policy.profile import RobotProfile

ACTION_NAMES = tuple(f"ee_pose.{i}" for i in range(7)) + ("gripper.0",)
POSE_NAMES = tuple(f"ee_pose.{i}" for i in range(7))


class FakePerception:
    def keypoints(self, obs):
        return {
            "observation_id": "fake",
            "keypoints": [{"index": 0, "position_m": [0.4, 0.0, 0.1], "object": "cube"}],
            "objects": [{"name": "cube", "movable": True}],
        }

    def world_state(self, obs, snapshot):
        return {
            "ee_pose": np.array([0.3, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0]),
            "arm_q": np.zeros(7),
            "keypoints": np.array([[0.4, 0.0, 0.1]]),
        }


class FakePlanner:
    def __init__(self):
        self.calls = 0

    def plan(self, instruction, snapshot):
        self.calls += 1
        return {
            "plan_id": "p1",
            "num_stages": 2,
            "grasp_keypoints": [0, -1],
            "release_keypoints": [-1, 0],
            "stages": [
                {"stage": 1, "subgoal_constraints": "", "path_constraints": ""},
                {"stage": 2, "subgoal_constraints": "", "path_constraints": ""},
            ],
        }


class FakeExecutor:
    def __init__(self):
        self.started = False
        self.grasp_results = []
        self._moves = 0
        self._done = False

    def start_episode(self, plan, snapshot):
        self.started = True
        self._moves = 0
        self._done = False

    def step(self, world):
        if self._done:
            return {"type": "done"}
        self._moves += 1
        if self._moves == 1:
            return {
                "type": "cartesian",
                "pose7": [0.4, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0],
                "gripper": "open",
            }
        return {"type": "close_gripper"}

    def on_grasp_result(self, ok):
        self.grasp_results.append(bool(ok))
        self._done = True
        return {"type": "done"}

    def on_release_done(self):
        self._done = True
        return {"type": "done"}


def _profile() -> RobotProfile:
    return RobotProfile(
        action_names=ACTION_NAMES,
        arm_action_names=(),
        gripper_action_name="gripper.0",
        action_space="ee",
        pose_action_names=POSE_NAMES,
        gripper_open_value=-1.0,
        gripper_close_value=1.0,
    )


def _obs() -> dict:
    return {
        "state": np.array([0.3, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0, -1.0]),
        "state_names": list(ACTION_NAMES),
        "scene_objects": [{"name": "cube", "type": "rigid", "position": [0.4, 0.0, 0.1]}],
    }


def test_plans_once_then_steps_and_waits_for_grasp_feedback():
    planner = FakePlanner()
    executor = FakeExecutor()
    policy = ReKepPolicy(
        _profile(), FakePerception(), planner, executor, assume_grasp_success=False
    )
    policy.set_instruction("pick the cube")

    first = policy.act(_obs())
    assert planner.calls == 1
    assert executor.started
    assert first.intent["type"] == "cartesian"
    assert first.values.shape == (8,)
    assert first.values[-1] == -1.0  # open

    second = policy.act(_obs())
    assert second.intent["type"] == "close_gripper"
    assert executor.grasp_results == []  # 等宿主回告

    policy.report_grasp(True)
    assert executor.grasp_results == [True]

    third = policy.act(_obs())
    assert third.done
    assert planner.calls == 1


def test_assume_grasp_success_advances_immediately():
    executor = FakeExecutor()
    policy = ReKepPolicy(
        _profile(), FakePerception(), FakePlanner(), executor, assume_grasp_success=True
    )
    policy.set_instruction("pick the cube")
    policy.act(_obs())
    policy.act(_obs())
    assert executor.grasp_results == [True]


def test_new_instruction_invalidates_plan():
    planner = FakePlanner()
    policy = ReKepPolicy(_profile(), FakePerception(), planner, FakeExecutor())
    policy.set_instruction("pick the cube")
    policy.act(_obs())
    policy.set_instruction("pick the blue cube")
    assert policy.plan is None
