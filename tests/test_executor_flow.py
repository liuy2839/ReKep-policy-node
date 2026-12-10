"""执行器步进状态机：注入 fake 求解器/插值，验证抓取→释放→结束的完整时序。

真实求解器需要 numba（Linux 部署环境），这里只测协议与状态迁移。
"""

from __future__ import annotations

import numpy as np

from rekep_policy.executor import (
    ExecutorConfig,
    IKAdapter,
    ReKepExecutor,
    linear_interpolate_poses,
)
from rekep_policy.ik import StubIK


class FakeSubgoalSolver:
    def solve(self, ee_pose, keypoints, movable_mask, sub_fns, pat_fns,
              sdf, collision, is_grasp, arm_q, from_scratch=False):
        target = np.asarray(ee_pose, dtype=float).copy()
        target[:3] = np.asarray(keypoints[1], dtype=float)  # 第一个场景关键点
        return target, {}


class FakePathSolver:
    def solve(self, ee_pose, subgoal, keypoints, movable_mask, pat_fns,
              sdf, collision, arm_q, from_scratch=False):
        return np.asarray(subgoal, dtype=float).reshape(1, 7), {}


class FakeTransform:
    @staticmethod
    def convert_pose_quat2mat(pose):
        x, y, z, w = (float(v) for v in pose[3:7])  # 求解器内部约定 xyzw
        n = np.sqrt(x * x + y * y + z * z + w * w) or 1.0
        x, y, z, w = x / n, y / n, z / n, w / n
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        out = np.eye(4)
        out[:3, :3] = rot
        out[:3, 3] = pose[:3]
        return out


def _plan() -> dict:
    return {
        "plan_id": "test",
        "num_stages": 2,
        "grasp_keypoints": [0, -1],
        "release_keypoints": [-1, 0],
        "stages": [
            {"stage": 1, "subgoal_constraints": "", "path_constraints": ""},
            {"stage": 2, "subgoal_constraints": "", "path_constraints": ""},
        ],
    }


def _world(ee=(0.4, 0.0, 0.1)) -> dict:
    return {
        "ee_pose": np.array([*ee, 0.0, 0.0, 0.0, 1.0]),
        "arm_q": np.zeros(7),
        "keypoints": np.array([[0.4, 0.0, 0.1]]),
    }


def _executor() -> ReKepExecutor:
    return ReKepExecutor(
        IKAdapter(StubIK(dof=7).solve_ik_result),
        config=ExecutorConfig(waypoint_max_hold=1, waypoint_stride=1, grasp_settle_max=1),
        solver_factory=lambda reset_q, bmin, bmax: (FakeSubgoalSolver(), FakePathSolver()),
        transform_utils=FakeTransform,
        interpolate=linear_interpolate_poses,
        reset_joint_pos=np.zeros(7),
        bounds_min=(-1, -1, 0),
        bounds_max=(1, 1, 1),
    )


def _run_until(executor: ReKepExecutor, kind: str, limit: int = 100) -> list[dict]:
    intents = []
    for _ in range(limit):
        intent = executor.step(_world())
        intents.append(intent)
        if intent.get("type") == kind:
            return intents
        if intent.get("type") in ("done", "failed"):
            break
    raise AssertionError(f"did not reach {kind}: {intents}")


def test_grasp_release_done_sequence():
    executor = _executor()
    executor.start_episode(_plan(), {"keypoints": [{"index": 0, "position_m": [0.4, 0.0, 0.1]}]})

    intents = _run_until(executor, "close_gripper")
    assert any(i["type"] == "cartesian" for i in intents)

    assert executor.on_grasp_result(True) == {"type": "waiting"}

    intents = _run_until(executor, "open_gripper")
    assert any(i["type"] == "cartesian" for i in intents)

    assert executor.on_release_done() == {"type": "done"}
    assert executor.step(_world()) == {"type": "done"}
    assert [p["phase"] for p in executor._phases] == ["stage1_grasp", "stage2_release"]


def test_failed_grasp_stops_episode():
    executor = _executor()
    executor.start_episode(_plan(), {"keypoints": []})
    _run_until(executor, "close_gripper")
    assert executor.on_grasp_result(False) == {"type": "done"}
    assert executor.step(_world()) == {"type": "done"}


class _CaptureFactory:
    def __init__(self) -> None:
        self.resets: list[np.ndarray] = []

    def __call__(self, reset_q, bmin, bmax):
        self.resets.append(np.asarray(reset_q, dtype=float).copy())
        return FakeSubgoalSolver(), FakePathSolver()


def test_reset_vector_adapts_to_observed_arm_dof():
    """HTTP/通用宿主不传 reset：首帧应按观测臂关节维度重建求解器。"""
    factory = _CaptureFactory()
    executor = ReKepExecutor(
        IKAdapter(StubIK(dof=7).solve_ik_result),
        config=ExecutorConfig(waypoint_max_hold=1, waypoint_stride=1, grasp_settle_max=1),
        solver_factory=factory,
        transform_utils=FakeTransform,
        interpolate=linear_interpolate_poses,
        bounds_min=(-1, -1, 0),
        bounds_max=(1, 1, 1),
    )
    executor.start_episode(_plan(), {"keypoints": []})
    assert factory.resets[-1].shape == (6,)

    intent = executor.step(_world())  # arm_q 为 7 维
    assert factory.resets[-1].shape == (7,)
    assert intent["type"] in ("cartesian", "close_gripper")


def test_action_quaternion_stays_in_host_convention():
    """求解器边界是 xyzw；宿主同为 xyzw 时下发姿态必须原样返回。"""
    executor = _executor()
    executor.start_episode(_plan(), {"keypoints": []})
    intent = executor.step(_world())
    assert intent["type"] == "cartesian"
    assert np.allclose(intent["pose7"][3:], [0.0, 0.0, 0.0, 1.0])


class _RecordingSubgoalSolver:
    def __init__(self) -> None:
        self.seen: list[np.ndarray] = []

    def solve(self, ee_pose, keypoints, movable_mask, sub_fns, pat_fns,
              sdf, collision, is_grasp, arm_q, from_scratch=False):
        self.seen.append(np.asarray(ee_pose, dtype=float).copy())
        target = np.asarray(ee_pose, dtype=float).copy()
        target[:3] = np.asarray(keypoints[1], dtype=float)
        return target, {}


def test_wxyz_host_is_converted_to_xyzw_at_solver_boundary():
    """宿主用 wxyz 时，求解器必须看到 xyzw；动作再转回宿主的 wxyz。"""
    recorder = _RecordingSubgoalSolver()
    executor = ReKepExecutor(
        IKAdapter(StubIK(dof=7).solve_ik_result),
        config=ExecutorConfig(
            waypoint_max_hold=1,
            waypoint_stride=1,
            grasp_settle_max=1,
            quat_convention="wxyz",
        ),
        solver_factory=lambda reset_q, bmin, bmax: (recorder, FakePathSolver()),
        transform_utils=FakeTransform,
        interpolate=linear_interpolate_poses,
        reset_joint_pos=np.zeros(7),
        bounds_min=(-1, -1, 0),
        bounds_max=(1, 1, 1),
    )
    executor.start_episode(_plan(), {"keypoints": []})
    world = _world()
    world["ee_pose"] = np.array([0.4, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0])  # wxyz 身份
    intent = executor.step(world)
    assert np.allclose(recorder.seen[0][3:], [0.0, 0.0, 0.0, 1.0])  # 求解器看到 xyzw
    assert intent["type"] == "cartesian"
    assert np.allclose(intent["pose7"][3:], [1.0, 0.0, 0.0, 0.0])  # 回到宿主 wxyz


class _FlakySubgoalSolver:
    def __init__(self) -> None:
        self.calls = 0

    def solve(self, ee_pose, keypoints, movable_mask, sub_fns, pat_fns,
              sdf, collision, is_grasp, arm_q, from_scratch=False):
        self.calls += 1
        target = np.asarray(ee_pose, dtype=float).copy()
        if self.calls == 1:
            target[:3] = np.asarray(keypoints[1], dtype=float) + [0.10, 0.0, 0.0]
            return target, {"subgoal_violation": [0.10]}
        target[:3] = np.asarray(keypoints[1], dtype=float)
        return target, {"subgoal_violation": [0.0]}


def test_subgoal_retries_on_bad_local_solution(monkeypatch):
    """约束违反超过阈值时必须换种子重解，并采用更好的那一次。"""
    monkeypatch.setenv("REKEP_SUBGOAL_RETRIES", "3")
    flaky = _FlakySubgoalSolver()
    executor = ReKepExecutor(
        IKAdapter(StubIK(dof=7).solve_ik_result),
        config=ExecutorConfig(waypoint_max_hold=1, waypoint_stride=1, grasp_settle_max=1),
        solver_factory=lambda reset_q, bmin, bmax: (flaky, FakePathSolver()),
        transform_utils=FakeTransform,
        interpolate=linear_interpolate_poses,
        reset_joint_pos=np.zeros(7),
        bounds_min=(-1, -1, 0),
        bounds_max=(1, 1, 1),
    )
    executor.start_episode(
        _plan(), {"keypoints": [{"index": 0, "position_m": [0.4, 0.0, 0.1]}]}
    )
    executor.step(_world())
    assert flaky.calls == 2
    assert np.allclose(executor._subgoal_pos, [0.4, 0.0, 0.1])
