"""姿态可达性投影的测试（纯函数，不需要 IK/环境）。"""

from __future__ import annotations

import numpy as np

from rekep_policy.executor import (
    _matrix_to_quat_xyzw,
    _quat_xyzw_to_matrix,
    project_downward_orientation,
)

DOWN = np.array([0.0, 0.0, -1.0])


def _z_axis(quat_xyzw: np.ndarray) -> np.ndarray:
    return _quat_xyzw_to_matrix(quat_xyzw)[:, 2]


def test_projection_makes_gripper_point_down():
    horizontal = np.array([0.0, 0.0, 0.7071068, 0.7071068])  # 绕 z 转 90°，水平
    projected = project_downward_orientation(horizontal)
    assert np.allclose(_z_axis(projected), DOWN, atol=1e-6)


def test_projection_is_idempotent():
    arbitrary = _matrix_to_quat_xyzw(
        np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    )
    once = project_downward_orientation(arbitrary)
    twice = project_downward_orientation(once)
    assert np.allclose(once, twice, atol=1e-6) or np.allclose(once, -twice, atol=1e-6)


def test_projection_preserves_yaw():
    yaw = np.deg2rad(30.0)
    quat = np.array([0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)])  # 纯 yaw
    projected = project_downward_orientation(quat)
    x_axis = _quat_xyzw_to_matrix(projected)[:, 0]
    assert np.allclose(x_axis[:2], [np.cos(yaw), np.sin(yaw)], atol=1e-6)
    assert abs(x_axis[2]) < 1e-9


def test_projection_outputs_unit_quaternion():
    projected = project_downward_orientation(np.array([0.3, -0.5, 0.2, 0.76]))
    assert abs(float(np.linalg.norm(projected)) - 1.0) < 1e-9


def test_quat_matrix_roundtrip():
    quat = np.array([0.5, -0.5, 0.5, 0.5])
    quat = quat / np.linalg.norm(quat)
    back = _matrix_to_quat_xyzw(_quat_xyzw_to_matrix(quat))
    assert np.allclose(back, quat, atol=1e-9) or np.allclose(back, -quat, atol=1e-9)
