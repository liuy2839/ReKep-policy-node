"""最小 IK 适配。

参考求解器需要 ``ik.solve_ik_result(pose_homo, ...)`` 来评估子目标可达性。
宿主若自带 IK（仿真环境、机器人 SDK），直接传进去；没有时用 ``StubIK``：
它恒返回 seed 关节并声明成功，让策略只做几何规划，真实可达性由宿主负责。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(q, dtype=float).reshape(4)
    n = float(np.linalg.norm([x, y, z, w])) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class StubIK:
    """不做可达性约束的占位 IK。"""

    def __init__(self, dof: int = 7) -> None:
        self.dof = int(dof)

    def solve(self, target_pos, target_quat_xyzw, seed_q):
        return np.asarray(seed_q, dtype=float).reshape(-1)

    def solve_ik_result(
        self,
        target_pose_homo,
        position_tolerance=0.01,
        orientation_tolerance=0.05,
        position_weight=1.0,
        orientation_weight=0.05,
        max_iterations=150,
        initial_joint_pos=None,
    ):
        @dataclass
        class _Result:
            success: bool
            num_descents: int
            position_error: float
            cspace_position: np.ndarray
            orientation_error: float = 0.0

        seed = initial_joint_pos if initial_joint_pos is not None else np.zeros(self.dof)
        return _Result(True, 1, 0.0, np.asarray(seed, dtype=float).reshape(-1))


class ObjectIK:
    """把任意带 ``solve_ik_result`` 的对象（如仿真环境）适配成 IK 接口。"""

    def __init__(self, target: Any) -> None:
        if not hasattr(target, "solve_ik_result"):
            raise TypeError("ObjectIK 需要带 solve_ik_result 的对象")
        self.target = target

    def solve(self, target_pos, target_quat_xyzw, seed_q):
        pose = np.eye(4)
        pose[:3, :3] = _quat_xyzw_to_matrix(np.asarray(target_quat_xyzw, dtype=float))
        pose[:3, 3] = np.asarray(target_pos, dtype=float)
        result = self.target.solve_ik_result(pose, initial_joint_pos=seed_q)
        return np.asarray(result.cspace_position, dtype=float)

    def solve_ik_result(self, *args, **kwargs):
        return self.target.solve_ik_result(*args, **kwargs)


__all__ = ["StubIK", "ObjectIK"]
