"""默认搬运路径与 path 约束判定的纯函数测试。"""

from __future__ import annotations

import numpy as np
import pytest

from rekep_policy.executor import ReKepExecutor


def _pose(xyz) -> np.ndarray:
    return np.array([*xyz, 0.0, 0.0, 0.0, 1.0], dtype=float)


def test_transfer_path_descends_instead_of_lifting_when_start_is_high():
    """从高处抓取时不能先抬 5 cm：起始高度已在可达边界，抬高会 IK 失败。"""
    start = _pose((0.55, 0.0, 0.826))
    end = _pose((0.45, -0.15, 0.025))
    path = ReKepExecutor._transfer_path(start, end)
    assert path.shape == (3, 7)
    assert np.allclose(path[:, 2], [0.50, 0.50, 0.025])
    assert np.allclose(path[-1], end)


def test_transfer_path_lifts_above_end_when_moving_up():
    """从低处搬起：先抬到终点上方 5 cm 再水平移动，避免贴桌横扫。"""
    start = _pose((0.44, -0.16, 0.025))
    end = _pose((0.62, 0.20, 0.065))
    path = ReKepExecutor._transfer_path(start, end)
    assert np.allclose(path[:, 2], [0.115, 0.115, 0.065])


def test_transfer_path_is_single_point_for_vertical_motion():
    start = _pose((0.45, -0.15, 0.02))
    end = _pose((0.45, -0.15, 0.17))
    path = ReKepExecutor._transfer_path(start, end)
    assert path.shape == (1, 7)
    assert np.allclose(path[0], end)


def test_constant_path_constraint_is_not_informative():
    """stage2 的 get_grasping_cost_by_keypoint_idx 恒为 0，不该驱动路径求解。"""
    kps = np.zeros((3, 3))

    def constant_fn(_ee, _kps):
        return 0

    assert not ReKepExecutor._path_constraints_informative(
        [constant_fn], _pose((0, 0, 0.1)), _pose((0.2, 0, 0.1)), kps
    )


def test_varying_path_constraint_is_informative():
    kps = np.array([[0.5, 0.0, 0.05]])

    def height_fn(ee, _kps):
        return ee[2]

    assert ReKepExecutor._path_constraints_informative(
        [height_fn], _pose((0, 0, 0.02)), _pose((0.2, 0, 0.2)), kps
    )


def test_empty_path_constraints_are_not_informative():
    assert not ReKepExecutor._path_constraints_informative(
        [], _pose((0, 0, 0.1)), _pose((0.2, 0, 0.1)), np.zeros((1, 3))
    )


def test_insane_solver_path_is_rejected():
    """绕路的 path（弧长 > 1.6×直线 + 10 cm）必须被拒绝并回退。"""
    start = _pose((0.1, 0.0, 0.5))
    end = _pose((0.5, 0.0, 0.5))
    detour = np.array(
        [
            [0.1, 0.0, 0.5, 0, 0, 0, 1],
            [0.1, 0.6, 0.5, 0, 0, 0, 1],
            [0.5, 0.6, 0.5, 0, 0, 0, 1],
            [0.5, 0.0, 0.5, 0, 0, 0, 1],
        ],
        dtype=float,
    )
    assert not ReKepExecutor._path_is_sane(detour, {"ik_feasible": [True]}, start, end)

    straight = np.array([[0.5, 0.0, 0.5, 0, 0, 0, 1]], dtype=float)
    assert ReKepExecutor._path_is_sane(straight, {"ik_feasible": [True]}, start, end)


def test_infeasible_ik_path_is_rejected():
    start = _pose((0.1, 0.0, 0.5))
    end = _pose((0.5, 0.0, 0.5))
    straight = np.array([[0.5, 0.0, 0.5, 0, 0, 0, 1]], dtype=float)
    assert not ReKepExecutor._path_is_sane(
        straight, {"ik_feasible": [True, False]}, start, end
    )
