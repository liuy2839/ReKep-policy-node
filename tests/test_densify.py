"""路径加密的退化兜底：控制点不足/重复时不能调用 splprep（会抛错）。"""

from __future__ import annotations

import numpy as np

from rekep_policy.executor import dedupe_points, linear_interpolate_poses


def _poses(n: int) -> np.ndarray:
    base = np.array([0.1, 0.2, 0.8, 0.0, 0.0, 0.0, 1.0])
    return np.tile(base, (n, 1))


def test_dedupe_removes_duplicates():
    pts = np.array(
        [
            [0.0, 0.0, 0.0, 0, 0, 0, 1],
            [0.0, 0.0, 0.0, 0, 0, 0, 1],   # 重复
            [0.1, 0.0, 0.0, 0, 0, 0, 1],
        ]
    )
    out = dedupe_points(pts)
    assert out.shape[0] == 2


def test_dedupe_keeps_distinct():
    assert dedupe_points(_poses(4)).shape[0] == 1  # 全同 → 只留 1 个


def test_linear_interpolate_fills_requested_steps():
    pts = np.array([[0.0, 0.0, 0.0, 0, 0, 0, 1], [0.2, 0.0, 0.0, 0, 0, 0, 1]])
    out = linear_interpolate_poses(pts, 11)
    assert out.shape == (11, 7)
    assert np.isclose(out[0, 0], 0.0) and np.isclose(out[-1, 0], 0.2)
    assert np.allclose(np.linalg.norm(out[:, 3:7], axis=1), 1.0)


def test_linear_interpolate_handles_single_point():
    out = linear_interpolate_poses(_poses(1), 5)
    assert out.shape == (5, 7)


def test_linear_interpolate_handles_zero_step():
    pts = np.array([[0.0, 0.0, 0.0, 0, 0, 0, 1], [0.3, 0.1, 0.8, 0, 0, 0, 1]])
    out = linear_interpolate_poses(pts, 1)  # 至少 2 步
    assert out.shape[0] == 2
