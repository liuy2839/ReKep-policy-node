"""固定计划回放与阶段裁剪的测试。"""

from __future__ import annotations

import json
from pathlib import Path

from rekep_policy.executor import _drop_trailing_reset_stage
from rekep_policy.planner import load_plan_cache

HOME_SUBGOAL = "def stage3_subgoal_constraint1(end_effector, keypoints):\n    return np.linalg.norm(end_effector - home) - 0.02\n"
PLACE_SUBGOAL = "def stage2_subgoal_constraint1(end_effector, keypoints):\n    return np.linalg.norm(end_effector - keypoints[4]) - 0.02\n"


def _plan(stages: list[str], grasp: list[int], release: list[int]) -> dict:
    return {
        "num_stages": len(stages),
        "grasp_keypoints": grasp,
        "release_keypoints": release,
        "stages": [{"stage": i + 1, "subgoal_constraints": s, "path_constraints": ""}
                   for i, s in enumerate(stages)],
    }


def test_drops_trailing_home_stage():
    """真实形态：抓 → 放 → 回位；回位阶段 grasp/release 都是 -1。"""
    plan = _plan([PLACE_SUBGOAL, PLACE_SUBGOAL, HOME_SUBGOAL],
                 grasp=[0, -1, -1], release=[-1, 0, -1])
    out = _drop_trailing_reset_stage(plan)
    assert out["num_stages"] == 2
    assert len(out["stages"]) == 2


def test_keeps_trailing_stage_without_home_keyword():
    """最后阶段没有 grasp/release 但也不是回位 —— 不能误删。"""
    plan = _plan([PLACE_SUBGOAL, "def f(end_effector, keypoints):\n    return 0.0\n"],
                 grasp=[0, -1], release=[-1, -1])
    out = _drop_trailing_reset_stage(plan)
    assert out["num_stages"] == 2


def test_keeps_single_stage_plan():
    plan = _plan([PLACE_SUBGOAL], grasp=[0], release=[-1])
    out = _drop_trailing_reset_stage(plan)
    assert out["num_stages"] == 1


def test_load_plan_cache_roundtrip():
    # 不用 tmp_path 夹具：沙箱下 pytest 的系统临时目录不可写。用仓库内目录并清理。
    work = Path(__file__).resolve().parent / "_tmp_plan_cache"
    work.mkdir(exist_ok=True)
    try:
        (work / "metadata.json").write_text(
            json.dumps(
                {
                    "num_stages": 2,
                    "grasp_keypoints": [0, -1],
                    "release_keypoints": [-1, 0],
                    "init_keypoint_positions": [[0.0, 0.0, 0.0]],
                }
            ),
            encoding="utf-8",
        )
        (work / "stage1_subgoal_constraints.txt").write_text(PLACE_SUBGOAL, encoding="utf-8")
        (work / "stage1_path_constraints.txt").write_text(
            "def p1(ee, kp):\n    return 0.0\n", encoding="utf-8"
        )
        (work / "stage2_subgoal_constraints.txt").write_text(HOME_SUBGOAL, encoding="utf-8")

        snapshot = {
            "observation_id": "obs-1",
            "keypoints": [{"position_m": [0.1, 0.2, 0.3]}],
        }
        plan = load_plan_cache(str(work), "do the task", snapshot)

        assert plan["num_stages"] == 2
        assert plan["source"] == "cache"
        assert plan["grasp_keypoints"] == [0, -1]
        assert plan["stages"][0]["subgoal_constraints"].startswith("def stage2_subgoal")
        assert plan["stages"][1]["path_constraints"] == ""  # 缺失文件按空处理
        assert plan["keypoints"] == snapshot["keypoints"]
    finally:
        import shutil

        shutil.rmtree(work, ignore_errors=True)
