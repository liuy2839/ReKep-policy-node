"""模板规划器：从自然语言里选对目标物体与目标区域。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rekep_policy.executor import load_functions
from rekep_policy.planner import make_template_program
from rekep_policy.scene_perception import SceneObjectPerception


def _snapshot() -> dict:
    path = Path(__file__).resolve().parents[1] / "examples" / "scene_objects.json"
    objects = json.loads(path.read_text(encoding="utf-8"))
    obs = {"scene_objects": objects, "images": {}}
    return SceneObjectPerception().keypoints(obs)


def _roles(instruction: str) -> tuple[str, str]:
    plan = make_template_program(_snapshot(), instruction)
    success = plan["success"]
    return success["object"], success["target_region"]


def test_pick_red_place_in_blue_region():
    assert _roles("pick the red cube and place it in the blue region") == (
        "red_cube",
        "region_blue",
    )


def test_pick_blue_place_in_named_red_region():
    assert _roles("put the blue cube into region_red") == ("blue_cube", "region_red")


def test_pen_into_holder():
    assert _roles("place the pen in the holder") == ("pen", "region_holder")


def test_chinese_instruction():
    assert _roles("把红块放进蓝色区域") == ("red_cube", "region_blue")


def test_stack_selects_target_and_support():
    plan = make_template_program(_snapshot(), "stack the red cube on the blue cube")
    assert plan["success"] == {
        "object": "red_cube",
        "target_object": "blue_cube",
        "mode": "on_top",
        "tol": 0.04,
    }
    assert plan["num_stages"] == 3


def test_pick_without_destination_lifts_instead_of_guessing_region():
    plan = make_template_program(_snapshot(), "pick the red cube")
    assert plan["num_stages"] == 2
    assert plan["success"] == {
        "object": "red_cube",
        "mode": "lift",
        "min_delta_m": 0.10,
    }
    assert plan["grasp_keypoints"] == [0, -1]


def test_unknown_destination_does_not_invent_support_or_region():
    plan = make_template_program(_snapshot(), "put the red cube on the table")
    assert plan["success"]["mode"] == "lift"
    assert plan["num_stages"] == 2


def test_stack_without_named_support_is_not_stack():
    plan = make_template_program(_snapshot(), "stack the red cube")
    assert plan["success"]["mode"] == "lift"


def test_lift_constraint_has_exact_height():
    """抬升约束必须锁在目标高度，不能“越高越好”（曾抬到 70 cm）。"""
    snapshot = _snapshot()
    plan = make_template_program(snapshot, "pick the red cube")
    fns = load_functions(plan["stages"][1]["subgoal_constraints"])
    kps = np.array([k["position_m"] for k in snapshot["keypoints"]], dtype=float)
    target_z = float(kps[0][2]) + 0.15

    too_high = kps.copy()
    too_high[0][2] = 0.70
    assert fns[0](np.zeros(3), too_high) > 0.5

    exact = kps.copy()
    exact[0][2] = target_z
    assert fns[0](np.zeros(3), exact) < 1e-9
