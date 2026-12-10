"""关键点快照与求解器 mask 下标。"""

from __future__ import annotations

from rekep_policy.scene_perception import solver_mask_indices_for_objects


def test_solver_mask_offsets_scene_keypoints_by_one():
    snapshot = {
        "keypoints": [
            {"index": 0, "object": "red_cube"},
            {"index": 1, "object": "blue_cube"},
            {"index": 2, "object": "region_blue"},
        ]
    }
    assert solver_mask_indices_for_objects(snapshot, {"red_cube"}) == [1]
    assert solver_mask_indices_for_objects(snapshot, {"blue_cube", "region_blue"}) == [2, 3]
    assert solver_mask_indices_for_objects(snapshot, set()) == []
