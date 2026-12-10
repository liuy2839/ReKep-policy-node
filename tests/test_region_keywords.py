"""容器关键词：多类任务的 region 识别（basket / slot / tray / rack）。"""

from __future__ import annotations

from rekep_policy.scene_perception import SceneObjectPerception


def _perception() -> SceneObjectPerception:
    return SceneObjectPerception()


def test_basket_is_region():
    assert _perception()._is_region({"name": "basket_2_8", "type": "geometry"})


def test_slot_is_region():
    assert _perception()._is_region({"name": "test_tube_slot_0_4", "type": "geometry"})


def test_toolbox_still_region():
    assert _perception()._is_region({"name": "toolbox_0_5", "type": "geometry"})


def test_camera_stand_is_not_region():
    """静态体（相机架/桌子）仍是 geometry，但名字不含容器关键词。"""
    assert not _perception()._is_region({"name": "camera_stand_0_6", "type": "geometry"})


def test_rigid_is_never_region():
    assert not _perception()._is_region({"name": "dustbin_1", "type": "rigid"})


def test_scene_objects_keypoints_produces_overlay(workdir, monkeypatch):
    """scene_objects 路径必须产出 overlay（视觉 VLM 的输入），否则只能看到空白占位图。"""
    import os

    import numpy as np

    monkeypatch.setenv("REKEP_ARTIFACT_DIR", str(workdir))
    obs = {
        "scene_objects": [
            {"name": "hammer_5_1", "type": "rigid", "position": [0.1, 0.0, 0.8],
             "quat_wxyz": [1, 0, 0, 0]},
            {"name": "toolbox_0_5", "type": "geometry", "position": [0.3, 0.2, 0.8],
             "quat_wxyz": [1, 0, 0, 0]},
        ],
        "images": {"image/head": np.zeros((32, 32, 3), dtype=np.uint8) + 50},
    }
    snapshot = _perception().keypoints(obs)
    assert snapshot["overlay_path"], "overlay_path 为空"
    assert os.path.exists(snapshot["overlay_path"])
    assert snapshot["keypoints"][0]["object"] == "hammer_5_1"
    assert snapshot["objects"][1]["region"] is True
