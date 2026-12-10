"""默认配置与路径解析。"""

from __future__ import annotations

from rekep_policy.config import load_config


def test_default_config_resolves_paths():
    config = load_config()
    assert config.profile.is_file(), config.profile
    assert config.sim.scene.is_file(), config.sim.scene
    assert config.perception.ee_pose_prefix == "ee_pose"
    assert config.perception.arm_prefix == "arm_joint_state"
    assert config.execution.waypoint_stride >= 1


def test_profile_matches_sim_action_order():
    import json

    config = load_config()
    profile = json.loads(config.profile.read_text(encoding="utf-8"))
    assert profile["action_space"] == "ee"
    assert len(profile["action_names"]) == 8
    assert profile["action_names"][-1] == "gripper.0"
    assert profile["gripper_open_value"] < profile["gripper_close_value"]


def test_plan_source_auto_without_key_is_template(monkeypatch):
    monkeypatch.delenv("REKEP_VLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert load_config().resolve_plan_source() == "template"


def test_quat_convention_default_and_env_override(monkeypatch):
    monkeypatch.delenv("REKEP_QUAT_CONVENTION", raising=False)
    assert load_config().execution.quat_convention == "xyzw"
    monkeypatch.setenv("REKEP_QUAT_CONVENTION", "wxyz")
    assert load_config().execution.quat_convention == "wxyz"
