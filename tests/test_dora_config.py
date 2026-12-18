"""Dora 对接配置（``policy.yaml`` 的 ``dora:`` 段）加载与校验。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from rekep_policy.cli import main as cli_main
from rekep_policy.config import load_config
from rekep_policy.dora.config import (
    DEFAULT_POLICY_CONFIG,
    DoraNodeConfig,
    InputsConfig,
    ObservationConfig,
    OutputsConfig,
    RuntimeConfig,
)
from rekep_policy.dora.main import check_config, main
from rekep_policy.profile import load_robot_profile


def test_default_config_loads():
    config = DoraNodeConfig.load()
    assert config.policy_id == "default"
    assert config.inputs.command == "policy_command"
    assert config.inputs.state == "proprio_state"
    assert config.inputs.tick == "tick"
    assert config.outputs.action == "action"
    assert config.outputs.error == "policy_error"
    assert config.inputs.extras == {"scene_objects": "scene_objects"}
    assert config.observation.synchronization == "legacy_lockstep"
    assert config.observation.require_identity is False
    assert config.runtime.exit_on_result is True
    assert config.policy_config == DEFAULT_POLICY_CONFIG
    assert Path(config.policy_config).is_file()
    assert "policy_id=default" in config.summary()
    # 核心策略配置与 Dora 配置共用同一份 policy.yaml
    policy = load_config(config.policy_config)
    assert policy.profile.name == "franka_panda_ee.json"


def test_check_config_and_cli(capsys):
    config = DoraNodeConfig.load()
    payload = check_config(config)
    assert payload["valid"] is True
    assert payload["action_space"] == "ee"
    assert payload["action_names"][-1] == "gripper.0"
    assert payload["inputs"]["command"] == "policy_command"
    assert payload["policy_config"] == str(DEFAULT_POLICY_CONFIG)

    assert main(["--config", str(DEFAULT_POLICY_CONFIG), "--check-config"]) == 0
    out = capsys.readouterr().out
    cli_payload = json.loads(out)
    assert cli_payload["policy_type"] == "rekep"
    assert cli_payload["valid"] is True

    # 经既有 CLI 入口也能拉起：python -m rekep_policy dora --check-config
    assert cli_main(["dora", "--config", str(DEFAULT_POLICY_CONFIG), "--check-config"]) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True


def test_custom_policy_yaml_dora_section(workdir):
    repo = Path(__file__).resolve().parents[1]
    (workdir / "profiles").mkdir()
    (workdir / "profiles" / "franka_panda_ee.json").write_text(
        (repo / "configs" / "profiles" / "franka_panda_ee.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    data = yaml.safe_load(
        (repo / "configs" / "policy.yaml").read_text(encoding="utf-8")
    )
    data["dora"] = {
        "node": {
            "policy_id": "custom_policy",
            "assume_grasp_success": False,
        },
        "inputs": {
            "images": {"image/head": "image/head"},
        },
        "outputs": {"action_format": "json"},
        "observation": {
            "state_names": [
                "ee_pose.0", "ee_pose.1", "ee_pose.2", "ee_pose.3",
                "ee_pose.4", "ee_pose.5", "ee_pose.6", "gripper.0",
            ],
            "synchronization": "correlated_observation",
        },
        "runtime": {"feedback_timeout_ms": 0, "exit_on_result": False},
    }
    policy_yaml = workdir / "policy.yaml"
    policy_yaml.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")

    config = DoraNodeConfig.load(policy_yaml)
    assert config.policy_id == "custom_policy"
    assert config.policy_config == policy_yaml.resolve()
    assert config.assume_grasp_success is False
    assert config.inputs.images == {"image/head": "image/head"}
    assert config.outputs.action_format == "json"
    assert config.observation.require_identity is True
    assert config.observation.state_names[0] == "ee_pose.0"
    assert config.runtime.feedback_timeout_ms == 0
    assert config.runtime.exit_on_result is False

    # 同一份 YAML 仍被核心策略加载器正常读取（dora 段对核心透明）
    policy_cfg = load_config(config.policy_config)
    profile = load_robot_profile(policy_cfg.profile)
    assert profile.action_names[-1] == "gripper.0"


def test_config_validation_errors():
    with pytest.raises(ValueError, match="重复"):
        InputsConfig(tick="x", command="x")
    with pytest.raises(ValueError, match="未知观测字段"):
        InputsConfig(extras={"scene_objects": "bogus"})
    with pytest.raises(ValueError, match="require_identity"):
        ObservationConfig(synchronization="correlated_observation", require_identity=False)
    with pytest.raises(ValueError, match="action_format"):
        OutputsConfig(action_format="bogus")
    with pytest.raises(ValueError, match="exit_on_result"):
        RuntimeConfig(exit_on_result="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="未知字段"):
        DoraNodeConfig.from_mapping({"unknown": {}})
    with pytest.raises(ValueError, match="未知字段"):
        DoraNodeConfig.from_mapping({"inputs": {"nope": "x"}})
    with pytest.raises(ValueError, match="非空字符串"):
        DoraNodeConfig(policy_id="")
