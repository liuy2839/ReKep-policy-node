"""HTTP 服务的业务层：plan 不需要求解器/仿真，可独立验证。"""

from __future__ import annotations

import json
from pathlib import Path

from rekep_policy.config import load_config
from rekep_policy.server import PolicyService


def _service(monkeypatch) -> PolicyService:
    monkeypatch.delenv("REKEP_VLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return PolicyService(load_config())


def _scene_objects() -> list[dict]:
    path = Path(__file__).resolve().parents[1] / "examples" / "scene_objects.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_health_reports_action_contract(monkeypatch):
    health = _service(monkeypatch).health()
    assert health["ok"] is True
    assert health["action_names"][-1] == "gripper.0"
    assert health["plan_source"] == "template"


def test_plan_from_scene_objects(monkeypatch):
    service = _service(monkeypatch)
    result = service.plan(
        {
            "instruction": "pick the red cube and place it in the blue region",
            "state": [],
            "state_names": [],
            "scene_objects": _scene_objects(),
        }
    )
    assert result["ok"] is True
    assert result["summary"]["num_stages"] >= 1
    assert result["plan"]["source"] == "template"


def test_reset_sets_instruction(monkeypatch):
    service = _service(monkeypatch)
    result = service.reset({"instruction": "stack the red cube on the blue cube"})
    assert result["instruction"] == "stack the red cube on the blue cube"
    assert service.state()["instruction"] == "stack the red cube on the blue cube"


def test_service_assume_grasp_success_flag(monkeypatch):
    monkeypatch.delenv("REKEP_VLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    service = PolicyService(load_config(), assume_grasp_success=True)
    assert service.policy._assume_grasp_success is True
