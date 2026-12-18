"""装配：默认配置能构造策略，且不依赖 benchmark / dora。"""

from __future__ import annotations

from rekep_policy import build_policy, load_config
from rekep_policy.factory import ExecutorAdapter, PlannerAdapter
from rekep_policy.scene_perception import SceneObjectPerception


def _config(monkeypatch):
    monkeypatch.delenv("REKEP_VLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return load_config()


def test_build_policy_default(monkeypatch):
    config = _config(monkeypatch)
    policy = build_policy(config)
    assert policy.profile.action_space == "ee"
    assert policy.profile.action_names[-1] == "gripper.0"
    assert isinstance(policy.perception, SceneObjectPerception)
    assert isinstance(policy.planner, PlannerAdapter)
    assert policy.planner.source == "template"
    assert isinstance(policy.executor, ExecutorAdapter)
    assert policy.finished is False


def test_reset_joint_vector_is_injected(monkeypatch):
    import numpy as np

    config = _config(monkeypatch)
    policy = build_policy(config, reset_joint_pos=np.zeros(7))
    assert policy.executor._impl._reset_q.shape == (7,)


def test_policy_has_no_host_specific_imports():
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "src" / "rekep_policy"
    dora_dir = root / "dora"
    forbidden = ("dora", "forge", "robodojo", "benchmark")
    offenders = []
    for path in root.rglob("*.py"):
        if dora_dir in path.parents:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if any(token in name.lower() for token in forbidden):
                    offenders.append(f"{path.name}: {name}")
    assert not offenders, offenders


def test_dora_adapter_has_no_benchmark_specific_imports():
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "src" / "rekep_policy" / "dora"
    forbidden = ("robodojo", "libero", "robotwin")
    offenders = []
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if any(token in name.lower() for token in forbidden):
                    offenders.append(f"{path.name}: {name}")
    assert not offenders, offenders
