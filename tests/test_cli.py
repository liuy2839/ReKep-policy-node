"""CLI 的 plan / info 路径（不触发求解器与仿真）。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from rekep_policy.cli import main


def test_cli_plan_scene_objects(workdir, capsys):
    source = Path(__file__).resolve().parents[1] / "examples" / "scene_objects.json"
    scene = workdir / "scene_objects.json"
    shutil.copyfile(source, scene)
    code = main(
        [
            "plan",
            "-i",
            "pick the red cube and place it in the red region",
            "--scene-objects",
            str(scene),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["num_stages"] >= 1


def test_cli_plan_full_is_single_json(workdir, capsys):
    source = Path(__file__).resolve().parents[1] / "examples" / "scene_objects.json"
    scene = workdir / "scene_objects.json"
    shutil.copyfile(source, scene)
    code = main(
        [
            "plan",
            "-i",
            "pick the red cube",
            "--scene-objects",
            str(scene),
            "--full",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    payload = json.loads(out)  # 不能是多个 JSON 拼接
    assert payload["num_stages"] == 2
    assert payload["success"]["mode"] == "lift"
    assert "stages" in payload


def test_cli_info():
    assert main(["info"]) == 0
