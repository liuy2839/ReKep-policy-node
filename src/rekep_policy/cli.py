"""命令行入口。

    python -m rekep_policy info                          # 配置/动作维度自检
    python -m rekep_policy doctor                        # 可选依赖体检
    python -m rekep_policy plan -i "..." -o obs.json     # 只推理（生成计划，不执行）
    python -m rekep_policy run  -i "..."                 # 在 MuJoCo 里独立跑一集
    python -m rekep_policy serve --port 8080             # 作为 HTTP 推理节点
    python -m rekep_policy dora --config configs/policy.yaml  # 接入 Dora 数据流推理
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .config import PolicyConfig, load_config
from .factory import PlannerAdapter, build_perception
from .profile import load_robot_profile
from .schema import observation_from_payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rekep-policy-node", description="Standalone ReKep policy")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", "-c", default=None, help="策略 YAML（默认 configs/policy.yaml）")

    p_info = sub.add_parser("info", help="打印配置、profile 与动作维度")
    common(p_info)

    p_doctor = sub.add_parser("doctor", help="检查可选依赖是否可用")
    common(p_doctor)

    p_plan = sub.add_parser("plan", help="只做感知+规划（不执行）")
    common(p_plan)
    p_plan.add_argument("--instruction", "-i", required=True)
    p_plan.add_argument("--observation", "-o", default=None, help="观测 JSON 文件")
    p_plan.add_argument("--scene-objects", default=None, help="scene_objects JSON 文件（无完整观测时）")
    p_plan.add_argument("--image", default=None, help="RGB 图（可选，给视觉 VLM 用）")
    p_plan.add_argument("--source", default=None, choices=("auto", "template", "vlm", "cache"))
    p_plan.add_argument("--full", action="store_true", help="输出完整计划（含约束源码）")

    p_run = sub.add_parser("run", help="在 MuJoCo 场景中独立运行一集")
    common(p_run)
    p_run.add_argument("--instruction", "-i", default=None)
    p_run.add_argument("--source", default=None, choices=("auto", "template", "vlm", "cache"))
    p_run.add_argument("--max-frames", type=int, default=None)
    p_run.add_argument("--video", default=None, help="MP4 输出路径")
    p_run.add_argument("--no-video", action="store_true")

    p_serve = sub.add_parser("serve", help="启动 HTTP 推理服务")
    common(p_serve)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)

    p_dora = sub.add_parser("dora", help="接入 Dora 数据流进行推理（dora: 段配置）")
    common(p_dora)
    p_dora.add_argument(
        "--check-config", action="store_true", help="离线校验配置与 profile，不连 Dora"
    )
    return parser


def _config(args: argparse.Namespace) -> PolicyConfig:
    config = load_config(args.config)
    source = getattr(args, "source", None)
    if source:
        config = dataclasses.replace(config, plan_source=source)
    return config


def _cmd_info(args: argparse.Namespace) -> int:
    config = _config(args)
    profile = load_robot_profile(config.profile)
    print(f"config     : {config.source_path}")
    print(f"summary    : {config.summary()}")
    print(f"profile    : {profile.action_space}  {len(profile.action_names)} dims")
    print(f"actions    : {', '.join(profile.action_names)}")
    print(f"pose       : {', '.join(profile.pose_action_names) or '(joint mode)'}")
    print(f"gripper    : {profile.gripper_action_name} open={profile.gripper_open_value} close={profile.gripper_close_value}")
    print(f"artifact   : {config.artifact_dir}")
    print(f"plan cache : {config.cache_dir or '(disabled)'}")
    return 0


_OPTIONAL = {
    "numpy": "核心数值",
    "scipy": "求解器",
    "yaml": "配置",
    "requests": "VLM",
    "cv2": "图像/视频",
    "torch": "DINOv2 感知 / 部分 VLM 客户端",
    "numba": "参考求解器 JIT",
    "open3d": "SDF/碰撞点（仿真）",
    "sklearn": "DINOv2 关键点聚类",
    "kmeans_pytorch": "DINOv2 关键点聚类",
    "parse": "VLM 输出解析",
    "mujoco": "独立 MuJoCo 运行",
    "trimesh": "仿真 SDF",
}


def _cmd_doctor(args: argparse.Namespace) -> int:
    config = _config(args)
    print(f"config: {config.source_path}")
    missing = []
    for name, purpose in _OPTIONAL.items():
        ok = importlib.util.find_spec(name) is not None
        print(f"  {'OK  ' if ok else 'MISS'} {name:<16} {purpose}")
        if not ok:
            missing.append(name)
    hard = [m for m in ("numpy", "scipy", "yaml") if m in missing]
    print(f"plan source: {config.resolve_plan_source()}")
    if hard:
        print(f"FAIL: 缺少核心依赖 {hard}")
        return 1
    if config.resolve_plan_source() == "vlm" and "parse" in missing:
        print("WARN: plan_source=vlm 需要 parse/cv2/requests")
    if "mujoco" in missing:
        print("WARN: `run` 子命令需要 mujoco；plan/serve 不受影响")
    return 0


def _load_observation(args: argparse.Namespace) -> dict[str, Any]:
    if args.observation:
        payload = json.loads(Path(args.observation).expanduser().read_text(encoding="utf-8"))
        return observation_from_payload(payload)
    obs: dict[str, Any] = {"state": [], "state_names": []}
    if args.scene_objects:
        obs["scene_objects"] = json.loads(
            Path(args.scene_objects).expanduser().read_text(encoding="utf-8")
        )
    if args.image:
        import cv2

        image = cv2.imread(str(Path(args.image).expanduser()))
        if image is not None:
            obs["images"] = {"image/head": image[..., ::-1]}
    return obs


def _cmd_plan(args: argparse.Namespace) -> int:
    config = _config(args)
    obs = _load_observation(args)
    if not obs.get("scene_objects") and not obs.get("keypoints"):
        print("ERROR: 需要 --observation 或 --scene-objects（或提供 keypoints）", file=sys.stderr)
        return 2
    perception = build_perception(config, log=print)
    if obs.get("keypoints"):
        keypoints = [
            {"index": i, "position_m": [float(v) for v in p], "pixel_uv": [-1, -1]}
            for i, p in enumerate(obs["keypoints"])
        ]
        snapshot = {
            "observation_id": "caller-provided",
            "keypoints": keypoints,
            "objects": obs.get("scene_objects") or [],
        }
    else:
        snapshot = perception.keypoints(obs)
    planner = PlannerAdapter(config.resolve_plan_source(), config.cache_dir)
    plan = planner.plan(args.instruction, snapshot)
    summary = {
        "plan_id": plan.get("plan_id"),
        "source": plan.get("source"),
        "num_stages": plan.get("num_stages"),
        "grasp_keypoints": plan.get("grasp_keypoints"),
        "release_keypoints": plan.get("release_keypoints"),
        "observation_id": plan.get("observation_id"),
        "keypoints": len(plan.get("keypoints") or []),
    }
    if args.full:
        # 只输出完整计划，保证 stdout 是单个合法 JSON（便于 jq / 程序解析）
        print(json.dumps(plan, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        from .sim.runner import SimRunner
    except ImportError as exc:
        print(
            f"ERROR: MuJoCo 运行器不可用（{exc}）。安装：pip install -e \".[sim]\"",
            file=sys.stderr,
        )
        return 2

    config = _config(args)
    instruction = args.instruction or config.instruction
    if not instruction.strip():
        print("ERROR: 缺少 --instruction（配置里也没有 policy.instruction）", file=sys.stderr)
        return 2
    runner = SimRunner(
        config,
        instruction,
        max_frames=args.max_frames,
        video=not args.no_video,
        video_path=args.video,
    )
    try:
        result = runner.run()
    finally:
        runner.close()
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0 if result.status in ("succeeded", "finished") else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    from .server import serve

    config = _config(args)
    serve(config, host=args.host, port=args.port)
    return 0


def _cmd_dora(args: argparse.Namespace) -> int:
    import importlib

    dora_main = importlib.import_module("rekep_policy.dora.main").main
    argv: list[str] = []
    if args.config:
        argv.extend(["--config", args.config])
    if args.check_config:
        argv.append("--check-config")
    return int(dora_main(argv))


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    commands = {
        "info": _cmd_info,
        "doctor": _cmd_doctor,
        "plan": _cmd_plan,
        "run": _cmd_run,
        "serve": _cmd_serve,
        "dora": _cmd_dora,
    }
    return int(commands[args.command](args))


if __name__ == "__main__":
    raise SystemExit(main())
