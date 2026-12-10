"""独立 MuJoCo 运行器：不依赖 benchmark / dora / 机器人栈。

它把仿真环境当作一个普通宿主：每帧构造观测 → ``policy.act`` → 执行动作 →
回告抓取结果。除了验证策略可独立运行，也演示宿主需要提供哪些观测与反馈。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import PolicyConfig
from ..errors import UnreachablePose
from ..factory import build_policy
from ..schema import Observation
from ..scene_perception import solver_mask_indices_for_objects
from .env import MujocoReKepEnv
from .success import evaluate_success, infer_success_spec

DEFAULT_PANDA_CAMERA = {
    "name": "vlm",
    "eye": (1.00, -0.70, 1.00),
    "target": (0.45, -0.05, 0.10),
    "fovy": 50.0,
}


def _quat_xyzw_to_wxyz(q: Any) -> list[float]:
    x, y, z, w = (float(v) for v in list(q)[:4])
    return [w, x, y, z]


@dataclass
class EpisodeResult:
    status: str
    frames: int
    plan: dict[str, Any] | None = None
    outcome: dict[str, Any] | None = None
    video: str | None = None
    phases: list[dict[str, Any]] = field(default_factory=list)
    final_objects: dict[str, list[float]] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "frames": self.frames,
            "plan": {
                "plan_id": (self.plan or {}).get("plan_id"),
                "num_stages": (self.plan or {}).get("num_stages"),
                "source": (self.plan or {}).get("source"),
                "grasp_keypoints": (self.plan or {}).get("grasp_keypoints"),
                "release_keypoints": (self.plan or {}).get("release_keypoints"),
            }
            if self.plan
            else None,
            "outcome": self.outcome,
            "video": self.video,
            "phases": self.phases,
            "final_objects": self.final_objects,
            "error": self.error,
        }


class SimRunner:
    """在 MuJoCo 场景里跑一个 episode。"""

    def __init__(
        self,
        config: PolicyConfig,
        instruction: str,
        *,
        max_frames: int | None = None,
        video: bool | None = None,
        video_path: str | Path | None = None,
        log: Any = print,
    ) -> None:
        self.config = config
        self.instruction = instruction
        self.max_frames = int(max_frames if max_frames is not None else config.sim.max_frames)
        self.record_video = bool(config.sim.video if video is None else video)
        self.video_path = Path(video_path) if video_path else None
        self._log = log or (lambda _m: None)
        self.env = MujocoReKepEnv(
            config.sim.scene,
            height=config.sim.height,
            width=config.sim.width,
            bounds_min=config.sim.bounds_min,
            bounds_max=config.sim.bounds_max,
            camera=config.sim.camera or DEFAULT_PANDA_CAMERA,
            record_frames=self.record_video,
        )
        self.policy = build_policy(
            config,
            ik=self.env,
            log=self._log,
            assume_grasp_success=False,
            bounds_min=config.sim.bounds_min,
            bounds_max=config.sim.bounds_max,
            reset_joint_pos=self.env.reset_joint_positions(),
        )
        self._wrap_perception()

    def _wrap_perception(self) -> None:
        """给逐帧世界状态补上仿真独有的抓取信息。

        ``movable_keypoints`` 让求解器知道“手里物体的关键点会跟着动”；没有它，
        放置阶段的路径会被当成静止障碍来优化。
        """
        base_world_state = getattr(self.policy.perception, "world_state", None)
        if not callable(base_world_state):
            return
        env = self.env

        def world_state(obs: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, Any]:
            world = base_world_state(obs, snapshot)
            grasped_names: set[str] = set()
            for item in env.object_state():
                if env.is_grasping(item["label"]):
                    grasped_names.add(item["name"])
            world["movable_keypoints"] = solver_mask_indices_for_objects(
                snapshot, grasped_names
            )
            world["is_grasping"] = bool(grasped_names)
            return world

        self.policy.perception.world_state = world_state  # type: ignore[method-assign]

    # ------------------------------------------------------------ observation
    def _state_and_names(self) -> tuple[np.ndarray, list[str]]:
        ee = np.asarray(self.env.get_ee_pose(), dtype=float).reshape(7)  # xyzw
        arm = np.asarray(self.env.get_arm_joint_postions(), dtype=float).reshape(-1)
        gripper = float(self.env.last_og_gripper_action)
        state = np.concatenate([ee, [gripper], arm])
        names = [f"ee_pose.{i}" for i in range(7)]
        names += ["gripper.0"]
        names += [f"arm_joint_state.{i}" for i in range(arm.size)]
        return state, names

    def _scene_objects(self) -> list[dict[str, Any]]:
        objects: list[dict[str, Any]] = []
        for item in self.env.object_state():
            objects.append(
                {
                    "name": item["name"],
                    "type": "rigid" if item["movable"] else "geometry",
                    "position": [float(v) for v in item["position_m"]],
                    "quat_wxyz": _quat_xyzw_to_wxyz(item.get("quaternion_xyzw", [0, 0, 0, 1])),
                    "movable": bool(item["movable"]),
                    "region": bool(item["region"]),
                }
            )
        return objects

    def _camera_payload(self, cam: dict[str, np.ndarray], depth_topic: str) -> dict[str, Any]:
        intr = self.env.intr
        k = np.array(
            [
                [intr["fx"], 0.0, intr["cx"]],
                [0.0, intr["fy"], intr["cy"]],
                [0.0, 0.0, 1.0],
            ]
        )
        extr = np.eye(4)
        extr[:3, :3] = np.asarray(self.env.data.cam_xmat[self.env.cam_id], dtype=float).reshape(3, 3)
        extr[:3, 3] = np.asarray(self.env.data.cam_xpos[self.env.cam_id], dtype=float)
        return {depth_topic: {"intrinsics": k.tolist(), "extrinsics": extr.tolist()}}

    def _needs_camera(self) -> bool:
        """只有视频、DINOv2 和 VLM 需要渲染；模板规划 + scene_objects 不碰 GL。"""
        if self.record_video:
            return True
        if self.config.perception.backend == "dino":
            return True
        return self.config.resolve_plan_source() == "vlm"

    def observation(self, *, include_image: bool = False) -> Observation:
        state, names = self._state_and_names()
        images: dict[str, np.ndarray] = {}
        depths: dict[str, np.ndarray] = {}
        camera_info: dict[str, Any] | None = None
        if include_image or self.config.perception.backend == "dino":
            cam = self.env.get_cam_obs()[0]
            p = self.config.perception
            images[p.image_topic] = cam["rgb"]
            depths[p.depth_topic] = cam["depth"]
            camera_info = self._camera_payload(cam, p.depth_topic)
        return Observation(
            state=state,
            state_names=names,
            images=images,
            depths=depths,
            scene_objects=self._scene_objects(),
            camera_info=camera_info,
        )

    # ------------------------------------------------------------------ run
    def run(self) -> EpisodeResult:
        self.env.reset()
        self.policy.reset_episode()
        self.policy.set_instruction(self.instruction)
        initial_positions = self.env.object_positions()
        self._log(f"[sim] scene={self.config.sim.scene} instruction={self.instruction!r}")

        frames = 0
        error: str | None = None
        action = self.policy.act(self.observation(include_image=self._needs_camera()))
        if self.policy.snapshot:
            try:
                points = [k["position_m"] for k in self.policy.snapshot["keypoints"]]
                self.env.register_keypoints(points)
            except Exception as exc:  # noqa: BLE001 - 关键点跟踪只是可选优化
                self._log(f"[sim] register_keypoints skipped: {type(exc).__name__}: {exc}")

        grasp_failures = 0
        try:
            while frames < self.max_frames:
                if action.done:
                    break
                if action.values is not None:
                    intent_type = str((action.intent or {}).get("type", ""))
                    try:
                        if intent_type == "close_gripper":
                            self.env.close_gripper()  # 含 _try_attach：仿真里要真正抓住
                        elif intent_type == "open_gripper":
                            self.env.open_gripper()
                        else:
                            self.env.execute_action(
                                np.asarray(action.values, dtype=float), precise=True
                            )
                    except UnreachablePose as exc:
                        self._log(f"[sim] frame {frames}: unreachable pose ({exc}); skip")
                    if intent_type == "close_gripper":
                        ok = bool(self.env.is_grasping())
                        if not ok:
                            grasp_failures += 1
                        self._log(f"[sim] frame {frames}: grasp feedback={ok}")
                        self.policy.report_grasp(ok)
                frames += 1
                action = self.policy.act(self.observation(include_image=False))
            else:
                error = f"max_frames={self.max_frames} reached"
        except Exception as exc:  # noqa: BLE001 - 把异常变成结构化结果
            error = f"{type(exc).__name__}: {exc}"
            self._log(f"[sim] aborted: {error}")

        if action.done and error is None:
            # 释放动作后策略即结束；先让物体在仿真里落下稳定，再判定成功
            self.env.settle(120)

        plan = self.policy.plan or {}
        outcome = evaluate_success(self.env, infer_success_spec(plan), initial_positions)
        if error is not None:
            status = "failed"
        elif outcome.get("ok") is True:
            status = "succeeded"
        elif outcome.get("ok") is False:
            status = "failed"
        else:
            status = "finished"
        if grasp_failures:
            status = "failed"

        video = None
        if self.record_video:
            video = self._save_video()
        result = EpisodeResult(
            status=status,
            frames=frames,
            plan=plan or None,
            outcome=outcome,
            video=video,
            phases=self.policy.phases,
            final_objects=self.env.object_positions(),
            error=error,
        )
        self._log(
            f"[sim] status={status} frames={frames} outcome={json.dumps(outcome, ensure_ascii=False)}"
        )
        return result

    def _save_video(self) -> str | None:
        target = self.video_path
        if target is None:
            stamp = __import__("time").strftime("%Y%m%d_%H%M%S")
            directory = self.config.sim.video_dir or (self.config.artifact_dir / "videos")
            directory.mkdir(parents=True, exist_ok=True)
            target = Path(directory) / f"rekep_{stamp}.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            return str(self.env.save_video(str(target)))
        except Exception as exc:  # noqa: BLE001 - 视频失败不影响任务结果
            self._log(f"[sim] save_video failed: {type(exc).__name__}: {exc}")
            return None

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:  # noqa: BLE001
            pass
