"""ReKep 策略核心：把感知 → 规划 → 执行接到一个与宿主无关的步进接口上。

一个 episode 内的时序（同一进程内顺序调用，无并发）：
    首帧：perception.keypoints(obs) → planner.plan(...) → executor.start_episode(...)
    每帧：perception.world_state(obs) → executor.step(world) → 动作意图
          → 按 robot profile 组装成宿主命名的动作向量

本模块不知道 dora / Forge / benchmark 的存在：观测是普通 dict，动作是
``np.ndarray``。算法实现由工厂注入（见 ``factory.py``），因此可以整体替换为
fake 组件做单测。
"""

from __future__ import annotations

import os
from typing import Any, Protocol

import numpy as np

from .errors import PolicyError

from .profile import RobotProfile

# 夹爪从张开到夹紧需要多帧：宿主若每步只走部分行程，下一帧的 hold 会用
# "当前仍张开"的状态值，所以必须锁存。
GRIPPER_HOLD_FRAMES = 8

# 构建标记：构造时打一行（纯 ASCII），用来确认线上跑的是不是这份代码。
# 之前遇到过"改了代码但日志不出现"的情况，靠这行能立刻分辨是没部署还是没走到分支。
CORE_BUILD = "core-v3-gripper-latch"


class PerceptionModule(Protocol):
    def keypoints(self, obs: dict[str, Any]) -> dict[str, Any]:
        """一帧观测 → perception snapshot（keypoints/objects/observation_id）。"""
        ...


class PlannerModule(Protocol):
    def plan(self, instruction: str, snapshot: dict[str, Any]) -> dict[str, Any]:
        """指令 + snapshot → digest-bound ReKep 计划（stages/constraints）。"""
        ...


class ExecutorModule(Protocol):
    def start_episode(self, plan: dict[str, Any], snapshot: dict[str, Any]) -> None: ...

    def step(self, world_state: dict[str, Any]) -> dict[str, Any]:
        """推进执行，返回动作意图：
        {"type": "cartesian", "pose7": [x,y,z,q0,q1,q2,q3], "gripper": "open"|"close"|"hold"}
        {"type": "close_gripper"} / {"type": "open_gripper"}
        {"type": "done"} / {"type": "waiting"}

        ``pose7`` 的四元数顺序与宿主观测保持一致，策略不做转换。
        """
        ...


class ReKepPolicy:
    """感知/规划在 episode 首帧触发一次；其后每帧执行推进一步。"""

    def __init__(
        self,
        profile: RobotProfile,
        perception: PerceptionModule,
        planner: PlannerModule,
        executor: ExecutorModule,
        *,
        log: Any = None,
        assume_grasp_success: bool = True,
    ) -> None:
        self.profile = profile
        self.perception = perception
        self.planner = planner
        self.executor = executor
        self._log = log or (lambda _m: None)
        self._log(
            f"[rekep-core] build={CORE_BUILD} gripper_open={profile.gripper_open_value} "
            f"gripper_close={profile.gripper_close_value} hold_frames={GRIPPER_HOLD_FRAMES}"
        )
        self._instruction = ""
        self._snapshot: dict[str, Any] | None = None
        self._plan: dict[str, Any] | None = None
        self._last_world: dict[str, Any] | None = None
        self._episode_frames = 0
        self._finished = False
        self._hold = False
        self._bad_pose_logged = False
        # True：夹爪命令一发就按成功推进（宿主没有抓取反馈时的默认）。
        # False：等宿主执行完 close_gripper 后调用 report_grasp(ok)。
        self._assume_grasp_success = bool(assume_grasp_success)
        self._awaiting_grasp = False
        self._gripper_hold = None
        self.last_intent: dict[str, Any] | None = None

    @property
    def plan(self) -> dict[str, Any] | None:
        return self._plan

    @property
    def snapshot(self) -> dict[str, Any] | None:
        return self._snapshot

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def phases(self) -> list[dict[str, Any]]:
        inner = getattr(self.executor, "_impl", self.executor)
        return list(getattr(inner, "_phases", []) or getattr(self.executor, "phases", []) or [])

    def reset_episode(self) -> None:
        self._snapshot = None
        self._plan = None
        self._last_world = None
        self._episode_frames = 0
        self._finished = False
        self._hold = False
        self._bad_pose_logged = False
        self._gripper_hold = None
        self._awaiting_grasp = False
        self.last_intent = None

    def set_instruction(self, text: str) -> None:
        self._instruction = text
        # 新指令使旧计划失效；下一次 step 重新感知+规划
        self._plan = None
        self._snapshot = None

    # ----------------------------------------------------------------- step
    def step(self, obs: dict[str, Any]) -> np.ndarray | None:
        if self._finished and not self._hold:
            return None
        state = np.asarray(obs.get("state", []), dtype=np.float64)
        names = list(obs.get("state_names", []))
        if state.size == 0 or not names:
            return None
        self._episode_frames += 1

        if self._plan is None:
            self._snapshot = self.perception.keypoints(obs)
            if not self._instruction:
                raise PolicyError("NO_INSTRUCTION", "宿主未下发任务指令")
            self._plan = self.planner.plan(self._instruction, self._snapshot)
            self.executor.start_episode(self._plan, self._snapshot)
            self._log(
                f"episode 规划完成：plan={self._plan.get('plan_id')} "
                f"stages={self._plan.get('num_stages')} source={self._plan.get('source')}"
            )
            objs = self._snapshot.get("objects") or []
            self._log(
                "snapshot objects: "
                + ", ".join(f"{o['name']}({'M' if o.get('movable') else 'R'})" for o in objs)
            )
            if os.environ.get("REKEP_SAFE_HOLD") == "1":
                # 诊断开关：只规划不动作，用于区分"策略运动导致崩溃"与"场景本身崩溃"
                self._hold = True
                self._log("REKEP_SAFE_HOLD=1：本集只保持位姿，不执行计划")

        world_fn = getattr(self.perception, "world_state", None)
        if callable(world_fn):
            world = world_fn(obs, self._snapshot)
        else:
            world = self._default_world(obs)
        self._last_world = world
        if self._hold:
            return self._hold_action(world, state, names)
        intent = self.executor.step(world)
        self.last_intent = intent
        return self._to_action(intent, world, state, names)

    def act(self, obs: Any) -> Any:
        """一步推理：接受 ``Observation`` 或观测 dict，返回 ``PolicyAction``。"""
        from .schema import PolicyAction

        payload = obs.to_obs() if hasattr(obs, "to_obs") else obs
        values = self.step(payload)
        intent = dict(self.last_intent or {})
        done = bool(self._finished or intent.get("type") == "done")
        return PolicyAction(
            values=values,
            names=list(self.profile.action_names),
            intent=intent,
            done=done,
        )

    def report_grasp(self, ok: bool) -> dict[str, Any] | None:
        """宿主在执行完 ``close_gripper`` 后回告抓取结果。

        只有构造时 ``assume_grasp_success=False`` 才需要调用；重复调用是空操作。
        """
        if not self._awaiting_grasp:
            return None
        self._awaiting_grasp = False
        return self.executor.on_grasp_result(bool(ok))  # type: ignore[attr-defined]

    def _sanitize_pose(self, pose7: np.ndarray) -> np.ndarray | None:
        """位姿合法性：有限值、四元数归一化、工作空间裁剪。非法则返回 None。"""
        p = np.asarray(pose7, dtype=float).reshape(-1)
        if p.size != 7 or not np.all(np.isfinite(p)):
            return None
        quat = p[3:]
        n = float(np.linalg.norm(quat))
        if n < 1e-6:
            return None
        p = p.copy()
        p[3:] = quat / n
        if self.profile.bounds_min is not None and self.profile.bounds_max is not None:
            p[:3] = np.clip(p[:3], np.asarray(self.profile.bounds_min),
                            np.asarray(self.profile.bounds_max))
        return p

    def _hold_action(self, world, state, names) -> np.ndarray | None:
        """episode 已结束/失败后保持位姿：继续逐步供动作，让宿主正常走到步数上限。"""
        pose7 = np.asarray(world["ee_pose"], dtype=float)
        if self.profile.action_space == "ee":
            # 原样下发（观测与动作同一四元数约定；转换会让 IK 拒绝）
            return self.profile.compose_ee_action(np.asarray(pose7, dtype=float), "hold", state, names)
        seed = np.array(
            [dict(zip(names, state, strict=False)).get(n, 0.0)
             for n in self.profile.arm_action_names], dtype=np.float64)
        return self.profile.compose_joint_action(seed, "hold", state, names)

    def _default_world(self, obs: dict[str, Any]) -> dict[str, Any]:
        """感知模块未提供 world_state 时的兜底（主要供测试/假组件使用）。"""
        by_name = dict(
            zip(obs.get("state_names", []), obs.get("state", []), strict=False)
        )
        pose_names = self.profile.pose_action_names
        if pose_names:
            ee = np.array([float(by_name.get(n, 0.0)) for n in pose_names], dtype=float)
        else:
            ee = np.array(
                [float(by_name.get(f"left_ee_pose.{i}", 0.0)) for i in range(7)]
            )
        arm = np.array(
            [float(by_name.get(n, 0.0)) for n in self.profile.arm_action_names],
            dtype=float,
        )
        kps = np.asarray(
            [k["position_m"] for k in (self._snapshot or {}).get("keypoints", [])],
            dtype=float,
        )
        if kps.size == 0:
            kps = np.zeros((1, 3), dtype=float)
        return {"ee_pose": ee, "arm_q": arm, "keypoints": kps}

    # ------------------------------------------------------- intent → action
    def _log_phase_summary(self) -> None:
        """episode 收尾时打印执行器阶段事件——诊断"抓没抓住/哪步失败"的关键。

        执行器可能被 ``ExecutorAdapter`` 包一层，所以先试 ``phases`` 属性，
        再退到 ``_impl._phases`` / ``_phases``。
        """
        phases = getattr(self.executor, "phases", None)
        if phases is None:
            inner = getattr(self.executor, "_impl", self.executor)
            phases = getattr(inner, "_phases", None)
        if not phases:
            return
        grasps = [p for p in phases if str(p.get("phase", "")).endswith("_grasp")]
        ok = sum(1 for p in grasps if p.get("ok"))
        failed = [p for p in phases if "failed" in str(p.get("phase", ""))]
        guard_drops = int(getattr(self.executor, "_guard_drops", 0) or 0)
        self._log(
            f"执行统计：阶段事件 {len(phases)} 条；抓取事件 {len(grasps)} 条"
            f"（成功 {ok} / 失败 {len(grasps) - ok}）；求解失败 {len(failed)} 条；"
            f"安全层丢弃 {guard_drops} 个动作"
        )
        for item in phases[-10:]:
            self._log(f"  {item}")

    def _log_close_distance(self, world: dict[str, Any]) -> None:
        """闭合夹爪时打印"末端到最近关键点"的距离 —— 判断是没到位还是没夹住。

        日志保持**纯 ASCII**：远端 stdout 编码不明时中文可能被吞掉。
        """
        try:
            source = self._last_world if self._last_world is not None else world
            raw_keypoints = source.get("keypoints")
            keypoints = (
                np.asarray(raw_keypoints, dtype=float)
                if raw_keypoints is not None
                else np.zeros((0, 3), dtype=float)
            )
            ee = np.asarray(world["ee_pose"], dtype=float)[:3]
            if keypoints.size:
                distances = np.linalg.norm(keypoints - ee, axis=1)
                nearest = int(np.argmin(distances))
                self._log(
                    f"[rekep-core] close EE={np.round(ee, 3).tolist()} "
                    f"nearest=kp{nearest} dist={float(distances[nearest]):.3f} m"
                )
            else:
                self._log(f"[rekep-core] close EE={np.round(ee, 3).tolist()} no-keypoints")
        except Exception as exc:  # noqa: BLE001 - 诊断日志不能影响主流程
            self._log(f"[rekep-core] close-diag-failed {type(exc).__name__}: {exc}")

    def _latch_gripper(
        self, world: dict[str, Any], state: np.ndarray, names: list[str]
    ) -> np.ndarray | None:
        """保持位姿、继续闭合/张开夹爪 N 帧（见 ``GRIPPER_HOLD_FRAMES``）。"""
        mode, remaining = self._gripper_hold or ("hold", 0)
        pose7 = np.asarray(world["ee_pose"], dtype=float)
        if self.profile.action_space == "ee":
            action = self.profile.compose_ee_action(np.asarray(pose7, dtype=float), mode, state, names)
        else:
            seed = np.array(
                [dict(zip(names, state, strict=False)).get(n, 0.0)
                 for n in self.profile.arm_action_names], dtype=np.float64)
            action = self.profile.compose_joint_action(seed, mode, state, names)
        remaining -= 1
        self._gripper_hold = (mode, remaining) if remaining > 0 else None
        return action

    def _to_action(
        self,
        intent: dict[str, Any],
        world: dict[str, Any],
        state: np.ndarray,
        names: list[str],
    ) -> np.ndarray | None:
        kind = intent.get("type")
        if getattr(self, "_gripper_hold", None) is not None and kind not in ("done", "failed"):
            return self._latch_gripper(world, state, names)
        if kind in ("done", "failed"):
            self._finished = True
            self._hold = True
            self._log_phase_summary()
            if kind == "failed":
                self._log(f"episode 执行失败: {intent.get('error')}")
            else:
                self._log("episode 执行结束")
            return self._hold_action(world, state, names)
        if kind == "waiting":
            return None

        if kind == "cartesian":
            pose7 = np.asarray(intent["pose7"], dtype=float)
            gripper = str(intent.get("gripper", "hold"))
            clean = self._sanitize_pose(pose7)
            if clean is None:
                # 非法位姿（NaN/退化四元数）绝不能下发给环境：PhysX 会整体崩 CUDA
                if not self._bad_pose_logged:
                    self._bad_pose_logged = True
                    self._log(f"丢弃非法位姿动作，改为保持位姿: {pose7}")
                return self._hold_action(world, state, names)
            pose7 = clean
        elif kind in ("close_gripper", "open_gripper"):
            # 夹爪动作：保持当前末端位姿，只改夹爪
            pose7 = np.asarray(world["ee_pose"], dtype=float)
            gripper = "close" if kind == "close_gripper" else "open"
        else:
            raise PolicyError("BAD_INTENT", f"未知动作意图: {kind!r}")

        if self.profile.action_space == "ee":
            action = self.profile.compose_ee_action(np.asarray(pose7, dtype=float), gripper, state, names)
        else:
            seed = np.array(
                [dict(zip(names, state, strict=False)).get(n, 0.0)
                 for n in self.profile.arm_action_names],
                dtype=np.float64,
            )
            arm_q = self.profile.solve_ik(pose7, seed)
            action = self.profile.compose_joint_action(arm_q, gripper, state, names)

        # 夹爪命令发出后按"执行成功"推进状态机（评测观测不提供抓取反馈）
        if kind == "close_gripper":
            self._log_close_distance(world)
            self._gripper_hold = ("close", GRIPPER_HOLD_FRAMES)
            if self._assume_grasp_success:
                self.executor.on_grasp_result(True)  # type: ignore[attr-defined]
            else:
                self._awaiting_grasp = True
        elif kind == "open_gripper":
            self._gripper_hold = ("open", GRIPPER_HOLD_FRAMES)
            self.executor.on_release_done()  # type: ignore[attr-defined]
        return action