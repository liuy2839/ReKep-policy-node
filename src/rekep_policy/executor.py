"""分阶段求解执行状态机（步进式，不推进仿真）。

``start_episode(plan, snapshot)`` 后每帧调用 ``step(world_state)``，至多产出一个
动作意图（Cartesian 目标 + 夹爪），由宿主 1:1 执行。求解器（subgoal/path）来自
随包参考运行时，IK 由外部注入（仿真中即 MuJoCo 的逆解）。
"""

from __future__ import annotations

import os
import traceback
from typing import Any

import numpy as np

from .planner import load_functions

# 姿态模式：
#   "current"     —— 永远保持当前末端朝向（**默认**，最稳）
#   "downward"    —— 投影成"夹爪朝下 + 保留 yaw"（IK 可达的抓取姿态）
#   "solver"      —— 直接用求解器给的姿态（实测 IK 解不出，误差 35 cm）
#   "grasp_solver"—— 抓取阶段用求解姿态，其余保持当前
#
# 实测：直接用求解器姿态会让跟踪误差从 6 cm 恶化到 35 cm —— 环境 cuRobo IK
# 解不出任意朝向。`downward` 是"既抓得住又可达"的折中，用 REKEP_ORIENTATION_MODE
# 切换后做 A/B。
ORIENTATION_MODE = os.environ.get("REKEP_ORIENTATION_MODE", "current").strip() or "current"

# 每阶段帧数预算（0=不限）。900 步 / 8 阶段 ≈ 110，留一点余量。
STAGE_FRAME_BUDGET = int(os.environ.get("REKEP_STAGE_FRAME_BUDGET", "0") or 0)

# 只执行前 N 个阶段（0=不裁剪）。官方计分最低档是"任意一件放对"=25 分，
# 900 步不够放 4 件，所以先用 REKEP_MAX_STAGES=2 集中资源拿这一档。
MAX_STAGES = int(os.environ.get("REKEP_MAX_STAGES", "0") or 0)

# 计划循环：最后一个阶段跑完不结束，回到第 1 阶段重来。
# "推"一次只能挪 10–14 cm，而工具离工具箱 30–40 cm；循环推动才能把它一路走进去。
LOOP_PLAN = os.environ.get("REKEP_LOOP_PLAN", "0").strip() in ("1", "true", "True")
MAX_LOOPS = int(os.environ.get("REKEP_MAX_LOOPS", "0") or 0)

# 到位再推进（waypoint 保持）
# 8 cm → 3.9 cm 是靠 2 cm/8 帧做到的；实测抓取需要 1–2 cm，这里再收紧一档。
WAYPOINT_TOL_M = 0.015
WAYPOINT_MAX_HOLD = 8


# ------------------------------------------------------- 姿态可达性投影
def _quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float).reshape(4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _matrix_to_quat_wxyz(matrix: np.ndarray) -> np.ndarray:
    m = np.asarray(matrix, dtype=float).reshape(3, 3)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    quat = np.array([w, x, y, z], dtype=float)
    return quat / np.linalg.norm(quat)


def _quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = (float(v) for v in np.asarray(q, dtype=float).reshape(4))
    return _quat_wxyz_to_matrix(np.array([w, x, y, z], dtype=float))


def _matrix_to_quat_xyzw(matrix: np.ndarray) -> np.ndarray:
    w, x, y, z = _matrix_to_quat_wxyz(matrix)
    return np.array([x, y, z, w], dtype=float)


def project_downward_orientation(quat_xyzw: np.ndarray) -> np.ndarray:
    """把任意朝向投影成"夹爪朝下"的姿态，**保留 yaw**（输入/输出均为 xyzw）。

    背景：直接下发求解器的任意朝向时，环境 cuRobo IK 解不出来（实测跟踪误差
    6 → 35 cm，一件都抓不到）。而"朝下抓取 + 保留绕 z 的 yaw"是标准可达姿态，
    既满足拓扑抓取需求，又落在 IK 可达集内。

    做法：取源姿态 x 轴在水平面的投影作新 x 轴（= yaw），z 轴固定 ``[0,0,-1]``，
    再正交化出 y 轴。
    """
    rotation = _quat_xyzw_to_matrix(quat_xyzw)
    x_axis = rotation[:, 0].copy()
    x_axis[2] = 0.0
    if float(np.linalg.norm(x_axis)) < 1e-6:
        x_axis = np.array([1.0, 0.0, 0.0])
    x_axis /= np.linalg.norm(x_axis)
    z_axis = np.array([0.0, 0.0, -1.0])
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    return _matrix_to_quat_xyzw(np.column_stack([x_axis, y_axis, z_axis]))

# 执行节奏（900 步预算内跑完 4 次抓放）：
# 实测对照：抽稀 4x/保持 6 帧/2 cm → 能搬 2 件但精度掉到 8.3 cm；
# 不抽稀/保持 15 帧/1 cm → 精度 1.4 cm 但只搬得动 1 件。
# 这里取中间：抽稀 2x、保持 8 帧、判据 1.5 cm。
WAYPOINT_STRIDE = 2
FAST_MAX_HOLD = 8
FAST_TOL_M = 0.015
FAST_SETTLE_MAX = 10
# 抓取阶段闭合前允许等更多帧（实测 15 帧时手臂还没降到物体高度就闭合了）
GRASP_SETTLE_MAX = 30
# 快速模式：waypoint 更稀（抽稀 4x）、判据更松、等待更短。
# 实测代价：跟踪误差 1.4 cm → 8.3 cm；换来的是一轮能多走 1–2 个阶段。
# 默认关闭；用 REKEP_FAST_MODE=1 打开。
FAST_MODE = os.environ.get("REKEP_FAST_MODE", "0").strip() in ("1", "true", "True")


def _limit_stages(plan: dict[str, Any], limit: int) -> dict[str, Any]:
    """只保留前 ``limit`` 个阶段。

    依据官方计分：``get_score`` 是 4 档 [25,50,75,100]，**放对任意一件就 25 分**。
    900 步跑不完 4 件，所以优先把全部预算压在一件上——先拿到非零分。
    """
    if limit <= 0:
        return plan
    stages = list(plan.get("stages") or [])
    if len(stages) <= limit:
        return plan
    trimmed = dict(plan)
    trimmed["stages"] = stages[:limit]
    trimmed["grasp_keypoints"] = list(plan.get("grasp_keypoints") or [])[:limit]
    trimmed["release_keypoints"] = list(plan.get("release_keypoints") or [])[:limit]
    trimmed["num_stages"] = limit
    print(f"[rekep-core] 计划裁剪到前 {limit} 阶段（原 {len(stages)}）", flush=True)
    return trimmed


def _drop_trailing_reset_stage(plan: dict[str, Any]) -> dict[str, Any]:
    """丢掉末尾的"复位手臂"阶段。

    VLM 的 9 阶段计划里最后一阶段通常是"把末端移回 home"，它**不参与判分**，
    却要吃掉约 100 步（900 步预算的九分之一）。判定条件：最后一阶段没有抓取、
    也没有释放关键点。
    """
    try:
        stages = list(plan.get("stages") or [])
        grasp = list(plan.get("grasp_keypoints") or [])
        release = list(plan.get("release_keypoints") or [])
        if len(stages) >= 2 and grasp and release:
            last_subgoal = str((stages[-1] or {}).get("subgoal_constraints", ""))
            mentions_home = any(
                word in last_subgoal.lower() for word in ("home", "reset", "initial")
            )
            if int(grasp[-1]) == -1 and int(release[-1]) == -1 and mentions_home:
                trimmed = dict(plan)
                trimmed["stages"] = stages[:-1]
                trimmed["grasp_keypoints"] = grasp[:-1]
                trimmed["release_keypoints"] = release[:-1]
                trimmed["num_stages"] = len(stages) - 1
                print(
                    f"[rekep-core] 丢弃末尾复位阶段：num_stages {len(stages)} → {len(stages) - 1}",
                    flush=True,
                )
                return trimmed
    except Exception as exc:  # noqa: BLE001 - 规划处理失败不该打死节点
        print(f"[rekep-core] 阶段裁剪失败（忽略）: {type(exc).__name__}: {exc}", flush=True)
    return plan


def dedupe_points(points: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """去掉相邻重复位姿（重复控制点会让 ``scipy.splprep`` 抛错）。"""
    if points.shape[0] <= 1:
        return points
    keep = [0]
    for i in range(1, points.shape[0]):
        if np.linalg.norm(points[i, :3] - points[keep[-1], :3]) > tol:
            keep.append(i)
    return points[keep]


def linear_interpolate_poses(points: np.ndarray, num_steps: int) -> np.ndarray:
    """按弧长线性插值位姿（位置列线性、四元数归一化），用于退化路径兜底。"""
    n = max(int(num_steps), 2)
    if points.shape[0] == 0:
        return np.zeros((n, 7))
    if points.shape[0] == 1:
        return np.repeat(points, n, axis=0)
    deltas = np.linalg.norm(np.diff(points[:, :3], axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(deltas)])
    if arc[-1] <= 1e-9:
        return np.repeat(points[:1], n, axis=0)
    targets = np.linspace(0.0, arc[-1], n)
    out = np.empty((n, points.shape[1]), dtype=float)
    for dim in range(points.shape[1]):
        out[:, dim] = np.interp(targets, arc, points[:, dim])
    if points.shape[1] >= 7:
        quat = out[:, 3:7]
        norm = np.linalg.norm(quat, axis=1, keepdims=True)
        norm[norm < 1e-9] = 1.0
        out[:, 3:7] = quat / norm
    return out


def pose_to_solver_convention(pose: np.ndarray, convention: str) -> np.ndarray:
    """宿主位姿的四元数顺序 → 参考求解器固定使用的 xyzw（scipy 约定）。"""
    pose = np.asarray(pose, dtype=float).copy()
    if convention == "wxyz":
        w, x, y, z = pose[3:7]
        pose[3:7] = [x, y, z, w]
    return pose


def pose_to_host_convention(pose: np.ndarray, convention: str) -> np.ndarray:
    """参考求解器 xyzw → 宿主位姿的四元数顺序。"""
    pose = np.asarray(pose, dtype=float).copy()
    if convention == "wxyz":
        x, y, z, w = pose[3:7]
        pose[3:7] = [w, x, y, z]
    return pose


def _max_constraint_violation(debug: dict[str, Any]) -> float:
    """子目标求解器的约束违反量（米/弧度），用于决定是否重试。"""
    values = debug.get("subgoal_violation") or []
    try:
        return max((abs(float(v)) for v in values), default=0.0)
    except (TypeError, ValueError):
        return 0.0


class ExecutorConfig:
    def __init__(self, **kw: Any) -> None:
        self.constraint_tolerance: float = kw.get("constraint_tolerance", 0.10)
        # 抓取时末端往物体里探多深（米）。实测 0.03 时闭合点离物体中心还有几厘米，
        # 手指夹不到；可用 REKEP_GRASP_DEPTH 覆盖做 A/B。
        self.grasp_depth: float = float(
            os.environ.get("REKEP_GRASP_DEPTH", kw.get("grasp_depth", 0.03))
        )
        self.interpolate_pos_step_size: float = kw.get("interpolate_pos_step_size", 0.05)
        self.interpolate_rot_step_size: float = kw.get("interpolate_rot_step_size", 0.34)
        self.subgoal_sampling_maxfun: int = kw.get("subgoal_sampling_maxfun", 2000)
        self.path_sampling_maxfun: int = kw.get("path_sampling_maxfun", 2000)
        self.minimizer_maxiter: int = kw.get("minimizer_maxiter", 100)
        self.seed: int = kw.get("seed", 0)
        # 安全：路径点距任意障碍物中心小于该半径时跳过（环境无碰撞模型）
        self.obstacle_radius: float = kw.get("obstacle_radius", 0.06)
        # 安全：末端最低高度（相对场景最低关键点）
        self.min_clearance: float = kw.get("min_clearance", 0.01)
        # 姿态模式：current（默认）/ downward / solver / grasp_solver
        self.orientation_mode: str = str(
            kw.get("orientation_mode", os.environ.get("REKEP_ORIENTATION_MODE", "current"))
        ).strip() or "current"
        # 宿主观测/动作的四元数顺序；参考求解器内部固定 xyzw（scipy 约定）
        self.quat_convention: str = str(
            kw.get("quat_convention", os.environ.get("REKEP_QUAT_CONVENTION", "xyzw"))
        ).strip().lower() or "xyzw"
        if self.quat_convention not in ("xyzw", "wxyz"):
            raise ValueError(
                f"quat_convention 必须是 xyzw/wxyz，收到 {self.quat_convention!r}"
            )
        # 0 = 不限；每阶段帧预算，防止前一阶段吃光整个 episode
        self.stage_frame_budget: int = int(
            kw.get("stage_frame_budget", os.environ.get("REKEP_STAGE_FRAME_BUDGET", "0") or 0)
        )
        # 0 = 不裁剪；只执行前 N 个阶段
        self.max_stages: int = int(
            kw.get("max_stages", os.environ.get("REKEP_MAX_STAGES", "0") or 0)
        )
        self.loop_plan: bool = bool(kw.get("loop_plan", False))
        self.max_loops: int = int(kw.get("max_loops", 0) or 0)
        # 到位再推进：waypoint 距末端小于该值（米）才弹出下一个
        self.waypoint_tol_m: float = float(kw.get("waypoint_tol_m", 0.015))
        self.waypoint_max_hold: int = int(kw.get("waypoint_max_hold", 8))
        self.waypoint_stride: int = int(kw.get("waypoint_stride", 2))
        self.grasp_settle_max: int = int(kw.get("grasp_settle_max", 30))
        self.settle_max: int = int(kw.get("settle_max", 15))
        # 快速模式：更稀的 waypoint + 更松的到位判据
        self.fast_mode: bool = bool(kw.get("fast_mode", False))


class IKAdapter:
    """把外部 IK 适配成 reference solver 期望的 .solve(target_homo, ...)。"""

    def __init__(self, solve_result_fn) -> None:
        self._fn = solve_result_fn

    def solve(self, target_pose_homo, position_tolerance=0.01, orientation_tolerance=0.05,
              position_weight=1.0, orientation_weight=0.05, max_iterations=150,
              initial_joint_pos=None):
        return self._fn(target_pose_homo, position_tolerance, orientation_tolerance,
                        position_weight, orientation_weight, max_iterations,
                        initial_joint_pos)


class _StepResult(dict):
    """动作意图：见 rekep_policy.core.ExecutorModule 协议。"""


class ReKepExecutor:
    """episode 级状态机：start_episode(plan) 后每帧 step(world_state)。"""

    def __init__(self, ik, *, config: ExecutorConfig | None = None,
                 solver_factory=None, transform_utils=None, interpolate=None,
                 reset_joint_pos: np.ndarray | None = None,
                 bounds_min=(-0.7, -0.9, 0.0), bounds_max=(0.7, 0.6, 1.3)):
        """ik: IKAdapter；solver_factory(subgoal_cfg, path_cfg, ik, reset_q) →
        (subgoal_solver, path_solver)；transform_utils: 参考 T 模块（quat 转换）；
        interpolate: ``(poses, num_steps) -> dense_poses``，缺省用参考 utils。
        均可由部署层注入；默认走随包参考运行时的实现。"""
        self.ik = ik
        self.config = config or ExecutorConfig()
        self.quat_convention = self.config.quat_convention
        self._solver_factory = solver_factory
        self._T = transform_utils
        self._interpolate = interpolate
        self._reset_q = (
            np.asarray(reset_joint_pos, dtype=float)
            if reset_joint_pos is not None
            else np.zeros(6, dtype=float)
        )
        # 未显式提供 reset 时，首帧按观测里的臂关节维度自适应（HTTP/通用宿主
        # 不会传 reset；7-DoF 观测配 6 维默认值会让求解器广播失败）。
        self._reset_q_explicit = reset_joint_pos is not None
        self._bounds_min = np.asarray(bounds_min, dtype=float)
        self._bounds_max = np.asarray(bounds_max, dtype=float)
        self._plan: dict | None = None
        self._stage = 1
        self._action_queue: list[np.ndarray] = []
        self._first_iter = True
        self._stage_planned = False
        self._phases: list[dict] = []
        self._finished = False
        self._subgoal_solver = None
        self._path_solver = None
        # 诊断：_guard 丢了多少动作、最后一次下发的目标、当前 subgoal。
        # 末端"停在物体 24cm 外就闭合"时，靠这三个量区分是路径没生成还是动作被丢。
        self._guard_drops = 0
        self._guard_drop_samples: list[list[float]] = []
        self._last_cmd: list[float] | None = None
        self._subgoal_pos: list[float] | None = None
        # 到位确认：动作队列一空就闭合夹爪，此时手臂**仍在跟随最后一个 waypoint**，
        # 实测闭合瞬间末端离目标 16–24 cm。闭合前先保持最后目标直到误差收敛。
        self._last_pose7: list[float] | None = None
        self._settle_frames = 0
        self._waypoint_hold = 0
        self._stage_frames = 0
        # 1.5–2 cm：再收紧会让抓取阶段在物体上方"追着压"，把物体推走
        self._settle_tol = 0.02
        self._settle_max = self.config.grasp_settle_max if self.config.fast_mode else self.config.settle_max
        self._waypoint_hold = 0
        self._loops_done = 0

    # ---------------------------------------------------------------- state
    def start_episode(self, plan: dict, snapshot: dict) -> None:
        plan = _drop_trailing_reset_stage(plan)
        plan = _limit_stages(plan, self.config.max_stages)
        # subgoal/path 求解器用随机采样（np.random），不固定种子时同一份计划
        # 每轮结果能差 10 倍（实测 wrench 位移 13.6 cm vs 0.6 cm）。
        seed = int(os.environ.get("REKEP_SCENE_SEED", "0") or 0)
        if seed:
            np.random.seed(seed)
        self._plan = plan
        self._stage = 1
        self._action_queue = []
        self._first_iter = True
        self._stage_planned = False
        self._phases = []
        self._finished = False
        self._guard_drops = 0
        self._guard_drop_samples = []
        self._last_cmd = None
        self._subgoal_pos = None
        self._stage_frames = 0
        self._last_pose7 = None
        self._settle_frames = 0
        self._loops_done = 0
        self._build_solvers(self._reset_q, self._bounds_min, self._bounds_max)

    def _build_solvers(self, reset_q: np.ndarray, bmin, bmax) -> None:
        if self._solver_factory is None:
            from .perception import _ensure_refimpl

            _ensure_refimpl()
            import path_solver as path_mod
            import subgoal_solver as subgoal_mod

            # reference 的构造预热用随机数据触发 numba 编译；偶发命中内部断言
            # （numba 下断言异常本身还会 PicklingError）。预热只是加速，失败不应致命。
            for mod in (subgoal_mod, path_mod):
                cls = mod.SubgoalSolver if mod is subgoal_mod else mod.PathSolver
                orig = cls._warmup
                if not getattr(orig, "_rekep_safe", False):
                    def _safe_warmup(self, _orig=orig):
                        try:
                            _orig(self)
                        except Exception:
                            pass

                    _safe_warmup._rekep_safe = True  # type: ignore[attr-defined]
                    cls._warmup = _safe_warmup

            cfg = self.config
            subgoal_cfg = {
                "bounds_min": list(bmin), "bounds_max": list(bmax),
                "sampling_maxfun": cfg.subgoal_sampling_maxfun,
                "max_collision_points": 60,
                "constraint_tolerance": 1e-4,
                "minimizer_options": {"maxiter": cfg.minimizer_maxiter},
                "grasp_axis_local": [1.0, 0.0, 0.0],
                "grasp_preferred_world_dir": [0.0, 0.0, -1.0],
            }
            path_cfg = {
                "bounds_min": list(bmin), "bounds_max": list(bmax),
                "opt_pos_step_size": 0.20, "opt_rot_step_size": 0.78,
                "opt_interpolate_pos_step_size": 0.03,
                "opt_interpolate_rot_step_size": 0.20,
                "max_collision_points": 60,
                "sampling_maxfun": cfg.path_sampling_maxfun,
                "constraint_tolerance": 1e-4,
                "minimizer_options": {"maxiter": cfg.minimizer_maxiter},
            }
            self._subgoal_solver = subgoal_mod.SubgoalSolver(subgoal_cfg, self.ik, reset_q)
            self._path_solver = path_mod.PathSolver(path_cfg, self.ik, reset_q)
        else:
            self._subgoal_solver, self._path_solver = self._solver_factory(
                reset_q, bmin, bmax
            )
        if self._T is None:
            from .perception import _ensure_refimpl

            _ensure_refimpl()
            import transform_utils as T

            self._T = T

    @staticmethod
    def _transfer_path(start_pose, end_pose, clearance: float = 0.05) -> np.ndarray:
        """无 path 约束时的默认搬运路径：抬起 → 平移 → 落下。

        两点直线在"抓取低点 → 放置高点"时会贴着桌面横扫，实测会把旁边的
        支撑物/目标物直接扫走（蓝块被推到 y=0.46）。先抬到两者更高的那个
        再水平移动，最后垂直下降，是抓放的常规安全形状。中间姿态沿用终点
        姿态（``current`` 模式下就是当前末端朝向）。
        """
        start = np.asarray(start_pose, dtype=float).copy()
        end = np.asarray(end_pose, dtype=float).copy()
        if float(np.linalg.norm(end[:2] - start[:2])) < 0.02:
            # 基本是竖直运动（抓取下降 / 抬升 / 原地释放）：直接到目标，
            # 不要在目标上方再多绕 5 cm。
            return end.reshape(1, -1)
        # 从高处往低处去（抓取 / 放下）：在较低高度平移后垂直下降即可，
        # 不能额外抬高（起始高度已在可达边界附近，再抬 5 cm 会直接 IK 失败）。
        # 从低处往高处去（搬起）：先抬过终点 5 cm，避免贴着桌面横扫。
        base_z = float(start[2] if start[2] >= end[2] else end[2] + clearance)
        # 高处平移会顶到手臂可达边界（起点 0.83 m 时实测整条动作 IK 失败），
        # 限制在舒适工作高度内；终点本身更高时不能下压。
        z_safe = min(base_z, 0.50) if end[2] <= 0.50 else base_z
        above_start = start.copy()
        above_start[2] = z_safe
        above_start[3:7] = end[3:7]
        above_end = end.copy()
        above_end[2] = z_safe
        return dedupe_points(np.vstack([above_start, above_end, end]))

    # --------------------------------------------------------------- solver
    @staticmethod
    def _path_constraints_informative(pat_fns, start, end, keypoints) -> bool:
        """path 约束是否真的限制路径形状。

        模板里 stage2 的 ``get_grasping_cost_by_keypoint_idx`` 在抓取阶段恒为 0，
        对路径没有任何塑形作用。把这种"求解器自由发挥"的路径交给随机优化，
        实测会给出绕圈 1.5–2 m 的合法但荒谬路径（60+ 帧还到不了目标）。没有
        真实约束时直接走直线更稳，也省掉一次最慢的优化。
        """
        if not pat_fns:
            return False
        start_pos = np.asarray(start[:3], dtype=float)
        end_pos = np.asarray(end[:3], dtype=float)
        midpoint = 0.5 * (start_pos + end_pos) + np.array([0.0, 0.0, 0.08])
        probes = [start_pos, end_pos, midpoint]
        for fn in pat_fns:
            try:
                values = [float(fn(point, keypoints)) for point in probes]
            except Exception:  # noqa: BLE001 - 约束异常时保守地走求解器
                return True
            if max(values) - min(values) > 1e-6:
                return True
        return False

    @staticmethod
    def _path_is_sane(path, debug, start_pose, end_pose) -> bool:
        """求解器路径是否可信：IK 全可行 + 弧长不明显绕路。"""
        path = np.asarray(path, dtype=float)
        if path.size == 0 or path.ndim != 2:
            return False
        feasible = debug.get("ik_feasible")
        if feasible is not None and not np.all(np.asarray(feasible, dtype=bool)):
            return False
        straight = float(
            np.linalg.norm(np.asarray(end_pose[:3], float) - np.asarray(start_pose[:3], float))
        )
        full = np.vstack(
            [
                np.asarray(start_pose, dtype=float).reshape(1, -1),
                path,
            ]
        )
        arc = float(np.sum(np.linalg.norm(np.diff(full[:, :3], axis=0), axis=1)))
        return arc <= 1.6 * straight + 0.10

    def _solve_subgoal(self, ee_pose, solver_keypoints, movable_mask,
                       sub_fns, pat_fns, sdf, collision, is_grasp, arm_q):
        """子目标求解 + 约束校验；坏局部解（约束违反 > 2 cm）换种子重试。

        参考求解器是采样式优化：同一份输入约有 1/8 概率停在离目标 5–25 cm
        的局部解，随后抓取必然失败。重试 4 次后失败率 < 2%。
        """
        attempts = max(1, int(os.environ.get("REKEP_SUBGOAL_RETRIES", "4") or 4))
        tol = float(os.environ.get("REKEP_SUBGOAL_TOL", "0.02"))
        base = int(os.environ.get("REKEP_SCENE_SEED", "0") or 0)
        best = None
        rng_state = np.random.get_state()
        try:
            for attempt in range(attempts):
                np.random.seed(base + attempt)
                subgoal, debug = self._subgoal_solver.solve(
                    ee_pose, solver_keypoints, movable_mask, sub_fns, pat_fns,
                    sdf, collision, is_grasp, arm_q,
                    from_scratch=self._first_iter if attempt == 0 else True,
                )
                violation = _max_constraint_violation(debug)
                if best is None or violation < best[0] - 1e-9:
                    best = (violation, subgoal, debug)
                if violation <= tol:
                    break
        finally:
            # 策略是库：不要留下全局 numpy RNG 的副作用
            np.random.set_state(rng_state)
        if os.environ.get("REKEP_DEBUG_SUBGOAL") == "1":
            print(
                f"[rekep-core] stage{self._stage} subgoal="
                f"{np.round(np.asarray(best[1], dtype=float)[:3], 4).tolist()} "
                f"violation={best[0]:.4f} tries={attempt + 1}",
                flush=True,
            )
        return best[1], best[2]

    # ----------------------------------------------------------------- step
    def step(self, world_state: dict[str, Any]) -> dict[str, Any]:
        """推进状态机，至多产出一个动作意图。

        world_state: {
          ee_pose: (7,) 宿主四元数顺序（默认 xyzw，见 quat_convention）; arm_q: (n,);
          keypoints: (K,3) 米; sdf_voxels: ndarray|None; collision_points: ndarray|None;
          is_grasping: bool|None
        }
        """
        if self._finished or self._plan is None:
            return {"type": "done"}

        # 阶段级步数预算：不设的话前一两个阶段会把 900 步吃光，
        # 后面的工具永远轮不到（实测只完成 2/4 件）。
        self._stage_frames += 1
        if self.config.stage_frame_budget and self._stage_frames > self.config.stage_frame_budget:
            self._phases.append({"phase": f"stage{self._stage}_budget_exceeded"})
            print(
                f"[rekep-core] 阶段 {self._stage} 超出 {self.config.stage_frame_budget} 帧预算，强制推进",
                flush=True,
            )
            self._advance_stage()
            return self.step(world_state)

        obstacles = self._obstacles(world_state)
        kps = np.asarray(world_state.get("keypoints", np.zeros((0, 3))), dtype=float)
        floor_z = float(kps[:, 2].min()) - 0.02 if kps.size else None

        # 1) 队列里还有插值动作：逐个下发（gripper null）
        #
        # **到位再推进**：早期做法是每帧弹出一个新 waypoint，但手臂是限速跟随的，
        # 实测命令与实际差可达 26 cm（不是固定工具偏移，是滞后）。这里改成"保持
        # 当前 waypoint，直到末端接近它（或等满 max_hold 帧）再弹出下一个"。
        while self._action_queue:
            head = self._action_queue[0]
            safe = self._guard(head, obstacles, floor_z)
            if safe is None:
                self._note_guard_drop(head)
                self._action_queue.pop(0)
                continue
            # 注意：`ee_pose` 的赋值在本函数更后面，这里必须直接从 world_state 取
            ee_now = np.asarray(world_state.get("ee_pose", np.zeros(7)), dtype=float)[:3]
            distance = float(
                np.linalg.norm(ee_now - np.asarray(safe[:3], dtype=float))
            )
            if distance > self.config.waypoint_tol_m and \
                    self._waypoint_hold < self.config.waypoint_max_hold:
                self._waypoint_hold += 1
            else:
                self._action_queue.pop(0)
                self._waypoint_hold = 0
            self._last_cmd = [float(v) for v in safe[:3]]
            self._last_pose7 = [float(v) for v in safe[:7]]
            return {"type": "cartesian", "pose7": safe[:7].tolist(),
                    "gripper": self._gripper_of(safe[7])}

        plan = self._plan
        stage = self._stage
        num_stages = int(plan["num_stages"])
        grasp_kps = list(plan["grasp_keypoints"])
        release_kps = list(plan["release_keypoints"])
        cfg = self.config
        ee_pose = pose_to_solver_convention(world_state["ee_pose"], self.quat_convention)
        keypoints = np.asarray(world_state["keypoints"], dtype=float)
        solver_keypoints = np.vstack([ee_pose[:3], keypoints])
        arm_q = np.asarray(world_state["arm_q"], dtype=float)
        if (
            not self._reset_q_explicit
            and arm_q.size
            and arm_q.size != self._reset_q.size
        ):
            self._reset_q = np.zeros_like(arm_q)
            self._build_solvers(self._reset_q, self._bounds_min, self._bounds_max)
            self._first_iter = True
        sdf = world_state.get("sdf_voxels")
        collision = world_state.get("collision_points")
        if sdf is None:
            # Diagnostic profile without collision geometry; negative values are free space in the reference solver.
            sdf = np.full((8, 8, 8), -1.0, dtype=float)
        if collision is None or len(collision) == 0:
            collision = ee_pose[:3].reshape(1, 3)

        # 2) 回退检查：上一 stage 的 path 约束被破坏 → 退一 stage
        if stage > 1:
            grasped = {int(grasp_kps[j - 1]) for j in range(1, stage)
                       if grasp_kps[j - 1] != -1}
            text = plan["stages"][stage - 1]["path_constraints"]
            pat_fns = load_functions(text, grasped_keypoints=grasped) if text.strip() else []
            violated = any(
                float(fn(ee_pose[:3], keypoints)) > cfg.constraint_tolerance for fn in pat_fns
            ) if pat_fns else False
            if violated:
                self._stage = max(1, stage - 1)
                self._first_iter = True
                self._stage_planned = False
                self._action_queue = []
                self._phases.append({"phase": f"backtrack_to_stage_{self._stage}"})
                return {"type": "waiting"}

        if self._stage_planned:
            if grasp_kps[stage - 1] != -1:
                # 先等手臂真正到位再闭合（见 __init__ 里的说明）
                if self._needs_settle(ee_pose):
                    return {"type": "cartesian", "pose7": self._last_pose7,
                            "gripper": "hold"}
                self._log_close_state(stage)
                self._settle_frames = 0
                return {"type": "close_gripper"}
            if release_kps[stage - 1] != -1:
                # 释放前同样要到位：queue 排空不等于手臂已停在 subgoal
                # （waypoint 保持有上限帧数），早放会差 1.5 cm 以上。
                if self._needs_settle(ee_pose):
                    return {"type": "cartesian", "pose7": self._last_pose7,
                            "gripper": "hold"}
                return {"type": "open_gripper"}
            # 抬升等非抓非放的收尾阶段也要等到位，否则会在还差 1.5 cm 时结束
            if self._needs_settle(ee_pose):
                return {"type": "cartesian", "pose7": self._last_pose7,
                        "gripper": "hold"}
            # 统一走 _advance_stage：它负责 LOOP_PLAN（循环推动）与结束判定
            self._advance_stage()
            if self._finished:
                return {"type": "done"}
            return {"type": "waiting"}
            return self.step(world_state)

        # 3) 求解当前 stage 的 subgoal + path
        is_grasp = grasp_kps[stage - 1] != -1
        is_release = release_kps[stage - 1] != -1
        grasped = {int(grasp_kps[j - 1]) for j in range(1, stage)
                   if grasp_kps[j - 1] != -1}
        sub_text = plan["stages"][stage - 1]["subgoal_constraints"]
        path_text = plan["stages"][stage - 1]["path_constraints"]
        sub_fns = load_functions(sub_text, grasped_keypoints=grasped) if sub_text.strip() else []
        pat_fns = load_functions(path_text, grasped_keypoints=grasped) if path_text.strip() else []
        movable_mask = np.zeros(len(keypoints) + 1, dtype=bool)
        movable_mask[0] = True
        # 抓着的物体的关键点在优化中视为可动（参考实现按 env.is_grasping 更新；
        # 协议层通过 world_state.movable_keypoints 提供）
        mk = world_state.get("movable_keypoints")
        if mk is not None:
            for i in np.asarray(mk, dtype=int):
                if 0 < i < len(movable_mask):
                    movable_mask[i] = True

        try:
            subgoal, _dbg1 = self._solve_subgoal(
                ee_pose, solver_keypoints, movable_mask, sub_fns, pat_fns,
                sdf, collision, is_grasp, arm_q,
            )
            subgoal_pose = np.asarray(subgoal, dtype=float)
            self._subgoal_pos = [float(v) for v in subgoal_pose[:3]]
            # 姿态策略见 ExecutorConfig.orientation_mode 的注释。
            mode = self.config.orientation_mode
            use_solver_orientation = (
                mode == "solver"
                or (mode == "grasp_solver" and is_grasp)
            )
            if mode == "downward":
                subgoal_pose = np.concatenate(
                    [
                        subgoal_pose[:3],
                        project_downward_orientation(subgoal_pose[3:7]),
                    ]
                )
            elif not use_solver_orientation:
                subgoal_pose = np.concatenate(
                    [subgoal_pose[:3], np.asarray(ee_pose[3:7], dtype=float)]
                )
            if is_grasp:
                homo = self._T.convert_pose_quat2mat(subgoal_pose)
                subgoal_pose = subgoal_pose.copy()
                subgoal_pose[:3] += homo[:3, :3] @ np.array([-cfg.grasp_depth / 2.0, 0.0, 0.0])
            use_solver_path = self._path_constraints_informative(
                pat_fns, ee_pose, subgoal_pose, keypoints
            )
            if use_solver_path:
                path, _dbg2 = self._path_solver.solve(
                    ee_pose, subgoal_pose, solver_keypoints, movable_mask, pat_fns,
                    sdf, collision, arm_q, from_scratch=self._first_iter,
                )
                use_solver_path = self._path_is_sane(
                    path, _dbg2, ee_pose, subgoal_pose
                )
            if not use_solver_path:
                # 没有真实 path 约束：确定性的"抬起—平移—落下"。分段线性，
                # 不能用样条：直角拐点会让三次样条过冲十几厘米。
                path = self._transfer_path(ee_pose, subgoal_pose)
            self._action_queue = [
                pose_to_host_convention(act, self.quat_convention)
                for act in self._densify(
                    ee_pose, path, linear=not use_solver_path
                )
            ]
            if os.environ.get("REKEP_DEBUG_PATH") == "1":
                queue = np.asarray(self._action_queue, dtype=float)
                print(
                    f"[rekep-core] stage{stage} ee={np.round(ee_pose[:3], 3).tolist()} "
                    f"subgoal={np.round(subgoal_pose[:3], 3).tolist()} "
                    f"path={np.round(np.asarray(path, dtype=float)[:, :3], 3).tolist()} "
                    f"queue={queue.shape[0]} first={np.round(queue[0, :3], 3).tolist()} "
                    f"last={np.round(queue[-1, :3], 3).tolist()}",
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001 求解失败不应打死节点
            self._finished = True
            # 打印堆栈：`repr(exc)` 只给一行（如 "Error on input data"），
            # 排查时看不出是哪个求解器、哪一行抛的。
            traceback.print_exc()
            self._phases.append(
                {
                    "phase": f"stage{stage}_solve_failed",
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            return {"type": "failed", "error": repr(exc)}
        self._first_iter = False
        self._stage_planned = True
        while self._action_queue:
            act = self._action_queue.pop(0)
            safe = self._guard(act, obstacles, floor_z)
            if safe is None:
                self._note_guard_drop(act)
                continue
            self._last_cmd = [float(v) for v in safe[:3]]
            self._last_pose7 = [float(v) for v in safe[:7]]
            return {"type": "cartesian", "pose7": safe[:7].tolist(),
                    "gripper": self._gripper_of(safe[7])}

        # 4) stage 收尾：抓 / 放 / 推进
        if is_grasp:
            self._log_close_state(stage)
            return {"type": "close_gripper"}
        if is_release:
            return {"type": "open_gripper"}
        if stage >= num_stages:
            self._finished = True
            return {"type": "done"}
        self._stage = stage + 1
        self._first_iter = True
        return {"type": "waiting"}

    # ------------------------------------------------------------- helpers
    def _needs_settle(self, ee_pose: np.ndarray) -> bool:
        """末端还没走到 subgoal 时，保持最后目标再等一帧。

        抓取阶段给更长的收敛时间：实测闭合瞬间末端离物体 4.9 cm（第一次）——
        15 帧不够，手臂还在往下走就闭合了，物体只能被推走。
        """
        if self._last_pose7 is None or self._subgoal_pos is None:
            return False
        plan = self._plan or {}
        grasp_keypoints = list(plan.get("grasp_keypoints") or [])
        stage_index = max(0, self._stage - 1)
        is_grasp_stage = (
            bool(grasp_keypoints)
            and stage_index < len(grasp_keypoints)
            and int(grasp_keypoints[stage_index]) != -1
        )
        settle_max = self.config.grasp_settle_max if is_grasp_stage else self._settle_max
        if self._settle_frames >= settle_max:
            return False
        dist = float(
            np.linalg.norm(
                np.asarray(ee_pose[:3], dtype=float) - np.asarray(self._subgoal_pos, dtype=float)
            )
        )
        if dist <= self._settle_tol:
            return False
        self._settle_frames += 1
        if self._settle_frames % 5 == 1:
            print(
                f"[rekep-core] settle wait {self._settle_frames}/{settle_max} "
                f"dist={dist:.3f} m grasp={is_grasp_stage}",
                flush=True,
            )
        return True

    def _note_guard_drop(self, act: np.ndarray) -> None:
        """记录被 ``_guard`` 丢掉的动作（诊断用，最多留 20 条）。"""
        self._guard_drops += 1
        if len(self._guard_drop_samples) < 20:
            self._guard_drop_samples.append([float(v) for v in np.asarray(act)[:3]])

    def _log_close_state(self, stage: int) -> None:
        """闭合前打印 subgoal / 最后下发目标 —— 定位"末端为什么没到物体"。"""
        try:
            sub = self._subgoal_pos
            last = self._last_cmd
            dist = None
            if sub is not None and last is not None:
                dist = float(np.linalg.norm(np.asarray(sub) - np.asarray(last)))
            print(
                f"[rekep-core] close stage={stage} subgoal={sub} last_cmd={last} "
                f"cmd_to_subgoal={dist if dist is None else round(dist, 3)} "
                f"guard_drops={self._guard_drops}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[rekep-core] close-state-failed {type(exc).__name__}: {exc}", flush=True)

    @staticmethod
    def _gripper_of(v: float) -> str:
        if v > 0:
            return "close"
        if v < 0:
            return "open"
        return "hold"

    # ------------------------------------------------------- safety guards
    def _obstacles(self, world_state: dict[str, Any]) -> np.ndarray:
        raw = world_state.get("obstacles")
        if raw is None:
            return np.zeros((0, 3), dtype=float)
        arr = np.asarray(raw, dtype=float).reshape(-1, 3)
        plan = self._plan or {}
        grasp = list(plan.get("grasp_keypoints") or [])
        stage = self._stage
        if 0 < stage <= len(grasp) and int(grasp[stage - 1]) != -1:
            kps = np.asarray(world_state.get("keypoints", np.zeros((0, 3))), dtype=float)
            idx = int(grasp[stage - 1])
            if 0 <= idx < len(kps):
                # 当前要抓的目标不算障碍，否则永远无法靠近
                arr = arr[np.linalg.norm(arr - kps[idx], axis=1) > 0.05]
        return arr

    def _guard(self, act: np.ndarray, obstacles: np.ndarray,
               floor_z: float | None) -> np.ndarray | None:
        """动作安全护栏：有限值、离地高度、避障半径。不合格返回 None 表示跳过。"""
        a = np.asarray(act, dtype=float).copy()
        if not np.all(np.isfinite(a)):
            return None
        if floor_z is not None:
            a[2] = max(float(a[2]), float(floor_z))
        if obstacles is not None and len(obstacles):
            if float(np.linalg.norm(obstacles - a[:3], axis=1).min()) < self.config.obstacle_radius:
                return None
        return a

    def _densify(
        self, ee_pose: np.ndarray, path_quat: np.ndarray, *, linear: bool = False
    ) -> list[np.ndarray]:
        """路径样条加密（参考 _process_path；gripper 位为 null=0）。

        ``scipy.splprep(k=3)`` **至少需要 4 个控制点**，重复点也会让它抛
        ``ValueError: Error on input data``。路径求解器在"起点≈终点"（例如
        已经到达抓取位姿）时会返回极短的路径，这里必须兜底，否则整个 episode
        在 stage1 就失败（实测：模板与 VLM 计划都栽在这一步）。

        ``linear=True`` 走分段线性：默认搬运路径（抬起—平移—落下）有 90° 拐角，
        三次样条会在拐角处过冲十几厘米。
        """
        cfg = self.config
        full = np.concatenate([ee_pose.reshape(1, -1), path_quat], axis=0)
        full = dedupe_points(full)
        if linear:
            dense = linear_interpolate_poses(full, self._target_steps(full))
        elif self._interpolate is not None:
            dense = np.asarray(self._interpolate(full, self._target_steps(full)), dtype=float)
        else:
            from .perception import _ensure_refimpl

            _ensure_refimpl()
            import utils as ref_utils

            num_steps = ref_utils.get_linear_interpolation_steps(
                full[0], full[-1],
                cfg.interpolate_pos_step_size, cfg.interpolate_rot_step_size,
            )
            target = max(int(num_steps), 2)
            if full.shape[0] < 4:
                dense = linear_interpolate_poses(full, target)
            else:
                try:
                    dense = ref_utils.spline_interpolate_poses(full, target)
                except ValueError:
                    # 样条仍然拒绝（例如极端曲率）→ 线性兜底，别让整集失败
                    dense = linear_interpolate_poses(full, target)
        actions = np.zeros((dense.shape[0], 8))
        actions[:, :7] = dense
        actions[:, 7] = 0.0  # null gripper
        # **抽稀**：参考实现按厘米级插值，waypoint 很密；配合"到位再推进"时
        # 每段要几百帧，900 步的预算跑不完 4 次抓放。抽稀后动作更"大步"，
        # 帧数按比例下降（末点必须保留）。
        if self.config.waypoint_stride > 1 and actions.shape[0] > 2:
            keep = list(range(0, actions.shape[0], self.config.waypoint_stride))
            if keep[-1] != actions.shape[0] - 1:
                keep.append(actions.shape[0] - 1)
            actions = actions[keep]
        return [a for a in actions]

    def _target_steps(self, full: np.ndarray) -> int:
        delta = np.linalg.norm(np.asarray(full[-1], dtype=float) - np.asarray(full[0], dtype=float))
        steps = int(np.ceil(delta / max(self.config.interpolate_pos_step_size, 1e-6)))
        return max(steps, 2)

    def _advance_stage(self) -> None:
        """强制推进到下一阶段（供步数预算用尽时使用）。"""
        plan = self._plan or {}
        self._action_queue = []
        self._waypoint_hold = 0
        self._settle_frames = 0
        self._stage_frames = 0
        if self._stage >= int(plan.get("num_stages", 1)):
            if self.config.loop_plan and (not self.config.max_loops or self._loops_done < self.config.max_loops):
                self._loops_done += 1
                print(
                    f"[rekep-core] 计划循环：第 {self._loops_done} 轮重新从阶段 1 开始",
                    flush=True,
                )
                self._stage = 1
                self._first_iter = True
                self._stage_planned = False
                return
            self._finished = True
            return
        self._stage += 1
        self._first_iter = True
        self._stage_planned = False

    def on_grasp_result(self, ok: bool) -> dict[str, Any]:
        """协议层执行完 close_gripper 后回告结果。"""
        plan = self._plan
        self._phases.append({"phase": f"stage{self._stage}_grasp", "ok": bool(ok)})
        if not ok:
            self._finished = True
            return {"type": "done"}
        self._advance_stage()
        if self._finished:
            return {"type": "done"}
        return {"type": "waiting"}

    def on_release_done(self) -> dict[str, Any]:
        plan = self._plan
        self._phases.append({"phase": f"stage{self._stage}_release", "ok": True})
        if self._stage >= int(plan["num_stages"]):
            self._finished = True
            return {"type": "done"}
        self._stage += 1
        self._first_iter = True
        self._stage_planned = False
        return {"type": "waiting"}
