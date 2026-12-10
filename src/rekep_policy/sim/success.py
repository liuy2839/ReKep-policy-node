"""独立运行时的任务成功判定。

策略本身只负责按约束把物体搬到目标位姿；是否“做成”由宿主判定。仿真运行器用
计划里的 ``success`` 规格（模板规划器会给出）或回退到“抓取物体发生位移”。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def infer_success_spec(plan: dict[str, Any]) -> dict[str, Any] | None:
    """计划没带 success 规格时，用抓/放关键点推断一个最小目标。"""
    spec = plan.get("success")
    if spec:
        return dict(spec)
    keypoints = plan.get("keypoints") or []
    grasp = list(plan.get("grasp_keypoints") or [])
    release = list(plan.get("release_keypoints") or [])
    goal = next((int(i) for i in reversed(release) if int(i) != -1), None)
    if goal is None:
        goal = next((int(i) for i in grasp if int(i) != -1), None)
    if goal is None or not (0 <= goal < len(keypoints)):
        return None
    name = keypoints[goal].get("object")
    if not name:
        return None
    return {"object": name, "mode": "moved", "min_delta_m": 0.03}


def evaluate_success(
    env,
    spec: dict[str, Any] | None,
    initial_positions: dict[str, list[float]],
) -> dict[str, Any]:
    if not spec:
        return {"ok": None, "reason": "no success spec"}
    mode = str(spec.get("mode", "in_region"))
    name = str(spec["object"])
    gid = env.geom_id_for_display(name)
    if gid < 0:
        return {"ok": False, "reason": f"unknown object {name!r}", "mode": mode}
    pos = np.asarray(env.data.geom_xpos[gid], dtype=float).copy()
    tol = float(spec.get("tol", 0.05))

    if mode == "moved":
        start = np.asarray(initial_positions.get(name, pos.tolist()), dtype=float)
        delta = float(np.linalg.norm(pos - start))
        return {
            "ok": bool(delta >= float(spec.get("min_delta_m", 0.03))),
            "mode": mode,
            "object": name,
            "delta_m": round(delta, 4),
        }

    if mode == "lift":
        start = np.asarray(initial_positions.get(name, pos.tolist()), dtype=float)
        delta_z = float(pos[2] - start[2])
        return {
            "ok": bool(delta_z >= float(spec.get("min_delta_m", 0.10))),
            "mode": mode,
            "object": name,
            "delta_z": round(delta_z, 4),
        }

    if mode == "in_region":
        rid = env.geom_id_for_display(str(spec["target_region"]))
        if rid < 0:
            return {"ok": False, "reason": "unknown region", "mode": mode}
        rpos = np.asarray(env.data.geom_xpos[rid], dtype=float)
        rsize = np.asarray(env.model.geom_size[rid], dtype=float)
        osize = np.asarray(env.model.geom_size[gid], dtype=float)
        dx, dy = abs(pos[0] - rpos[0]), abs(pos[1] - rpos[1])
        dz = pos[2] - (rpos[2] + rsize[2])
        # 允许“物体footprint 与区域footprint 相交”，而不是 region 半宽 + tol
        # 相加（旧口径会把中心在区域外 6 cm 也算成功）。
        limit_x = max(float(rsize[0] + osize[0]), tol)
        limit_y = max(float(rsize[1] + osize[1]), tol)
        ok = dx <= limit_x and dy <= limit_y and dz <= 0.05 + tol
        return {
            "ok": bool(ok),
            "mode": mode,
            "object": name,
            "region": spec["target_region"],
            "dx": round(float(dx), 4),
            "dy": round(float(dy), 4),
            "dz": round(float(dz), 4),
            "limit": [round(float(limit_x), 4), round(float(limit_y), 4)],
        }

    if mode == "on_top":
        tid = env.geom_id_for_display(str(spec["target_object"]))
        if tid < 0:
            return {"ok": False, "reason": "unknown target object", "mode": mode}
        tpos = np.asarray(env.data.geom_xpos[tid], dtype=float)
        tsize = np.asarray(env.model.geom_size[tid], dtype=float)
        osize = np.asarray(env.model.geom_size[gid], dtype=float)
        dx, dy = abs(pos[0] - tpos[0]), abs(pos[1] - tpos[1])
        top = tpos[2] + tsize[2]
        # 支撑物顶面 + 上层物体的半高；不能只用 top±tol，否则放在旁边桌面上
        # （中心高度与 top 只差 2–3 cm）也会被误判为叠成功。
        expected_z = top + osize[2]
        z_ok = abs(pos[2] - expected_z) <= max(tol, 0.02)
        limit_x = max(float(tsize[0] + osize[0]), tol)
        limit_y = max(float(tsize[1] + osize[1]), tol)
        ok = dx <= limit_x and dy <= limit_y and z_ok
        return {
            "ok": bool(ok),
            "mode": mode,
            "object": name,
            "target_object": spec["target_object"],
            "dx": round(float(dx), 4),
            "dy": round(float(dy), 4),
            "z": round(float(pos[2]), 4),
            "top": round(float(top), 4),
            "expected_z": round(float(expected_z), 4),
            "limit": [round(float(limit_x), 4), round(float(limit_y), 4)],
        }

    if mode == "upright":
        rot = np.asarray(env.data.geom_xmat[gid], dtype=float).reshape(3, 3)
        axis = rot[:, 2]
        cos = float(np.clip(axis @ np.array([0.0, 0.0, 1.0]), -1.0, 1.0))
        angle = math.degrees(math.acos(cos))
        result: dict[str, Any] = {
            "ok": bool(angle <= float(spec.get("tol_deg", 15.0))),
            "mode": mode,
            "object": name,
            "angle_deg": round(angle, 2),
        }
        if spec.get("target_region"):
            region = evaluate_success(
                env,
                {
                    "object": name,
                    "target_region": spec["target_region"],
                    "mode": "in_region",
                    "tol": tol,
                },
                initial_positions,
            )
            result["in_region"] = region
            result["ok"] = bool(result["ok"] and region.get("ok"))
        return result

    return {"ok": False, "reason": f"unknown success mode {mode!r}"}
