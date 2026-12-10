"""宿主观测 → ReKep 感知快照与逐帧世界状态。

两种后端：

- ``SceneObjectPerception``：使用观测里的 ``scene_objects``（物体名/类型/世界系
  位姿）构建物体中心关键点。不需要深度与分割，跟踪成本低，适合仿真真值或
  上游已提供物体位姿的宿主。
- ``DepthDinoPerception``：RGB + depth + camera_info → 反投影 + 前景连通域 +
  DINOv2 关键点（需要 torch 与本地 DINOv2 权重）。

约定：位置单位米、world 系；``ee_pose`` 四元数默认 **xyzw**（可通过 profile
的 ee_pose_prefix 读取到的分量原样透传）。
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from typing import Any

import numpy as np

# overlay 图的落地目录（进程内固定，便于排查；`REKEP_ARTIFACT_DIR` 可覆盖）
_OVERLAY_DIR: str | None = None


# 容器/目标区语义（layout_manager 的 geometry 里也混有桌子等静态体）。
# 2026-12-02 补：basket/slot/tray/rack —— 少了它们 classify_objects（3 个 basket）
# 和 insert_tubes（test_tube_slot）明明有容器却被当成静态体。
REGION_KEYWORDS: tuple[str, ...] = (
    "dustbin", "bin", "zone", "region", "container", "box", "holder",
    "vase", "cup", "basket", "slot", "tray", "rack",
)


def solver_mask_indices_for_objects(
    snapshot: dict[str, Any], object_names: set[str] | tuple[str, ...]
) -> list[int]:
    """把“手里物体”的名字翻译成求解器 ``keypoint_movable_mask`` 的下标。

    求解器的关键点数组是 ``[end_effector, *scene_keypoints]``，mask[0] 是末端；
    场景关键点 k 对应 mask[k + 1]。差一位会让被抓住的物体在优化里仍是静止点。
    """
    names = set(object_names)
    return [
        int(k["index"]) + 1
        for k in snapshot.get("keypoints", [])
        if k.get("object") in names
    ]


def _overlay_dir() -> str:
    """优先用 ``REKEP_ARTIFACT_DIR``（每次读，便于测试/切换）；否则进程内临时目录。"""
    configured = os.environ.get("REKEP_ARTIFACT_DIR")
    if configured:
        os.makedirs(configured, exist_ok=True)
        return configured
    global _OVERLAY_DIR
    if _OVERLAY_DIR is None:
        _OVERLAY_DIR = tempfile.mkdtemp(prefix="rekep-overlay-")
    return _OVERLAY_DIR


def render_overlay(rgb: np.ndarray, keypoints: list[dict[str, Any]]) -> str | None:
    """把关键点编号画到 RGB 上，返回 PNG 路径（VLM 规划的 ``overlay_path``）。

    ``scene_objects`` 感知下 ``pixel_uv`` 常为 ``-1``（位姿来自真值而非分割像素），
    这时只画左侧图例，不画点。**纯文本 VLM 不依赖图像内容**（图会被剥掉），
    但视觉模型需要这些标注，所以有坐标时一定要画。
    """
    if rgb is None:
        return None
    try:
        import cv2
    except Exception:  # noqa: BLE001 - 没装 opencv 就不做 overlay
        return None

    img = np.ascontiguousarray(np.asarray(rgb)[..., ::-1]).copy()  # RGB -> BGR
    drawn = 0
    for kp in keypoints:
        uv = kp.get("pixel_uv") or [-1, -1]
        u, v = int(uv[0]), int(uv[1])
        if u >= 0 and v >= 0:
            cv2.circle(img, (u, v), 6, (0, 255, 0), 2)
            cv2.putText(
                img, str(kp.get("index")), (u + 8, v - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
            )
            drawn += 1
    y = 24
    for kp in keypoints:
        label = f"{kp.get('index')}: {kp.get('object', '?')}"
        cv2.putText(img, label, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        y += 22

    path = os.path.join(_overlay_dir(), f"overlay_{uuid.uuid4().hex[:8]}.png")
    # 不用 cv2.imwrite：它在 Windows 上对含非 ASCII 的路径会静默失败
    ok, encoded = cv2.imencode(".png", img)
    if not ok:
        return None
    with open(path, "wb") as handle:
        handle.write(encoded.tobytes())
    return path


def _quat_wxyz_to_xyzw(q: list[float] | np.ndarray) -> list[float]:
    w, x, y, z = (float(v) for v in q[:4])
    return [x, y, z, w]


def _quat_xyzw_to_wxyz(q: np.ndarray) -> list[float]:
    x, y, z, w = (float(v) for v in q[:4])
    return [w, x, y, z]


class SceneObjectPerception:
    """基于 scene_objects 的感知适配（方案 B）。"""

    def __init__(
        self,
        *,
        movable_types: tuple[str, ...] = ("rigid",),
        region_types: tuple[str, ...] = ("geometry", "articulation"),
        ee_pose_prefix: str = "ee_pose",
        arm_prefix: str = "arm_joint_state",
    ) -> None:
        self.movable_types = movable_types
        self.region_types = region_types
        self.ee_pose_prefix = ee_pose_prefix
        self.arm_prefix = arm_prefix

    # 容器/目标区语义（向后兼容的别名；模块级才是唯一来源）
    REGION_KEYWORDS = REGION_KEYWORDS

    def _is_region(self, o: dict[str, Any]) -> bool:
        if o.get("type") not in self.region_types:
            return False
        name = str(o.get("name", "")).lower()
        return any(k in name for k in self.REGION_KEYWORDS)

    # ------------------------------------------------------------ snapshot
    def keypoints(self, obs: dict[str, Any]) -> dict[str, Any]:
        objects = obs.get("scene_objects") or []
        if not objects:
            raise PerceptionUnavailable("scene_objects 为空：观测未提供场景物体")
        movables = [o for o in objects if o.get("type") in self.movable_types]
        regions = [o for o in objects if self._is_region(o)]
        keypoints: list[dict[str, Any]] = []
        for o in movables + regions:
            keypoints.append(
                {
                    "index": len(keypoints),
                    "position_m": [float(v) for v in o["position"][:3]],
                    "pixel_uv": [-1, -1],
                    "object": o["name"],
                    "kind": "center",
                }
            )
        objects_meta = [
            {
                "name": o["name"],
                "movable": o.get("type") in self.movable_types,
                "region": self._is_region(o),
                "position_m": [float(v) for v in o["position"][:3]],
                "quat_xyzw": _quat_wxyz_to_xyzw(o.get("quat_wxyz", [1, 0, 0, 0])),
            }
            for o in movables + regions
        ]
        payload = [
            {"name": o["name"], "p": [round(float(v), 4) for v in o["position"][:3]]}
            for o in movables + regions
        ]
        observation_id = "sha256:" + hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        # VLM 规划要的 overlay：真实 RGB + 关键点图例（scene_objects 路径没有像素坐标，
        # 所以只画图例；视觉模型仍能靠图像内容 + 图例把物体名对上画面）。
        images = obs.get("images") or {}
        rgb = images.get("image/head")
        if rgb is None and images:
            rgb = next(iter(images.values()))
        return {
            "schema_version": "rekep_policy.scene_objects.v1",
            "observation_id": observation_id,
            "keypoints": keypoints,
            "objects": objects_meta,
            "overlay_path": render_overlay(rgb, keypoints),
        }

    # --------------------------------------------------------- world state
    def world_state(self, obs: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, Any]:
        live = {
            o["name"]: np.asarray(o["position"][:3], dtype=float)
            for o in (obs.get("scene_objects") or [])
        }
        keypoints = np.asarray(
            [live.get(k["object"], np.asarray(k["position_m"], dtype=float))
             for k in snapshot["keypoints"]],
            dtype=float,
        )
        ee_pose = self._read_ee_pose(obs)
        arm_q = self._read_arm_q(obs)
        return {"ee_pose": ee_pose, "arm_q": arm_q, "keypoints": keypoints}

    def _read_ee_pose(self, obs: dict[str, Any]) -> np.ndarray:
        by_name = dict(zip(obs.get("state_names", []), obs.get("state", []), strict=False))
        vals = [by_name.get(f"{self.ee_pose_prefix}.{i}") for i in range(7)]
        if any(v is None for v in vals):
            raise PerceptionUnavailable(
                f"观测缺少 {self.ee_pose_prefix}.0..6（末端位姿）"
            )
        pose_wxyz = np.asarray([float(v) for v in vals], dtype=float)
        # 坐标系体检（IK 探针实测）：官方 IK 对"原样的观测四元数" 6/6 Success，
        # 对转换后的那份 Fail。所以这里**不再转 xyzw**——读进来是什么就原样用，
        # 下游 core._to_action 也不再转，保证"观测 → 动作"是恒等映射。
        return pose_wxyz

    def _read_arm_q(self, obs: dict[str, Any]) -> np.ndarray:
        by_name = dict(zip(obs.get("state_names", []), obs.get("state", []), strict=False))
        vals: list[float] = []
        i = 0
        while True:
            v = by_name.get(f"{self.arm_prefix}.{i}")
            if v is None:
                break
            vals.append(float(v))
            i += 1
        if not vals:
            raise PerceptionUnavailable(f"观测缺少 {self.arm_prefix}.0.. （臂关节）")
        return np.asarray(vals, dtype=float)


class PerceptionUnavailable(RuntimeError):
    """本帧观测不足以做感知（runtime 视为可重试）。"""


class DepthDinoPerception:
    """真实视觉感知：深度反投影 → 前景连通域伪分割 → DINOv2 关键点。

    观测若没有实例分割，这里用深度在相机系反投影成点云，再按
    工作空间高度阈值取前景、连通域标号作为伪分割标签；DINOv2 在每块前景上
    聚类出关键点。区域（如垃圾桶）用 scene_objects 的命名真值合并进来，
    保证规划器能按名字引用。
    逐帧跟踪不重跑 DINOv2：按伪分割标号把快照关键点吸附到最新连通域质心。
    """

    def __init__(
        self,
        *,
        image_topic: str = "image/head",
        depth_topic: str = "depth/head",
        depth_min: float = 0.15,
        depth_max: float = 2.5,
        table_z_margin: float = 0.03,
        max_objects: int = 6,
        min_area_px: int = 400,
        ee_pose_prefix: str = "ee_pose",
        arm_prefix: str = "arm_joint_state",
        proposer_config: dict | None = None,
        seed: int = 0,
        log: Any = None,
    ) -> None:
        self.image_topic = image_topic
        self.depth_topic = depth_topic
        self.depth_min = depth_min
        self.depth_max = depth_max
        self.table_z_margin = table_z_margin
        self.max_objects = max_objects
        self.min_area_px = min_area_px
        self.ee_pose_prefix = ee_pose_prefix
        self.arm_prefix = arm_prefix
        self.proposer_config = dict(proposer_config or {})
        self.seed = seed
        self._labels: dict[int, str] = {}
        self._convention: str | None = None
        self._movable_anchors: list[np.ndarray] = []
        self._log = log or print

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _backproject(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
        H, W = depth.shape
        v, u = np.mgrid[0:H, 0:W]
        z = depth
        x = (u - K[0, 2]) * z / K[0, 0]
        y = (v - K[1, 2]) * z / K[1, 1]
        return np.stack([x, y, z], axis=-1)

    @staticmethod
    def _to_world(pts: np.ndarray, E: np.ndarray) -> np.ndarray:
        R = E[:3, :3]
        t = E[:3, 3]
        return pts @ R.T + t

    def _points_world(self, depth: np.ndarray, K: np.ndarray, E: np.ndarray) -> np.ndarray:
        """反投影到世界系。相机光学系带有 y/z 翻转的不确定性：用真值物体
        位置自动挑选（8 个候选：E 或 E⁻¹ × 4 种轴翻转）。"""
        pts_cam = self._backproject(depth, K)
        cands = self._candidate_points(depth, pts_cam, E)
        anchor = self._movable_anchors
        if not self._convention and anchor:
            best = None
            for key, pts in cands.items():
                score = self._match_score(pts, depth, anchor)
                if best is None or score < best[1]:
                    best = (key, score)
            if best is not None:
                self._convention = best[0]
                self._log(f"投影约定自动标定: {best[0]} (score={best[1]:.3f})")
        key = self._convention or "E+"
        return cands.get(key, next(iter(cands.values())))

    def _candidate_points(self, depth, pts_cam, E) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for ename, mat in (("E", E), ("Ei", np.linalg.inv(E))):
            for tag, sy, sz in (
                ("", 1.0, 1.0),
                ("y", -1.0, 1.0),
                ("z", 1.0, -1.0),
                ("yz", -1.0, -1.0),
            ):
                flipped = pts_cam * np.array([1.0, sy, sz])
                out[f"{ename}+{tag}".replace("++", "+")] = self._to_world(flipped, mat)
        return out

    def _match_score(self, pts: np.ndarray, depth: np.ndarray, anchors: list[np.ndarray]) -> float:
        try:
            seg, _ = self._foreground_seg(pts, depth)
        except PerceptionUnavailable:
            return float("inf")
        centroids = []
        for lab in np.unique(seg):
            if lab == 0:
                continue
            mask = seg == lab
            c = np.nanmean(np.where(mask[..., None], pts, np.nan), axis=(0, 1))
            if np.isfinite(c).all():
                centroids.append(c)
        if not centroids:
            return float("inf")
        centroids_arr = np.asarray(centroids)
        return float(np.mean([
            np.min(np.linalg.norm(centroids_arr - a, axis=1)) for a in anchors
        ]))

    def _foreground_seg(self, pts: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from scipy import ndimage

        valid = (
            np.isfinite(depth) & (depth > self.depth_min) & (depth < self.depth_max)
            & np.isfinite(pts).all(axis=-1)
        )
        z = pts[..., 2]
        z_valid = np.where(valid, z, np.nan)
        table = np.nanpercentile(z_valid, 15) if np.isfinite(z_valid).any() else 0.0
        fg = valid & (z > table + self.table_z_margin)
        labels, num = ndimage.label(fg)
        if num == 0:
            raise PerceptionUnavailable("深度前景为空：检查深度范围/工作空间阈值")
        sizes = ndimage.sum(fg, labels, range(1, num + 1))
        order = np.argsort(sizes)[::-1][: self.max_objects]
        keep = {int(i + 1) for i in order if sizes[i] >= self.min_area_px}
        out = np.zeros_like(labels)
        remap = {lab: idx + 1 for idx, lab in enumerate(sorted(keep))}
        for lab, new in remap.items():
            out[labels == lab] = new
        if not remap:
            raise PerceptionUnavailable("前景连通域都小于 min_area_px")
        return out, remap

    def _region_objects(self, obs: dict[str, Any]) -> list[dict[str, Any]]:
        """只把"容器/目标区"类实例当 region。

        上游 layout 常把桌子等静态体也标成 geometry；若不加过滤，
        模板规划会误判为"放到区域"。这里按名字关键词识别容器语义。
        """
        keywords = REGION_KEYWORDS
        out = []
        for o in obs.get("scene_objects") or []:
            if o.get("type") not in ("geometry", "articulation"):
                continue
            name = str(o.get("name", "")).lower()
            if not any(k in name for k in keywords):
                continue
            out.append({
                "name": o["name"],
                "movable": False,
                "region": True,
                "position_m": [float(v) for v in o["position"][:3]],
                "quat_xyzw": _quat_wxyz_to_xyzw(o.get("quat_wxyz", [1, 0, 0, 0])),
            })
        return out

    # ------------------------------------------------------------ snapshot
    def keypoints(self, obs: dict[str, Any]) -> dict[str, Any]:
        from .perception import keypoints_from_observation

        rgb = obs["images"][self.image_topic]
        depth = np.asarray(obs["depths"][self.depth_topic], dtype=np.float32)
        info = (obs.get("camera_info") or {})[self.depth_topic]
        K = np.asarray(info["intrinsics"], dtype=float)
        E = np.asarray(info["extrinsics"], dtype=float)
        self._movable_anchors = [
            np.asarray(o["position"][:3], dtype=float)
            for o in (obs.get("scene_objects") or [])
            if o.get("type") == "rigid"
        ]
        pts = self._points_world(depth, K, E)
        seg, remap = self._foreground_seg(pts, depth)

        # 物体簇命名：object_<n>；区域来自 scene_objects 的命名真值
        labels = sorted(remap.values())
        cluster_objects = []
        for lab in labels:
            mask = seg == lab
            pos = np.nanmean(np.where(mask[..., None], pts, np.nan), axis=(0, 1))
            cluster_objects.append({
                "name": f"object_{lab}",
                "movable": True,
                "region": False,
                "position_m": [float(v) for v in pos],
            })
        regions = self._region_objects(obs)
        objects = [self._merge_quat(o) for o in cluster_objects]
        objects += [self._merge_quat(o) for o in regions]

        region_pts = {tuple(np.round(o["position_m"], 3)) for o in regions}
        bounds_min = [float(pts[..., i][np.isfinite(pts[..., i])].min()) for i in range(3)]
        bounds_max = [float(pts[..., i][np.isfinite(pts[..., i])].max()) for i in range(3)]
        snapshot = keypoints_from_observation(
            rgb, pts, seg,
            bounds_min=bounds_min, bounds_max=bounds_max,
            objects=objects, proposer_config=self.proposer_config or None,
            seed=self.seed,
        )
        snapshot["objects"] = objects
        snapshot["_seg_labels"] = {k["index"]: None for k in snapshot["keypoints"]}
        self._labels = {lab: f"object_{lab}" for lab in labels}
        # 记录每个关键点所属簇（供逐帧吸附）
        lab_by_name = {f"object_{lab}": lab for lab in labels}
        for k in snapshot["keypoints"]:
            k["_cluster"] = lab_by_name.get(k.get("object"))
        # VLM 规划要求快照里有 overlay 图（画上关键点编号 + 图例）
        snapshot["overlay_path"] = render_overlay(rgb, snapshot["keypoints"])
        _ = region_pts
        return snapshot

    @staticmethod
    def _merge_quat(o: dict[str, Any]) -> dict[str, Any]:
        o.setdefault("quat_xyzw", [0.0, 0.0, 0.0, 1.0])
        return o

    # --------------------------------------------------------- world state
    def world_state(self, obs: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, Any]:
        by_name = dict(zip(obs.get("state_names", []), obs.get("state", []), strict=False))
        vals = [by_name.get(f"{self.ee_pose_prefix}.{i}") for i in range(7)]
        if any(v is None for v in vals):
            raise PerceptionUnavailable(f"观测缺少 {self.ee_pose_prefix}.0..6")
        pose_wxyz = np.asarray([float(v) for v in vals], dtype=float)
        # 四元数顺序沿用宿主观测；转换统一由执行器按 quat_convention 处理。
        # 这里若再硬编码一次 wxyz→xyzw，会和 SceneObjectPerception 不一致。
        ee = pose_wxyz
        arm = []
        i = 0
        while True:
            v = by_name.get(f"{self.arm_prefix}.{i}")
            if v is None:
                break
            arm.append(float(v))
            i += 1
        if not arm:
            raise PerceptionUnavailable(f"观测缺少 {self.arm_prefix}.0..")

        keypoints = np.asarray(
            [k["position_m"] for k in snapshot["keypoints"]], dtype=float
        )
        # 逐帧吸附：按簇质心更新（不重跑 DINOv2）
        live_regions = {
            o["name"]: np.asarray(o["position"][:3], dtype=float)
            for o in (obs.get("scene_objects") or [])
        }
        try:
            info = (obs.get("camera_info") or {})[self.depth_topic]
            depth = np.asarray(obs["depths"][self.depth_topic], dtype=np.float32)
            pts = self._points_world(depth, np.asarray(info["intrinsics"], float),
                                     np.asarray(info["extrinsics"], float))
            seg, _ = self._foreground_seg(pts, depth)
            centroids = {}
            for lab in np.unique(seg):
                if lab == 0:
                    continue
                mask = seg == lab
                centroids[int(lab)] = np.nanmean(
                    np.where(mask[..., None], pts, np.nan), axis=(0, 1)
                )
            for idx, k in enumerate(snapshot["keypoints"]):
                lab = k.get("_cluster")
                if lab is not None and int(lab) in centroids and np.isfinite(centroids[int(lab)]).all():
                    keypoints[idx] = centroids[int(lab)]
        except Exception:  # noqa: BLE001 跟踪失败退回快照位置
            pass
        for idx, k in enumerate(snapshot["keypoints"]):
            name = k.get("object")
            if name in live_regions:
                keypoints[idx] = live_regions[name]
        obstacles = np.asarray(list(live_regions.values()) or [], dtype=float).reshape(-1, 3)
        return {"ee_pose": ee, "arm_q": np.asarray(arm, dtype=float),
                "keypoints": keypoints, "obstacles": obstacles}
