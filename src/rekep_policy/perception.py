"""DINOv2 关键点提议（纯函数，不依赖仿真环境）。

输入显式的 ``rgb / points / seg``，输出与计划器约定的关键点快照。DINOv2 通过
本地 repo + 权重加载（``REKEP_DINOV2_REPO`` / ``REKEP_DINOV2_WEIGHTS``），不联网。
参考算法（``keypoint_proposal`` 等）随仓库放在 ``third_party/rekep-ref``，由
``_ensure_refimpl`` 注入 ``sys.path``；也可用 ``REKEP_REF_RUNTIME`` 指向外部副本。
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from typing import Any

import numpy as np


def _ensure_refimpl():
    """把随包参考运行时加进 ``sys.path``（幂等，返回目录）。

    参考运行时使用扁平 import（``from utils import ...``），因此必须把目录本身
    放进 ``sys.path``。查找顺序：``REKEP_REF_RUNTIME`` → 仓库内
    ``third_party/rekep-ref`` → 已安装的同名模块。
    """
    import sys
    from pathlib import Path

    explicit = os.environ.get("REKEP_REF_RUNTIME", "").strip()
    candidates = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(repo_root / "third_party" / "rekep-ref")

    for candidate in candidates:
        if candidate.is_dir():
            path = str(candidate.resolve())
            if path not in sys.path:
                sys.path.insert(0, path)
            return path
    # 可能已由宿主进程注入；交给随后 import 的 ImportError 说明缺什么
    return None


# —— 与 rekep_sim/perception.py 相同的常量与缓存策略 ——
DEFAULT_PROPOSER_CONFIG = {
    "num_candidates_per_mask": 5,
    "min_dist_bt_keypoints": 0.06,
    "max_mask_ratio": 0.5,
    "device": "cpu",
    "seed": 0,
}

_PROPOSER_CACHE: dict[str, Any] = {}
_PROPOSER_LOCK = threading.Lock()


def _patch_kmeans(keypoint_proposal_module: Any) -> None:
    """有界 kmeans（照 rekep_sim/refimpl._patch_kmeans，防 NaN 死循环）。"""
    import kmeans_pytorch

    if getattr(kmeans_pytorch.kmeans, "_rekep_bounded", False):
        return

    def bounded_kmeans(X, num_clusters, distance="euclidean", tol=1e-4,
                       device=None, max_iter=100, **_ignored):
        import numpy as np
        import torch

        device = device or torch.device("cpu")
        pairwise = (kmeans_pytorch.pairwise_distance if distance == "euclidean"
                    else kmeans_pytorch.pairwise_cosine)
        X = X.float().to(device)
        if not torch.isfinite(X).all():
            raise RuntimeError("kmeans input contains non-finite values")
        num_samples = int(X.shape[0])
        k = int(min(num_clusters, num_samples))
        idx = np.random.choice(num_samples, k, replace=False)
        state = X[idx].clone()
        choice = torch.zeros(num_samples, dtype=torch.long, device=device)
        for _ in range(max(1, int(max_iter))):
            dis = pairwise(X, state)
            choice = torch.argmin(dis, dim=1)
            prev = state.clone()
            for cluster in range(k):
                selected = torch.nonzero(choice == cluster).squeeze(1).to(device)
                if selected.numel() == 0:
                    continue
                state[cluster] = X.index_select(0, selected).mean(dim=0)
            center_shift = torch.sum(torch.sqrt(torch.sum((state - prev) ** 2, dim=1)))
            if bool(torch.isfinite(center_shift)) and float(center_shift) ** 2 < tol:
                break
        return choice.cpu(), state.cpu()

    bounded_kmeans._rekep_bounded = True
    keypoint_proposal_module.kmeans = bounded_kmeans


def _local_dinov2(*_a: Any, **_k: Any):
    """torch.hub.load 替身：本地 repo + 权重（REKEP_DINOV2_* 环境变量）。"""
    import torch

    repo = os.environ.get("REKEP_DINOV2_REPO", "").strip()
    weights = os.environ.get("REKEP_DINOV2_WEIGHTS", "").strip()
    model = os.environ.get("REKEP_DINOV2_MODEL", "dinov2_vits14").strip()
    if not repo or not weights:
        raise RuntimeError("REKEP_DINOV2_REPO/WEIGHTS 必须指向本地 DINOv2 源码与权重")
    net = torch.hub.load(repo, model, source="local", pretrained=False)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        state = state.get("model", state.get("state_dict", state))
    cleaned = {
        str(k).removeprefix("module.").removeprefix("backbone."): v for k, v in state.items()
    }
    missing, unexpected = net.load_state_dict(cleaned, strict=False)
    if len(missing) > 32 or len(unexpected) > 32:
        raise RuntimeError(f"checkpoint incompatible: missing={len(missing)}, unexpected={len(unexpected)}")
    return net


def _patch_torch_hub() -> None:
    import torch

    current = torch.hub.load
    if getattr(current, "_rekep_local_patch", False):
        return

    def load(repo_or_dir, model, *args, **kwargs):
        if str(repo_or_dir) in ("facebookresearch/dinov2", "dinov2"):
            return _local_dinov2(repo_or_dir, model, *args, **kwargs)
        return current(repo_or_dir, model, *args, **kwargs)

    load._rekep_local_patch = True  # type: ignore[attr-defined]
    torch.hub.load = load  # type: ignore[assignment]


def _proposer(bounds_min, bounds_max, proposer_config: dict | None, seed: int):
    cfg = dict(DEFAULT_PROPOSER_CONFIG)
    if proposer_config:
        cfg.update(proposer_config)
    # reference _get_features 带 @torch.amp.autocast('cuda')；CPU 输入在 cuda
    # autocast 下会得到 NaN 特征。无 GPU 或未要求 GPU 时强制 cpu + 关闭
    # autocast 的 monkey patch（对 cuda 部署无影响：autocast 本来就是 cuda 的）。
    if cfg.get("device", "cpu") == "cpu":
        import torch

        _orig_autocast = torch.amp.autocast

        def _cpu_safe_autocast(device_type, *a, **k):
            if str(device_type) == "cuda" and not torch.cuda.is_available():
                return _orig_autocast("cpu", enabled=False)
            return _orig_autocast(device_type, *a, **k)

        if not getattr(torch.amp.autocast, "_rekep_cpu_safe", False):
            _cpu_safe_autocast._rekep_cpu_safe = True  # type: ignore[attr-defined]
            torch.amp.autocast = _cpu_safe_autocast  # type: ignore[assignment]
    cfg["bounds_min"] = list(bounds_min)
    cfg["bounds_max"] = list(bounds_max)
    cfg["seed"] = seed
    key = repr(sorted(cfg.items()))
    with _PROPOSER_LOCK:
        cached = _PROPOSER_CACHE.get(key)
        if cached is None:
            _ensure_refimpl()
            _patch_torch_hub()
            import keypoint_proposal  # reference runtime

            _patch_kmeans(keypoint_proposal)
            try:
                import torch

                torch.set_num_threads(int(os.environ.get("REKEP_TORCH_THREADS", "4")))
            except Exception:
                pass
            cached = keypoint_proposal.KeypointProposer(cfg)
            try:
                cached.mean_shift.n_jobs = 1
            except Exception:
                pass
            _PROPOSER_CACHE[key] = cached
    return cached


def keypoints_from_observation(
    rgb: np.ndarray,
    points: np.ndarray,
    seg: np.ndarray,
    *,
    bounds_min,
    bounds_max,
    objects: list[dict[str, Any]] | None = None,
    proposer_config: dict | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """一帧观测 → perception snapshot（与 rekep_sim.perception 输出同构）。

    rgb: HxWx3 uint8；points: HxWx3 float（米，世界系）；seg: HxW int 实例标签。
    objects: 物体元数据 [{name, movable, region, position_m, geom_kind?}]，
    用于 center/axis 关键点；缺省时跳过补充关键点。
    """
    proposer = _proposer(bounds_min, bounds_max, proposer_config, seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    kp, projected, meta = proposer.get_keypoints(rgb, points, seg, return_metadata=True)
    keypoints = []
    pixels = meta["candidate_pixels"]
    for i, p in enumerate(kp):
        keypoints.append({
            "index": i,
            "position_m": [float(x) for x in p],
            "pixel_uv": [int(pixels[i][1]), int(pixels[i][0])],
            "kind": "proposal",
        })
    if objects:
        for o in objects:
            keypoints.append({
                "index": len(keypoints),
                "position_m": [float(x) for x in o["position_m"]],
                "pixel_uv": [-1, -1],
                "object": o["name"],
                "kind": "center",
            })
    rgb_sha = hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
    observation_id = "sha256:" + hashlib.sha256(
        json.dumps({"rgb": rgb_sha, "kps": [k["position_m"] for k in keypoints]},
                   sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "schema_version": "rekep_policy.perception.v1",
        "observation_id": observation_id,
        "rgb_sha256": rgb_sha,
        "bounds_min": list(bounds_min),
        "bounds_max": list(bounds_max),
        "keypoints": keypoints,
        "objects": objects or [],
        "projected": projected,
    }
