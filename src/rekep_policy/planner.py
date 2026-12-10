"""约束生成（模板 / VLM / 缓存回放）+ digest 绑定计划，纯模块。

输入是自然语言指令与感知快照，输出可执行的 ReKep 阶段计划。VLM 路径调用
随包参考实现 ``constraint_generation``；模板路径不需要任何模型，用于离线自检。
VLM 产出的 Python 约束一律经本文件的 AST 白名单沙箱（``load_functions``）执行。
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import time
import uuid
from typing import Any, Callable, Iterable

import numpy as np


# ------------------------------------------------------------------ sandbox
# 与 rekep_sim/sandbox.py 相同的 AST 白名单（安全红线，保持逐条一致）
_FORBIDDEN_NODES: tuple[type[ast.AST], ...] = (
    ast.Import, ast.ImportFrom, ast.If, ast.While, ast.For, ast.AsyncFor,
    ast.With, ast.AsyncWith, ast.AsyncFunctionDef, ast.Lambda, ast.Global,
    ast.Nonlocal, ast.ClassDef, ast.Try, ast.Raise, ast.Assert, ast.Delete,
    ast.Yield, ast.YieldFrom, ast.Await, ast.ListComp, ast.SetComp, ast.DictComp,
    ast.GeneratorExp, ast.NamedExpr, ast.Match,
)
_DISALLOWED_CALL_NAMES = {
    "eval", "exec", "open", "compile", "__import__", "input", "globals",
    "locals", "vars", "getattr", "setattr", "delattr", "memoryview",
    "breakpoint", "help", "exit", "quit", "print",
}
_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs, "min": min, "max": max, "sum": sum, "len": len,
    "float": float, "int": int, "round": round, "bool": bool, "pow": pow,
    "sorted": sorted, "math": math, "True": True, "False": False, "None": None,
}
_GRASP_FN = "get_grasping_cost_by_keypoint_idx"
_ALLOWED_BARE = set(_SAFE_BUILTINS) | {_GRASP_FN, "np"}
_FORBIDDEN_ATTRS = {
    "f_locals", "f_globals", "f_builtins", "func_globals", "gi_frame",
    "cr_frame", "__globals__", "__builtins__",
}


class ConstraintSecurityError(ValueError):
    pass


class ConstraintSyntaxError(ValueError):
    pass


def _reject(node: ast.AST, reason: str) -> None:
    raise ConstraintSecurityError(
        f"forbidden {type(node).__name__}: {reason} (line {getattr(node, 'lineno', '?')})"
    )


def _validate(tree: ast.AST) -> list[str]:
    defined: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODES):
            _reject(node, "syntax not allowed in constraints")
        if isinstance(node, ast.FunctionDef):
            defined.append(node.name)
            if node.decorator_list:
                _reject(node, "decorators are not allowed")
            args = node.args
            if args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs or args.defaults:
                _reject(node, "only plain positional parameters are allowed")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in _FORBIDDEN_ATTRS:
                _reject(node, f"attribute {node.attr!r} is forbidden")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            _reject(node, f"name {node.id!r} is forbidden")
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                if func.id in _DISALLOWED_CALL_NAMES or func.id not in _ALLOWED_BARE:
                    _reject(node, f"call to {func.id!r} is not allowed")
            elif isinstance(func, ast.Attribute):
                root = func
                while isinstance(root, ast.Attribute):
                    root = root.value
                if not (isinstance(root, ast.Name) and root.id in {"np", "math"}):
                    _reject(node, "only np.* / math.* calls are allowed")
            else:
                _reject(node, "unsupported call target")
    if not defined:
        raise ConstraintSecurityError("constraint program defines no functions")
    return defined


def _grasp_fn(grasped: Iterable[int] | None):
    g = {int(x) for x in (grasped or [])}

    def get_grasping_cost_by_keypoint_idx(keypoint_idx):  # noqa: N802
        return 0 if int(keypoint_idx) in g else 1

    return get_grasping_cost_by_keypoint_idx


def load_functions(source: str, *, grasped_keypoints: Iterable[int] | None = None):
    if not isinstance(source, str) or not source.strip():
        raise ConstraintSyntaxError("constraint source is empty")
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        raise ConstraintSyntaxError(f"invalid Python: {exc}") from exc
    _validate(tree)
    ns: dict[str, Any] = {
        "__builtins__": dict(_SAFE_BUILTINS), "np": np, "math": math,
        _GRASP_FN: _grasp_fn(grasped_keypoints),
    }
    exec(compile(tree, "<rekep_constraints>", "exec"), ns, ns)  # noqa: S102 白名单后执行
    # 只返回程序定义的 stage 约束函数；沙箱注入的 grasp-cost 助手不算
    fns = [v for k, v in ns.items()
           if not k.startswith("__") and callable(v) and k != _GRASP_FN and k not in ("np", "math")]
    if not fns:
        raise ConstraintSecurityError("constraint program produced no callable")
    return fns


# ------------------------------------------------------------------- plan
def digest(value: Any) -> str:
    return "sha256:" + hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _parse_list(text: str, name: str, num_stages: int) -> list[int]:
    m = re.search(rf"{name}\s*=\s*\[([^\]]*)\]", text)
    if not m:
        return [-1] * num_stages
    items = [x.strip() for x in m.group(1).split(",") if x.strip()]
    vals = [int(x) for x in items]
    if len(vals) != num_stages:
        raise ValueError(f"{name} length {len(vals)} != num_stages {num_stages}")
    return vals


def _append_group(stage_funcs: list[dict[str, str]], name: str, lines: list[str]) -> None:
    m = re.match(r"stage(\d+)_(subgoal|path)", name)
    if not m:
        return
    idx, kind = int(m.group(1)) - 1, m.group(2)
    if 0 <= idx < len(stage_funcs):
        stage_funcs[idx][kind] = (stage_funcs[idx][kind] + "\n" + "\n".join(lines)).strip()


def _program_from_text(text: str, snapshot: dict, instruction: str, *, source: str,
                       success: dict | None = None, vlm_trace: str | None = None) -> dict:
    num_stages = int(re.search(r"num_stages\s*=\s*(\d+)", text).group(1))
    grasp = _parse_list(text, "grasp_keypoints", num_stages)
    release = _parse_list(text, "release_keypoints", num_stages)
    stage_funcs: list[dict[str, str]] = [{"subgoal": "", "path": ""} for _ in range(num_stages)]
    name, current = None, []
    for line in text.splitlines():
        if line.startswith("def "):
            if name is not None:
                _append_group(stage_funcs, name, current)
            name = line.split("(")[0].replace("def ", "").strip()
            current = [line]
        elif name is not None:
            current.append(line)
            if line.strip().startswith("return "):
                _append_group(stage_funcs, name, current)
                name, current = None, []
    core = {
        "instruction": instruction,
        "observation_id": snapshot.get("observation_id"),
        "num_stages": num_stages,
        "grasp_keypoints": grasp,
        "release_keypoints": release,
        "keypoints": snapshot["keypoints"],
        "init_keypoint_positions": [k["position_m"] for k in snapshot["keypoints"]],
        "stages": [
            {
                "stage": i + 1,
                "subgoal_constraints": stage_funcs[i]["subgoal"],
                "path_constraints": stage_funcs[i]["path"],
                "grasp_keypoint": grasp[i],
                "release_keypoint": release[i],
            }
            for i in range(num_stages)
        ],
        "source": source,
    }
    if success is not None:
        core["success"] = success
    if vlm_trace:
        core["vlm_trace"] = vlm_trace
    core["plan_id"] = f"plan_{uuid.uuid4().hex}"
    core["created_timestamp_ns"] = str(time.time_ns())
    core["plan_digest"] = digest({k: v for k, v in core.items() if k != "plan_digest"})
    return core


def _role_index(keypoints: list[dict], object_name: str) -> int:
    for k in keypoints:
        if k.get("object") == object_name:
            return int(k["index"])
    return 0 if object_name == "place_zone" else len(keypoints) - 1


_DEST_MARKERS = (" into ", " onto ", " inside ", " in ", " on ", " to ", " at ")
_DEST_MARKERS_ZH = ("放进", "放到", "放在", "移到", "挪到")


def _has_destination(instruction: str) -> bool:
    """指令里是否显式给了目的地（介词/中文标记）。"""
    text = f" {(instruction or '').lower()} "
    return any(m in text for m in _DEST_MARKERS) or any(
        m in text for m in _DEST_MARKERS_ZH
    )


def _split_instruction(instruction: str) -> tuple[str, str]:
    """粗分“目标物体子句 / 目的地子句”。

    "pick the red cube and place it in the blue region" → ("...red cube...", "blue region")
    "put the blue cube into region_red"               → ("...blue cube...", "region_red")
    没有目的地标记时两段都返回原文。
    """
    text = (instruction or "").lower()
    padded = f" {text} "
    best, marker_len = len(padded), 0
    found_in = padded
    for marker in _DEST_MARKERS:
        idx = padded.find(marker)
        if 0 < idx < best:
            best, marker_len, found_in = idx, len(marker), padded
    for marker in _DEST_MARKERS_ZH:
        idx = text.find(marker)
        if idx > 0:
            # 中文标记没有空格，换算到 padded 的偏移
            idx_padded = idx + 1
            if idx_padded < best:
                best, marker_len, found_in = idx_padded, len(marker), padded
    if marker_len and best < len(found_in):
        return found_in[:best].strip(), found_in[best + marker_len:].strip()
    return text, text


def _select_target(objects: list[dict], instruction: str) -> str | None:
    """从 movable 里挑任务目标：优先名字含 target，其次与指令词匹配，最后第一个。"""
    movables = [o for o in objects if o.get("movable")]
    if not movables:
        return None
    for o in movables:
        if "target" in o["name"].lower():
            return o["name"]
    # 调用方通常已经切出“目标子句”；按匹配分挑，避免 red_cube / blue_cube
    # 因为共享 "cube" 而先命中列表里的第一个。
    text = (instruction or "").lower()
    scored = [(o, _match_score(o["name"], text)) for o in movables]
    best = max(scored, key=lambda item: item[1])
    return best[0]["name"] if best[1] > 0 else movables[0]["name"]


_REGION_STOPWORDS = {"region", "zone", "area", "geometry", "container"}
_COLOR_ALIASES = {
    "red": ("red", "红"),
    "blue": ("blue", "蓝", "青"),
    "green": ("green", "绿"),
    "orange": ("orange", "橙"),
    "yellow": ("yellow", "黄"),
}


def _name_tokens(name: str) -> list[str]:
    return [
        token
        for token in re.split(r"[_\-\s]+", (name or "").lower())
        if token and token not in _REGION_STOPWORDS
    ]


def _match_score(name: str, instruction: str) -> int:
    """名字与指令的匹配分：颜色/专有词权重高于 cube/block 这类通用类别词。"""
    text = (instruction or "").lower().replace("_", " ").replace("-", " ")
    score = 0
    for token in _name_tokens(name):
        if token in _COLOR_ALIASES:
            if re.search(rf"\b{re.escape(token)}\b", text) or any(
                alias in text for alias in _COLOR_ALIASES[token]
            ):
                score += 2
        elif re.search(rf"\b{re.escape(token)}\b", text):
            score += 1
    return score


def _name_matches_instruction(name: str, instruction: str) -> bool:
    return _match_score(name, instruction) > 0


def _strip_name_tokens(text: str, names: list[str]) -> str:
    """把已出现过的物体/区域名从指令里去掉，避免颜色词互相误匹配。"""
    normalized = (text or "").lower().replace("_", " ").replace("-", " ")
    for name in names:
        for token in _name_tokens(name):
            normalized = re.sub(rf"\b{re.escape(token)}\b", " ", normalized)
    return normalized


def _select_region(objects: list[dict], instruction: str, target_name: str | None = None) -> str | None:
    regions = [o for o in objects if o.get("region")]
    if not regions:
        return None
    # 目标物体的名字里也常带颜色（red_cube）；先把这些词从指令里剔掉，
    # 否则 "把红块放进蓝区" 会先命中红区。
    text = _strip_name_tokens(instruction, [target_name] if target_name else [])
    scored = [(region, _match_score(region["name"], text)) for region in regions]
    best = max(scored, key=lambda item: item[1])
    # 没点名任何 region 时不要猜（"on the table" 不能变成第一个 region）
    return best[0]["name"] if best[1] > 0 else None


def _select_other_movable(objects: list[dict], instruction: str, exclude: str | None) -> str | None:
    movables = [o for o in objects if o.get("movable") and o["name"] != exclude]
    if not movables:
        return None
    # 先去掉目标物体自己的名字，避免 "stack the red cube" 里的 cube 命中 blue_cube
    text = _strip_name_tokens(instruction, [exclude] if exclude else [])
    scored = [(o, _match_score(o["name"], text)) for o in movables]
    best = max(scored, key=lambda item: item[1])
    # 指令没点名另一个物体时不要猜（例如 "on the table" 不能变成叠在第一个 movable 上）
    return best[0]["name"] if best[1] > 0 else None


_STACK_WORDS = ("stack", "on top", "on the", "above", "上面", "叠", "摞")


def _lift_template(snapshot: dict, ci: int, target: str, instruction: str) -> dict:
    """抓目标并抬升 15 cm（无目的地 / 目的地无法解析时的兜底）。

    目标高度比成功判据（10 cm）高 5 cm：waypoint 到位判据是 2 cm，执行会
    比目标低 1–2 cm，贴边设定会让"其实抬起来了"判失败。
    """
    z0 = float(snapshot["keypoints"][ci]["position_m"][2])
    lift = z0 + 0.15
    prog = (
        "num_stages = 2\n"
        "def stage1_subgoal_constraint1(end_effector, keypoints):\n"
        f"    return np.linalg.norm(end_effector - keypoints[{ci}])\n"
        "def stage2_subgoal_constraint1(end_effector, keypoints):\n"
        f"    return np.abs(keypoints[{ci}][2] - {lift!r})\n"
        "def stage2_subgoal_constraint2(end_effector, keypoints):\n"
        f"    return np.linalg.norm(end_effector - keypoints[{ci}])\n"
        "def stage2_path_constraint1(end_effector, keypoints):\n"
        f"    return get_grasping_cost_by_keypoint_idx({ci})\n"
        f"grasp_keypoints = [{ci}, -1]\n"
        "release_keypoints = [-1, -1]\n"
    )
    success = {"object": target, "mode": "lift", "min_delta_m": 0.10}
    return _program_from_text(prog, snapshot, instruction, source="template", success=success)


def make_template_program(snapshot: dict, instruction: str) -> dict:
    """确定性模板。

    有明确 region：抓 movable → 移到 region → 释放（三段）。
    只抓取或目的地无法解析：抓目标 → 抬升 10 cm（两段）。
    """
    kps = snapshot["keypoints"]
    objects = snapshot.get("objects") or []
    regions = [o for o in objects if o.get("region")]
    target_clause, dest_clause = _split_instruction(instruction)
    target = _select_target(objects, target_clause) or "pick_cube"
    ci = _role_index(kps, target)

    text = (instruction or "").lower()
    is_stack = any(word in text for word in _STACK_WORDS)
    if not is_stack and " on " in f" {text} ":
        # "put red on blue" 且目的地不是区域 → 按堆叠处理
        is_stack = _select_region(objects, dest_clause, target) is None
    other = _select_other_movable(objects, dest_clause, target) if is_stack else None
    if other is not None:
        ti = _role_index(kps, other)
        # 两个物体都放在同一桌面时：支撑物中心 = 其半高，上层中心 = 支撑物顶
        # + 上层半高 = 2*ti_z + ci_z。直接释放到该高度，避免从 1–2 cm 落下弹开。
        stack_z = 2.0 * float(kps[ti]["position_m"][2]) + float(kps[ci]["position_m"][2])
        prog = (
            "num_stages = 3\n"
            "def stage1_subgoal_constraint1(end_effector, keypoints):\n"
            f"    return np.linalg.norm(end_effector - keypoints[{ci}])\n"
            "def stage2_subgoal_constraint1(end_effector, keypoints):\n"
            f"    return np.linalg.norm(keypoints[{ci}] - np.array([keypoints[{ti}][0], keypoints[{ti}][1], {stack_z!r}]))\n"
            "def stage2_path_constraint1(end_effector, keypoints):\n"
            f"    return get_grasping_cost_by_keypoint_idx({ci})\n"
            "def stage3_subgoal_constraint1(end_effector, keypoints):\n"
            f"    return np.linalg.norm(keypoints[{ci}] - np.array([keypoints[{ti}][0], keypoints[{ti}][1], {stack_z!r}]))\n"
            f"grasp_keypoints = [{ci}, -1, -1]\n"
            f"release_keypoints = [-1, -1, {ci}]\n"
        )
        success = {
            "object": target,
            "target_object": other,
            "mode": "on_top",
            "tol": 0.04,
        }
        return _program_from_text(prog, snapshot, instruction, source="template", success=success)

    if not regions or not _has_destination(instruction):
        # 没有目标区域，或指令只说“抓起/拿起”没给目的地：抬升即可，
        # 不要凭空猜一个 region 把物体搬过去。
        return _lift_template(snapshot, ci, target, instruction)

    place = _select_region(objects, dest_clause, target)
    if place is None:
        # 给了目的地但不是已知 region（例如 "on the table"）：不猜，先抬升。
        return _lift_template(snapshot, ci, target, instruction)
    pi = _role_index(kps, place)
    # 目标 z 不能直接用 region 原点（比桌面还低），否则搬运时把物体压进桌面，
    # 摩擦把它拖偏 8–10 cm。搬运阶段悬停 4 cm，释放阶段回到物体原高度。
    z0 = float(kps[ci]["position_m"][2])
    hover_z = z0 + 0.04
    prog = (
        "num_stages = 3\n"
        "def stage1_subgoal_constraint1(end_effector, keypoints):\n"
        f"    return np.linalg.norm(end_effector - keypoints[{ci}])\n"
        "def stage2_subgoal_constraint1(end_effector, keypoints):\n"
        f"    return np.linalg.norm(keypoints[{ci}] - np.array([keypoints[{pi}][0], keypoints[{pi}][1], {hover_z!r}]))\n"
        "def stage2_path_constraint1(end_effector, keypoints):\n"
        f"    return get_grasping_cost_by_keypoint_idx({ci})\n"
        "def stage3_subgoal_constraint1(end_effector, keypoints):\n"
        f"    return np.linalg.norm(keypoints[{ci}] - np.array([keypoints[{pi}][0], keypoints[{pi}][1], {z0!r}]))\n"
        f"grasp_keypoints = [{ci}, -1, -1]\n"
        f"release_keypoints = [-1, -1, {ci}]\n"
    )
    success = {"object": target, "target_region": place, "mode": "in_region", "tol": 0.06}
    return _program_from_text(prog, snapshot, instruction, source="template", success=success)


def load_plan_cache(directory: str, instruction: str, snapshot: dict) -> dict:
    """从保存的 VLM trace 目录回放计划（不调用 VLM）。

    目的：VLM 每轮给出的阶段约束不同，执行侧的调参被"计划随机 + 执行随机"
    两个噪声淹没。固定一份已验证的计划后，每轮只有执行一个变量。

    目录里需要：``metadata.json``（含 num_stages/grasp_keypoints/release_keypoints）
    以及 ``stage{i}_subgoal_constraints.txt`` / ``stage{i}_path_constraints.txt``。
    关键点坐标用**当前** snapshot（约束是按索引引用的）。
    """
    from pathlib import Path

    base = Path(directory)
    meta = json.loads((base / "metadata.json").read_text(encoding="utf-8"))
    num_stages = int(meta["num_stages"])
    grasp = [int(v) for v in meta["grasp_keypoints"]]
    release = [int(v) for v in meta["release_keypoints"]]

    stages: list[dict[str, Any]] = []
    for index in range(1, num_stages + 1):
        subgoal_path = base / f"stage{index}_subgoal_constraints.txt"
        path_path = base / f"stage{index}_path_constraints.txt"
        stages.append(
            {
                "stage": index,
                "subgoal_constraints": (
                    subgoal_path.read_text(encoding="utf-8").strip()
                    if subgoal_path.exists()
                    else ""
                ),
                "path_constraints": (
                    path_path.read_text(encoding="utf-8").strip()
                    if path_path.exists()
                    else ""
                ),
                "grasp_keypoint": grasp[index - 1],
                "release_keypoint": release[index - 1],
            }
        )

    return {
        "instruction": instruction,
        "observation_id": snapshot.get("observation_id"),
        "num_stages": num_stages,
        "grasp_keypoints": grasp,
        "release_keypoints": release,
        "keypoints": snapshot["keypoints"],
        "init_keypoint_positions": [k["position_m"] for k in snapshot["keypoints"]],
        "stages": stages,
        "source": "cache",
    }


def plan(
    instruction: str,
    snapshot: dict,
    *,
    source: str = "template",
    cache_dir: str | None = None,
) -> dict:
    cache_dir = (cache_dir or os.environ.get("REKEP_PLAN_CACHE", "")).strip()
    if cache_dir and os.path.isdir(cache_dir):
        try:
            cached = load_plan_cache(cache_dir, instruction, snapshot)
            print(
                f"[rekep-core] 使用缓存计划：{cache_dir}（{cached['num_stages']} 阶段）",
                flush=True,
            )
            return cached
        except Exception as exc:  # noqa: BLE001 - 缓存坏了就退回正常路径
            print(
                f"[rekep-core] 缓存计划加载失败，退回 {source}：{type(exc).__name__}: {exc}",
                flush=True,
            )
    if source == "vlm":
        return _plan_vlm(instruction, snapshot)
    return make_template_program(snapshot, instruction)


def strip_image_parts(messages: list[dict]) -> list[dict]:
    """去掉消息里的 ``image_url`` 分块（纯文本模型用），保留文本分块。原地修改。"""
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            message["content"] = [
                part
                for part in content
                if not (isinstance(part, dict) and part.get("type") == "image_url")
            ]
    return messages


def _plan_vlm(instruction: str, snapshot: dict) -> dict:
    """VLM 约束生成：走随包参考实现的 ConstraintGenerator。"""
    from pathlib import Path

    import cv2

    from .perception import _ensure_refimpl

    _ensure_refimpl()
    import constraint_generation  # reference runtime

    gen = constraint_generation.ConstraintGenerator(
        {"model": "gpt-5.4", "temperature": 0.0, "max_tokens": 16384}
    )
    # 随包目录可能只读：把 VLM trace 落到 artifact 目录，而不是 package 内。
    artifact_root = Path(os.environ.get("REKEP_ARTIFACT_DIR") or ".").expanduser()
    gen.base_dir = str((artifact_root / "vlm_query").resolve())
    Path(gen.base_dir).mkdir(parents=True, exist_ok=True)
    keypoints = snapshot["keypoints"]
    objects = snapshot.get("objects") or []
    guard = ["Use exact keypoint IDs from this table. Never remap ID meanings:"]
    for k in keypoints:
        guard.append(
            f"- id {k['index']}: object={k.get('object', 'unknown')}, "
            f"position_m={[round(float(x), 3) for x in k['position_m']]}"
        )
    for o in objects:
        kind = "movable object" if o.get("movable") else "region"
        guard.append(f"- {o['name']}: {kind}")
    guard_text = "\n".join(guard)
    orig = gen._build_prompt
    text_only = os.environ.get("REKEP_VLM_TEXT_ONLY", "").strip().lower() in ("1", "true", "yes")

    def guarded(image_path, instr):
        messages, text = orig(image_path, instr)
        suffix = "\n\n## Additional Hard Constraints\n" + guard_text + "\n"
        if text_only:
            # 纯文本模型（如 DeepSeek）：去掉 image_url 分块，只留文本。
            # 关键点表已经以文本形式进了 prompt，所以仍能写出约束程序。
            strip_image_parts(messages)
            suffix += "## Note\nImages were dropped (text-only VLM backend).\n"
        for m in messages:
            if isinstance(m.get("content"), list):
                for part in m["content"]:
                    if part.get("type") == "text":
                        part["text"] += suffix
        return messages, text + suffix

    gen._build_prompt = guarded
    metadata = {
        "init_keypoint_positions": [k["position_m"] for k in keypoints],
        "num_keypoints": len(keypoints),
        "task_schema": {"keypoints": keypoints},
    }
    rgb = cv2.imread(snapshot["overlay_path"]) if snapshot.get("overlay_path") else None
    if rgb is None:
        # 兜底：没有 overlay（或图片读不出来）时用占位图。
        # text-only 后端（REKEP_VLM_TEXT_ONLY=1）本来就会把图剥掉，不影响规划；
        # 视觉后端会看到空白图 → 质量下降，所以打日志提示。
        rgb = np.full((480, 640, 3), 40, dtype=np.uint8)
        print(
            "[vlm] 警告：快照没有可用的 overlay 图，使用占位图"
            f"（overlay_path={snapshot.get('overlay_path')!r}）",
            flush=True,
        )
    task_dir = gen.generate(rgb, instruction, metadata)
    with open(f"{task_dir}/metadata.json") as f:
        meta = json.load(f)
    parts = []
    num_stages = int(meta["num_stages"])
    for i in range(1, num_stages + 1):
        for kind in ("subgoal", "path"):
            p = f"{task_dir}/stage{i}_{kind}_constraints.txt"
            try:
                with open(p) as f:
                    parts.append(f.read())
            except FileNotFoundError:
                pass
    text = "\n".join(parts)
    text += f"\nnum_stages = {num_stages}\n"
    text += f"grasp_keypoints = {meta['grasp_keypoints']}\n"
    text += f"release_keypoints = {meta['release_keypoints']}\n"
    return _program_from_text(
        text, snapshot, instruction, source="vlm",
        vlm_trace=f"{task_dir}/vlm_trace.json",
    )
