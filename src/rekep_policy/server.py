"""HTTP 服务：把策略暴露成与语言无关的推理节点。

协议（JSON）：

- ``GET  /health``            健康检查 + profile/action_names
- ``POST /v1/reset``          ``{instruction?: str}`` 开始新 episode
- ``POST /v1/instruction``    ``{instruction: str}``
- ``POST /v1/act``            观测 → ``{action, action_names, intent, done}``
- ``POST /v1/plan``           观测 + instruction → 计划（不改执行状态）
- ``POST /v1/report_grasp``   ``{ok: bool}`` 宿主执行完 close_gripper 后回告
- ``GET  /v1/state``          最近一次计划/阶段事件/是否结束

观测字段见 ``rekep_policy.schema.Observation``。大数组可用 ``{"npy_b64": ...}``。
"""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .config import PolicyConfig, load_config
from .errors import PolicyError
from .factory import build_policy
from .scene_perception import PerceptionUnavailable
from .schema import observation_from_payload


class PolicyService:
    """一个进程内策略实例 + 串行化调用（策略本身不是线程安全的）。"""

    def __init__(
        self,
        config: PolicyConfig,
        *,
        log: Any = print,
        assume_grasp_success: bool = False,
    ) -> None:
        self.config = config
        self._log = log or (lambda _m: None)
        self.policy = build_policy(
            config, log=self._log, assume_grasp_success=assume_grasp_success
        )
        self.lock = threading.Lock()
        self.instruction = config.instruction

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "version": __import__("rekep_policy").__version__,
            "profile": str(self.config.profile),
            "action_names": list(self.policy.profile.action_names),
            "action_space": self.policy.profile.action_space,
            "plan_source": self.config.resolve_plan_source(),
            "perception": self.config.perception.backend,
        }

    def reset(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            instruction = str(payload.get("instruction") or self.instruction or "")
            self.instruction = instruction
            self.policy.reset_episode()
            self.policy.set_instruction(instruction)
            return {"ok": True, "instruction": instruction}

    def set_instruction(self, payload: dict[str, Any]) -> dict[str, Any]:
        text = payload.get("instruction")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("instruction 必须是非空字符串")
        with self.lock:
            self.instruction = text
            self.policy.set_instruction(text)
            return {"ok": True, "instruction": text}

    def act(self, payload: dict[str, Any]) -> dict[str, Any]:
        obs = observation_from_payload(payload)
        with self.lock:
            action = self.policy.act(obs)
            return {
                **action.to_dict(),
                "finished": self.policy.finished,
                "plan": _plan_summary(self.policy.plan),
            }

    def plan(self, payload: dict[str, Any]) -> dict[str, Any]:
        instruction = str(payload.get("instruction") or self.instruction or "")
        if not instruction.strip():
            raise ValueError("缺少 instruction")
        snapshot = payload.get("snapshot")
        with self.lock:
            if snapshot is None:
                obs = observation_from_payload(payload.get("observation") or payload)
                snapshot = self.policy.perception.keypoints(obs)
            plan = self.policy.planner.plan(instruction, snapshot)
        return {
            "ok": True,
            "plan": plan,
            "summary": _plan_summary(plan),
        }

    def report_grasp(self, payload: dict[str, Any]) -> dict[str, Any]:
        ok = bool(payload.get("ok"))
        with self.lock:
            intent = self.policy.report_grasp(ok)
        return {"ok": True, "grasp": ok, "next": intent}

    def state(self) -> dict[str, Any]:
        with self.lock:
            return {
                "instruction": self.instruction,
                "finished": self.policy.finished,
                "plan": _plan_summary(self.policy.plan),
                "phases": self.policy.phases,
                "last_intent": self.policy.last_intent,
            }


def _plan_summary(plan: dict[str, Any] | None) -> dict[str, Any] | None:
    if not plan:
        return None
    return {
        "plan_id": plan.get("plan_id"),
        "num_stages": plan.get("num_stages"),
        "source": plan.get("source"),
        "grasp_keypoints": plan.get("grasp_keypoints"),
        "release_keypoints": plan.get("release_keypoints"),
    }


class _Handler(BaseHTTPRequestHandler):
    service: PolicyService  # set by make_server
    server_version = "rekep-policy-node/0.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        self.service._log(f"[http] {self.address_string()} {format % args}")

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        if length > 256 * 1024 * 1024:
            raise ValueError("请求体过大")
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSON 解析失败: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("请求体必须是 JSON object")
        return payload

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            if path == "/health":
                self._send(HTTPStatus.OK, self.service.health())
            elif path == "/v1/state":
                self._send(HTTPStatus.OK, self.service.state())
            else:
                self._send(HTTPStatus.NOT_FOUND, {"error": "not found", "path": path})
        except Exception as exc:  # noqa: BLE001
            self._error(exc)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        routes = {
            "/v1/reset": self.service.reset,
            "/v1/instruction": self.service.set_instruction,
            "/v1/act": self.service.act,
            "/v1/plan": self.service.plan,
            "/v1/report_grasp": self.service.report_grasp,
        }
        handler = routes.get(path)
        if handler is None:
            self._send(HTTPStatus.NOT_FOUND, {"error": "not found", "path": path})
            return
        try:
            payload = self._read_json()
            self._send(HTTPStatus.OK, handler(payload))
        except PolicyError as exc:
            self._send(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                {"error": str(exc), "code": getattr(exc, "code", "POLICY_ERROR")},
            )
        except ValueError as exc:
            self._send(
                HTTPStatus.BAD_REQUEST,
                {"error": str(exc), "code": "BAD_REQUEST"},
            )
        except PerceptionUnavailable as exc:
            # 观测不足以做感知（缺 scene_objects / 图像 / 状态分量）→ 422
            self._send(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                {"error": str(exc), "code": "PERCEPTION_UNAVAILABLE"},
            )
        except Exception as exc:  # noqa: BLE001
            self._error(exc)

    def _error(self, exc: Exception) -> None:
        self._send(
            HTTPStatus.INTERNAL_SERVER_ERROR,
            {"error": f"{type(exc).__name__}: {exc}"},
        )


def make_server(
    config: PolicyConfig | str | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    service: PolicyService | None = None,
    log: Any = print,
) -> ThreadingHTTPServer:
    if service is None:
        resolved = load_config(config) if not isinstance(config, PolicyConfig) else config
        service = PolicyService(resolved, log=log)
    handler = type("BoundHandler", (_Handler,), {"service": service})
    return ThreadingHTTPServer((host, int(port)), handler)


def serve(
    config: PolicyConfig | str | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    log: Any = print,
) -> None:
    server = make_server(config, host=host, port=port, log=log)
    service = server.RequestHandlerClass.service
    log(f"[http] listening on http://{host}:{port}  profile={service.config.profile}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
