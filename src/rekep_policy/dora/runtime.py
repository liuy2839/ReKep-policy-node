"""Dora 对接运行时：观测装配、生命周期状态机、单后台推理与错误上报。

设计参考 PhyAgentOS Dora/Forge 策略节点约定：

- 观测驱动：``proprio_state`` + 配置的相机/深度/附加观测端口收齐才算一帧；
  一帧完整观测最多触发一次推理、至多产出一个动作。
- 单后台工作线程：策略 ``act`` 不阻塞 Dora 事件循环；生命周期变化递增
  generation 使过期推理结果自动作废。
- 两种同步模式：
  * ``legacy_lockstep``：无身份元数据，下一帧完整观测隐式确认上一动作；
  * ``correlated_observation``：按 episode_id/epoch/obs_id/step_id/
    instruction_version 严格对齐，下一帧必须携带匹配的 ``last_action_id``。
- 失败关闭：非法输入、超时、策略错误都会发 ``policy_error`` 并停止发动作。
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue
from typing import Any, Callable
from uuid import uuid4

import numpy as np

from ..errors import PolicyError, UnreachablePose

from .config import DoraNodeConfig, EXTRA_OBSERVATION_FIELDS
from .messages import decode_bool, decode_image, decode_joint_state, decode_json

IDENTITY_KEYS = ("episode_id", "epoch", "obs_id", "step_id", "instruction_version")


@dataclass(frozen=True)
class Identity:
    episode_id: str
    epoch: str
    obs_id: str
    step_id: int
    instruction_version: int

    @classmethod
    def parse(cls, metadata: dict[str, Any]) -> "Identity":
        values = {key: metadata.get(key) for key in IDENTITY_KEYS}
        for key in ("episode_id", "epoch", "obs_id"):
            if not isinstance(values[key], str) or not values[key]:
                raise ValueError(f"missing or invalid observation {key}")
        for key, minimum in (("step_id", 0), ("instruction_version", 1)):
            if type(values[key]) is not int or values[key] < minimum:
                raise ValueError(f"invalid observation {key}")
        return cls(**values)

    def metadata(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in IDENTITY_KEYS}

    @property
    def episode_key(self) -> tuple[str, str, int]:
        return self.episode_id, self.epoch, self.instruction_version


@dataclass
class _Parts:
    values: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_action_id: str | None = None


@dataclass(frozen=True)
class ObservationRecord:
    identity: Identity | None
    payload: dict[str, Any]
    last_action_id: str | None = None


@dataclass
class PendingAction:
    action_id: str
    observation: ObservationRecord | None
    sent_at: float
    intent_type: str = ""


class InferenceWorker:
    """单个有界后台工作线程；生命周期切换只递增 generation，不新增线程。"""

    def __init__(self, step_fn: Callable[[dict[str, Any]], Any]) -> None:
        self.step_fn = step_fn
        self.jobs: Queue = Queue(maxsize=1)
        self.results: Queue = Queue(maxsize=1)
        self.busy = False
        self.closed = False
        self.thread = threading.Thread(target=self._run, name="rekep-policy-step", daemon=True)
        self.thread.start()

    def submit(self, token: tuple[int, str], observation: dict[str, Any]) -> None:
        if self.busy or self.closed:
            raise RuntimeError("inference worker is unavailable")
        self.busy = True
        self.jobs.put_nowait((token, observation))

    def _run(self) -> None:
        while True:
            item = self.jobs.get()
            if item is None:
                return
            token, observation = item
            try:
                result = self.step_fn(observation)
                self.results.put_nowait((token, result, None))
            except Exception as exc:  # noqa: BLE001 - 异常交给事件循环上报
                self.results.put_nowait((token, None, exc))

    def poll(self) -> tuple[Any, Any, Any] | None:
        try:
            result = self.results.get_nowait()
        except Empty:
            return None
        self.busy = False
        return result

    def close(self) -> None:
        self.closed = True
        if not self.busy:
            try:
                self.jobs.put_nowait(None)
            except Exception:  # noqa: BLE001
                pass


class DoraPolicyRuntime:
    """一个 Dora 策略节点的事件循环核心（不直接依赖 dora.Node）。"""

    def __init__(
        self,
        config: DoraNodeConfig,
        service: Any,
        emit: Callable[[str, Any, dict[str, Any]], None],
        *,
        log: Callable[[str], None] = print,
        clock: Callable[[], float] = time.monotonic,
        worker: Any = None,
    ) -> None:
        self.config = config
        self.service = service
        self.emit = emit
        self._log = log or (lambda _m: None)
        self.clock = clock
        self.worker = worker or InferenceWorker(service.act)

        self.generation = 0
        self.running = bool(config.auto_start)
        self.failed = False
        self.needs_reset = not bool(config.auto_start)
        self.instruction = str(getattr(service, "instruction", "") or "")
        self.phase = "IDLE"
        self.closed = False

        self.binding: Identity | None = None
        self.failure_identity: Identity | None = None
        self.retired_epochs: set[str] = set()
        self.next_step: int = 0
        self.latest: ObservationRecord | None = None
        self.pending: PendingAction | None = None
        self.active_token: tuple[int, str] | None = None
        self.inference_started: float | None = None
        self.wait_started: float | None = None
        self.history: deque[dict[str, Any]] = deque(maxlen=8)
        self.seen_commands: set[tuple[Any, ...]] = set()
        self.resume_required = False
        self.resume_requires_fresh_identity = False
        self.restart_required = False

        self.legacy_parts: dict[str, dict[str, Any]] = {}
        self.legacy_fresh: set[str] = set()
        self.legacy_early: dict[str, tuple[Any, dict[str, Any]]] = {}
        self.legacy_step = 0
        self.strict_parts: dict[Identity, _Parts] = {}
        self.early_parts: dict[Identity, dict[str, tuple[Any, dict[str, Any]]]] = {}

        self._required_ports = frozenset(config.inputs.required_observation_ports)
        self._image_topics = dict(config.inputs.images)
        self._depth_topics = dict(config.inputs.depths)
        self._extra_fields = dict(config.inputs.extras)
        self._static_obs: dict[str, Any] = {}
        self._observed_state_names = list(config.observation.state_names)
        self._last_plan_id: str | None = None
        self._last_plan: dict[str, Any] | None = None
        self.context: dict[str, Any] = {}

        if self.running:
            if not config.observation.require_identity:
                self.binding = Identity("legacy", "legacy", "legacy:0", 0, 1)
            self.wait_started = self.clock()
            self.phase = "WAIT_OBSERVATION"
        self._log(
            f"[rekep-dora] runtime build sync={config.observation.synchronization} "
            f"policy_id={config.policy_id} assume_grasp_success={config.assume_grasp_success}"
        )

    # ------------------------------------------------------------- metadata
    def _metadata(self) -> dict[str, Any]:
        identity = self.failure_identity or self.binding
        return identity.metadata() if identity else {}

    def _plan_summary(self) -> dict[str, Any] | None:
        if not self._last_plan:
            return None
        return {
            "plan_id": self._last_plan.get("plan_id"),
            "num_stages": self._last_plan.get("num_stages"),
            "source": self._last_plan.get("source"),
            "grasp_keypoints": self._last_plan.get("grasp_keypoints"),
            "release_keypoints": self._last_plan.get("release_keypoints"),
        }

    def _emit_port(self, port: str, payload: Any, metadata: dict[str, Any] | None = None) -> None:
        if not port:
            return
        self.emit(port, payload, dict(metadata or {}))

    def _state(self, state: str, **extra: Any) -> None:
        self.phase = state
        payload: dict[str, Any] = {
            "policy_id": self.config.policy_id,
            "state": state,
            **self._metadata(),
        }
        summary = self._plan_summary()
        if summary is not None:
            payload["plan"] = summary
        payload.update(extra)
        self._emit_port(self.config.outputs.state, payload, self._metadata())

    def _emit_command_status(
        self,
        command: str,
        request_id: str,
        status: str,
        message: str = "",
        outputs: dict[str, Any] | None = None,
    ) -> None:
        port = self.config.outputs.status
        if not port:
            return
        self._emit_port(
            port,
            {
                "policy_id": self.config.policy_id,
                "command": command,
                "request_id": request_id,
                "status": status,
                "message": message,
                "outputs": outputs or {},
            },
            self._metadata(),
        )

    # --------------------------------------------------------------- failures
    def _invalidate(self) -> None:
        self.generation += 1
        self.active_token = None
        self.inference_started = None
        self.latest = None
        self.pending = None
        self.wait_started = None
        self.legacy_parts.clear()
        self.legacy_fresh.clear()
        self.legacy_step = 0
        self.strict_parts.clear()
        self.legacy_early.clear()
        self.early_parts.clear()
        self.next_step = 0
        self.history.clear()
        self._last_plan_id = None
        self._last_plan = None

    def _fail(self, code: str, message: str, *, policy_code: str | None = None) -> None:
        if self.failed:
            return
        action_id = self.pending.action_id if self.pending is not None else None
        self.failed = True
        self.running = False
        self.needs_reset = True
        self._invalidate()
        meta = self._metadata()
        payload: dict[str, Any] = {
            "policy_id": self.config.policy_id,
            "code": code,
            "message": message,
            **meta,
        }
        if policy_code:
            payload["policy_code"] = policy_code
        if action_id:
            payload["action_id"] = action_id
        self._emit_port(self.config.outputs.error, payload, meta)
        self._state("ERROR", code=code, message=message, **(
            {"policy_code": policy_code} if policy_code else {}
        ))

    def fail_input(self, code: str, message: str) -> None:
        self._fail(code, message)

    def _handle_policy_exception(self, exc: BaseException) -> None:
        if isinstance(exc, PolicyError):
            self._fail(str(exc.code).lower(), str(exc), policy_code=str(exc.code))
        elif isinstance(exc, UnreachablePose):
            self._fail("unreachable_pose", str(exc))
        else:
            # 不把任意异常文本（可能含路径/配置细节）直接带到线上输出。
            self._fail("inference_error", f"policy step failed ({type(exc).__name__})")

    # --------------------------------------------------------------- commands
    def _set_service_instruction(self, text: str) -> None:
        self.service.set_instruction({"instruction": text})

    def _call_service_reset(self, instruction: str | None) -> None:
        payload: dict[str, Any] = {}
        if instruction:
            payload["instruction"] = instruction
        self.service.reset(payload)

    def _update_static_obs(self, inputs: dict[str, Any]) -> None:
        fields: dict[str, Any] = {}
        if isinstance(inputs.get("observation"), dict):
            fields.update(inputs["observation"])
        for key in EXTRA_OBSERVATION_FIELDS:
            if key in inputs:
                fields[key] = inputs[key]
        for key, value in fields.items():
            if key in EXTRA_OBSERVATION_FIELDS:
                self._static_obs[key] = value

    def _apply_context(self, inputs: dict[str, Any]) -> bool:
        if "context" not in inputs:
            return True
        context = inputs.get("context")
        if not isinstance(context, dict):
            self._fail("invalid_command", "context must be an object")
            return False
        try:
            self.context = json.loads(json.dumps(context, allow_nan=False))
        except (TypeError, ValueError, OverflowError):
            self._fail("invalid_command", "context must be JSON-serialisable")
            return False
        return True

    def _on_describe(self, request_id: str) -> None:
        self._emit_command_status(
            "describe", request_id, "done", outputs=self._handshake_payload()
        )

    def _handshake_payload(self) -> dict[str, Any]:
        profile = getattr(getattr(self.service, "policy", None), "profile", None)
        action_names = list(getattr(profile, "action_names", ()) or ())
        action_space = str(getattr(profile, "action_space", "") or "")
        profile_path = Path(self.config.policy_config)
        digest = ""
        if profile_path.is_file():
            digest = hashlib.sha256(profile_path.read_bytes()).hexdigest()
        state_names = list(self._observed_state_names)
        image_inputs = dict(self.config.inputs.images)
        return {
            "protocol_version": "policy.handshake/v1",
            "policy_id": self.config.policy_id,
            "policy_type": "rekep",
            "action_type": action_space,
            "action_names": action_names,
            "cameras": list(image_inputs),
            "image_inputs": image_inputs,
            "depths": list(self.config.inputs.depths),
            "state_names": state_names,
            "obs_state_dim": len(state_names),
            "extra_inputs": list(self.config.inputs.extras),
            "emit_chunk_end": bool(self.config.emit_chunk_end),
            "chunk_per_action": True,
            "weight_id": profile_path.stem if profile_path.name else "",
            "weight_sha256": digest,
            "est_startup_s": 30.0,
            "instruction_required": True,
            "synchronization": self.config.observation.synchronization,
        }

    def command(
        self,
        policy_id: str,
        command: str,
        inputs: dict[str, Any],
        *,
        request_id: str = "",
    ) -> None:
        if self.closed:
            return
        if policy_id != self.config.policy_id:
            return
        if self.restart_required and command != "stop":
            return
        if not isinstance(inputs, dict):
            self._fail("invalid_command", "command inputs must be an object")
            self._emit_command_status(command, request_id, "error", "invalid inputs")
            return

        identity: Identity | None = None
        has_identity = any(key in inputs for key in ("episode_id", "epoch", "obs_id"))
        if has_identity:
            try:
                identity = Identity.parse(inputs)
            except ValueError as exc:
                self._fail("invalid_command", str(exc))
                self._emit_command_status(command, request_id, "error", str(exc))
                return
            if identity.epoch in self.retired_epochs:
                return
            if self.binding and identity.epoch == self.binding.epoch:
                active = self.failure_identity or self.binding
                if identity.instruction_version < active.instruction_version:
                    return
                if identity.step_id < active.step_id:
                    return
            signature = (command, identity, repr(sorted(inputs.items())))
            if (
                signature in self.seen_commands
                and command not in {"pause", "resume"}
                and not (command in {"reset", "reset_scene"} and self.resume_required)
            ):
                return
            self.seen_commands.add(signature)

        if command == "describe":
            self._on_describe(request_id)
        elif command == "start":
            if not self._apply_context(inputs):
                self._emit_command_status(command, request_id, "error", "invalid context")
                return
            self._update_static_obs(inputs)
            self.running = True
            self.failed = False
            if not self.needs_reset:
                self.wait_started = self.clock()
                self._replay_early()
            self._state("READY" if self.needs_reset else "WAIT_OBSERVATION")
            self._emit_command_status(command, request_id, "done")
        elif command == "set_instruction":
            instruction = inputs.get("instruction")
            if not isinstance(instruction, str) or not instruction.strip():
                self._fail("invalid_instruction", "instruction must be a nonempty string")
                self._emit_command_status(command, request_id, "error", "invalid instruction")
                return
            try:
                self._set_service_instruction(instruction)
            except Exception as exc:  # noqa: BLE001
                self._handle_policy_exception(exc)
                self._emit_command_status(command, request_id, "error", "policy error")
                return
            self.instruction = instruction
            self._invalidate()
            self._static_obs.clear()
            self._update_static_obs(inputs)
            self.needs_reset = True
            if identity is not None:
                self.failure_identity = identity
            self._state("WAIT_RESET")
            self._emit_command_status(command, request_id, "done")
        elif command in {"reset", "reset_scene"}:
            if self.config.observation.require_identity and identity is None:
                self._fail(
                    "missing_identity",
                    "strict reset requires a complete observation identity",
                )
                self._emit_command_status(command, request_id, "error", "missing identity")
                return
            last_identity = self.failure_identity or self.binding
            if (
                self.resume_required
                and self.resume_requires_fresh_identity
                and last_identity
                and identity
                and identity.epoch == last_identity.epoch
                and identity.step_id <= last_identity.step_id
            ):
                self._state("WAIT_RESET", reason="resume_requires_fresh_identity")
                return
            if not self._apply_context(inputs):
                self._emit_command_status(command, request_id, "error", "invalid context")
                return
            instruction = inputs.get("instruction")
            instruction_changed = False
            if isinstance(instruction, str) and instruction.strip():
                try:
                    self._set_service_instruction(instruction)
                except Exception as exc:  # noqa: BLE001
                    self._handle_policy_exception(exc)
                    self._emit_command_status(command, request_id, "error", "policy error")
                    return
                self.instruction = instruction
                instruction_changed = True
            else:
                self.instruction = str(self.instruction or getattr(self.service, "instruction", "") or "")
            if instruction_changed:
                self._static_obs.clear()
            self._update_static_obs(inputs)
            if not self.config.observation.require_identity:
                epoch = uuid4().hex
                identity = Identity("legacy", epoch, f"{epoch}:0", 0, 1)
            if (
                self.config.observation.require_identity
                and identity is not None
                and self.binding is not None
                and identity.epoch != self.binding.epoch
            ):
                self.retired_epochs.add(self.binding.epoch)
            eligible_early: dict[str, tuple[Any, dict[str, Any]]] = {}
            if not self.config.observation.require_identity:
                if not self.resume_required:
                    eligible_early = dict(self.legacy_early)
            elif identity is not None:
                eligible_early = dict(self.early_parts.get(identity, {}))
            try:
                self._call_service_reset(
                    instruction if isinstance(instruction, str) and instruction.strip() else None
                )
            except Exception as exc:  # noqa: BLE001
                self._handle_policy_exception(exc)
                self._emit_command_status(command, request_id, "error", "policy error")
                return
            self._invalidate()
            if eligible_early:
                if self.config.observation.require_identity and identity is not None:
                    self.early_parts[identity] = eligible_early
                elif not self.config.observation.require_identity:
                    self.legacy_early = eligible_early
            self.binding = identity
            self.failure_identity = identity
            self.next_step = identity.step_id if identity is not None else 0
            self.legacy_step = 0
            self.failed = False
            self.needs_reset = False
            self.resume_required = False
            self.resume_requires_fresh_identity = False
            if command == "reset":
                self.running = False
            if self.running:
                self.wait_started = self.clock()
            self._state("WAIT_OBSERVATION" if self.running else "READY")
            self._emit_command_status(command, request_id, "done")
            self._replay_early()
        elif command == "pause":
            if not self.config.observation.require_identity:
                self.restart_required = True
                self._fail(
                    "resume_requires_identity",
                    "legacy observations have no identity; restart the policy and host after pause",
                )
                self._emit_command_status(command, request_id, "error", "restart required")
                return
            self.running = False
            self.resume_required = True
            self.resume_requires_fresh_identity = True
            self.needs_reset = True
            self._invalidate()
            self._state("PAUSED")
            self._emit_command_status(command, request_id, "done")
        elif command == "resume":
            self.running = True
            self._state("WAIT_RESET" if self.needs_reset else "WAIT_OBSERVATION")
            if not self.needs_reset:
                self.wait_started = self.clock()
                self._replay_early()
            self._emit_command_status(command, request_id, "done")
        elif command == "stop":
            self.running = False
            self.needs_reset = True
            self._invalidate()
            self._state("STOPPED")
            self._emit_command_status(command, request_id, "done")
        else:
            self._fail("unsupported_command", f"unsupported policy command: {command}")
            self._emit_command_status(command, request_id, "error", "unsupported command")

    # ------------------------------------------------------------- observation
    def observe(
        self,
        port: str,
        value: Any,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if self.closed or self.restart_required:
            return
        if port not in self._required_ports:
            return
        meta = dict(metadata or {})
        if not self.config.observation.require_identity:
            self._observe_legacy(port, value, meta)
        else:
            self._observe_correlated(port, value, meta)

    def _decode_part(self, port: str, value: Any) -> dict[str, Any]:
        if port == self.config.inputs.state:
            names, positions = decode_joint_state(value)
            expected = self.config.observation.state_names
            if names is None:
                if not expected:
                    raise ValueError("state 负载无分量名，且 observation.state_names 未配置")
                names = list(expected)
            elif expected and list(names) != list(expected):
                raise ValueError("state 分量名/顺序必须与 observation.state_names 一致")
            if len(names) != positions.size:
                raise ValueError(
                    f"state 维度 {positions.size} 与 state_names 长度 {len(names)} 不一致"
                )
            return {"role": "state", "names": list(names), "values": positions}
        if port in self._image_topics:
            arr = decode_image(value)
            if arr.ndim == 2:
                arr = np.repeat(arr[..., None], 3, axis=-1)
            if arr.ndim != 3 or arr.shape[2] < 3:
                raise ValueError(f"图像输入 {port} 应为 HxWx3，收到 shape={arr.shape}")
            return {
                "role": "image",
                "topic": self._image_topics[port],
                "array": np.ascontiguousarray(arr[..., :3], dtype=np.uint8),
            }
        if port in self._depth_topics:
            arr = decode_image(value)
            if arr.ndim != 2:
                raise ValueError(f"深度输入 {port} 应为 HxW，收到 shape={arr.shape}")
            return {"role": "depth", "topic": self._depth_topics[port], "array": arr}
        if port in self._extra_fields:
            field_name = self._extra_fields[port]
            if field_name == "is_grasping":
                parsed: Any = decode_bool(value)
            else:
                parsed = decode_json(value)
            return {"role": "extra", "field": field_name, "value": parsed}
        raise ValueError(f"未知观测端口：{port}")

    def _assemble_payload(
        self,
        parts: dict[str, dict[str, Any]],
        identity: Identity | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self._static_obs:
            payload.update(self._static_obs)
        payload.setdefault("images", {})
        payload.setdefault("depths", {})
        for item in parts.values():
            role = item.get("role")
            if role == "state":
                payload["state"] = item["values"]
                payload["state_names"] = list(item["names"])
            elif role == "image":
                payload["images"][item["topic"]] = item["array"]
            elif role == "depth":
                payload["depths"][item["topic"]] = item["array"]
            elif role == "extra":
                payload[item["field"]] = item["value"]
        if "state" not in payload:
            raise ValueError("观测缺少 state")
        if identity is not None:
            metadata = dict(payload.get("metadata") or {})
            metadata.update(identity.metadata())
            payload["metadata"] = metadata
        return payload

    def _record_from_parts(
        self,
        identity: Identity | None,
        parts: dict[str, dict[str, Any]],
        last_action_id: str | None,
    ) -> ObservationRecord | None:
        try:
            payload = self._assemble_payload(parts, identity)
        except Exception as exc:  # noqa: BLE001
            self._fail("invalid_observation", f"invalid observation payload ({type(exc).__name__}: {exc})")
            return None
        state_names = payload.get("state_names")
        if isinstance(state_names, list) and state_names:
            self._observed_state_names = list(state_names)
        return ObservationRecord(identity=identity, payload=payload, last_action_id=last_action_id)

    def _observe_legacy(self, port: str, value: Any, metadata: dict[str, Any]) -> None:
        if self.failed or self.resume_required:
            return
        if self.needs_reset or not self.running:
            self.legacy_early.setdefault(port, (value, metadata))
            return
        if self.pending is None and (self.latest is not None or self.active_token is not None):
            return
        try:
            decoded = self._decode_part(port, value)
        except Exception as exc:  # noqa: BLE001
            self._fail(
                "invalid_observation",
                f"invalid observation payload ({type(exc).__name__}: {exc})",
            )
            return
        self.legacy_parts[port] = decoded
        self.legacy_fresh.add(port)
        if not self._required_ports <= self.legacy_fresh:
            return
        parts = dict(self.legacy_parts)
        self.legacy_parts.clear()
        self.legacy_fresh.clear()
        epoch = self.binding.epoch if self.binding is not None else "legacy"
        identity = Identity(
            "legacy", epoch, f"{epoch}:{self.legacy_step}", self.legacy_step, 1
        )
        record = self._record_from_parts(identity, parts, None)
        if record is not None:
            self._accept_observation(record)

    def _observe_correlated(self, port: str, value: Any, metadata: dict[str, Any]) -> None:
        if self.failed:
            return
        try:
            candidate = Identity.parse(metadata)
        except ValueError as exc:
            if self.running and not self.needs_reset:
                self._fail("invalid_observation", str(exc))
            return
        if candidate.epoch in self.retired_epochs:
            return
        if (
            self.binding is not None
            and candidate.epoch == self.binding.epoch
            and candidate.instruction_version < self.binding.instruction_version
        ):
            return
        if (
            self.needs_reset
            or not self.running
            or self.binding is None
            or candidate.episode_key != self.binding.episode_key
        ):
            if len(self.early_parts) >= 8 and candidate not in self.early_parts:
                del self.early_parts[next(iter(self.early_parts))]
            self.early_parts.setdefault(candidate, {}).setdefault(port, (value, metadata))
            return
        if self.pending is None and (self.latest is not None or self.active_token is not None):
            return
        if candidate.step_id != self.next_step:
            return
        self.failure_identity = candidate
        ack = metadata.get("last_action_id")
        if ack is not None and (not isinstance(ack, str) or not ack):
            self._fail("invalid_feedback", "last_action_id must be a nonempty string")
            return
        if self.pending is not None and ack != self.pending.action_id:
            self._fail("invalid_feedback", "observation channel does not acknowledge the pending action")
            return
        try:
            decoded = self._decode_part(port, value)
        except Exception as exc:  # noqa: BLE001
            self._fail(
                "invalid_observation",
                f"invalid observation payload ({type(exc).__name__}: {exc})",
            )
            return
        part = self.strict_parts.setdefault(candidate, _Parts())
        if len(self.strict_parts) > 8:
            for key in list(self.strict_parts):
                if key != candidate:
                    del self.strict_parts[key]
                    break
        if ack is not None:
            if part.last_action_id is not None and part.last_action_id != ack:
                self._fail(
                    "invalid_feedback",
                    "observation parts have conflicting action acknowledgements",
                )
                return
            part.last_action_id = ack
        part.values.setdefault(port, decoded)
        if set(part.values) != self._required_ports:
            return
        self.strict_parts.pop(candidate, None)
        record = self._record_from_parts(candidate, part.values, part.last_action_id)
        if record is not None:
            self._accept_observation(record)

    def _accept_observation(self, record: ObservationRecord) -> None:
        if self.pending is not None:
            if (
                self.config.observation.require_identity
                and record.last_action_id != self.pending.action_id
            ):
                self._fail(
                    "invalid_feedback",
                    "new observation does not acknowledge the pending action",
                )
                return
            pending = self.pending
            self.history.append(
                {
                    "action_id": pending.action_id,
                    "intent_type": pending.intent_type,
                    "source_step_id": (
                        pending.observation.identity.step_id
                        if pending.observation and pending.observation.identity
                        else None
                    ),
                    "ack_step_id": record.identity.step_id if record.identity else None,
                }
            )
            self.pending = None
        self.latest = record
        if record.identity is not None:
            self.failure_identity = record.identity
            self.next_step = record.identity.step_id + 1
            if not self.config.observation.require_identity:
                self.legacy_step = record.identity.step_id + 1
        self.wait_started = None
        if not self.config.observation.require_identity and self.binding is None:
            self.binding = Identity("legacy", "legacy", "legacy:0", 0, 1)
        self._maybe_infer()

    def _maybe_infer(self) -> None:
        if self.latest is None or self.pending is not None or self.active_token is not None:
            return
        if self.worker.busy:
            return
        if not self.instruction:
            self._fail("missing_instruction", "set_instruction must precede the first inference")
            return
        token = (self.generation, uuid4().hex)
        record = self.latest
        try:
            self.worker.submit(token, record.payload)
        except Exception as exc:  # noqa: BLE001
            self._handle_policy_exception(exc)
            return
        self.active_token = token
        self.inference_started = self.clock()
        self.wait_started = None
        self._state("INFER", request_id=token[1])

    def _replay_early(self) -> None:
        if not self.running or self.needs_reset or self.binding is None:
            return
        if not self.config.observation.require_identity:
            early, self.legacy_early = self.legacy_early, {}
            for port, (value, metadata) in early.items():
                self.observe(port, value, metadata)
            return
        early = self.early_parts.pop(self.binding, {})
        self.early_parts = {
            key: value
            for key, value in self.early_parts.items()
            if key.epoch not in self.retired_epochs
        }
        for port, (value, metadata) in early.items():
            self.observe(port, value, metadata)

    # -------------------------------------------------------------- inference
    def _profile_action_names(self) -> list[str]:
        profile = getattr(getattr(self.service, "policy", None), "profile", None)
        return list(getattr(profile, "action_names", ()) or ())

    def _apply_result(self, response: Any) -> None:
        if not isinstance(response, dict):
            self._fail("invalid_action", "policy result must be an object")
            return
        observation = self.latest
        plan = response.get("plan")
        if isinstance(plan, dict) and plan.get("plan_id") != self._last_plan_id:
            self._last_plan_id = plan.get("plan_id")
            self._last_plan = plan
            self._log(
                f"[rekep-dora] plan={plan.get('plan_id')} stages={plan.get('num_stages')} "
                f"source={plan.get('source')}"
            )
        action_values = response.get("action")
        names = response.get("action_names") or self._profile_action_names()
        intent = response.get("intent") if isinstance(response.get("intent"), dict) else {}
        done = bool(response.get("done") or response.get("finished"))

        if action_values is None:
            self.latest = None
            self._state("DONE" if done else "WAIT_OBSERVATION", done=done)
            if self.running:
                self.wait_started = self.clock()
            return

        vector = np.asarray(action_values, dtype=np.float64).reshape(-1)
        if vector.size != len(names) or not np.all(np.isfinite(vector)):
            self._fail("invalid_action", "policy returned invalid action vector")
            return
        action_id = uuid4().hex
        pending = PendingAction(
            action_id=action_id,
            observation=observation,
            sent_at=self.clock(),
            intent_type=str(intent.get("type", "")),
        )
        self.pending = pending
        self.latest = None

        metadata: dict[str, Any] = {}
        if observation is not None and observation.identity is not None:
            metadata.update(observation.identity.metadata())
        metadata.update(
            {
                "action_id": action_id,
                "chunk_id": action_id,
                "row_index": 0,
                "intent_type": str(intent.get("type", "")),
                "done": done,
            }
        )
        self._emit_port(
            self.config.outputs.action,
            {
                "values": [float(v) for v in vector],
                "names": list(names),
                "intent": intent,
                "done": done,
                "action_id": action_id,
            },
            metadata,
        )
        self._state(
            "WAIT_ACK",
            action_id=action_id,
            intent_type=str(intent.get("type", "")),
            done=done,
        )

    def tick(self) -> None:
        if self.closed or self.restart_required:
            return
        result = self.worker.poll()
        if result is not None:
            token, response, error = result
            if token == self.active_token and self.running and not self.failed and not self.needs_reset:
                self.active_token = None
                elapsed_ms = (
                    (self.clock() - self.inference_started) * 1000.0
                    if self.inference_started is not None
                    else 0.0
                )
                self.inference_started = None
                deadline = self.config.runtime.inference_deadline_ms
                if deadline > 0 and elapsed_ms > deadline:
                    self._fail("inference_timeout", "policy inference deadline exceeded")
                elif error is not None:
                    self._handle_policy_exception(error)
                else:
                    self._apply_result(response)
        if not self.running or self.failed or self.needs_reset:
            return
        now = self.clock()
        deadline = self.config.runtime.inference_deadline_ms
        if (
            self.active_token is not None
            and deadline > 0
            and self.inference_started is not None
            and (now - self.inference_started) * 1000.0 > deadline
        ):
            self._fail("inference_timeout", "policy inference deadline exceeded")
        elif (
            self.pending is not None
            and self.config.runtime.feedback_timeout_ms > 0
            and (now - self.pending.sent_at) * 1000.0 > self.config.runtime.feedback_timeout_ms
        ):
            self._fail("feedback_timeout", "environment action acknowledgement timed out")
        elif (
            self.wait_started is not None
            and self.config.runtime.observation_timeout_ms > 0
            and (now - self.wait_started) * 1000.0 > self.config.runtime.observation_timeout_ms
        ):
            self._fail("observation_timeout", "complete observation did not arrive before deadline")
        elif self.latest is not None:
            if self.worker.busy and self.active_token is None:
                if self.wait_started is None:
                    self.wait_started = now
            else:
                self._maybe_infer()

    # ------------------------------------------------------------------ misc
    def grasp_feedback(self, ok: bool) -> None:
        if self.closed:
            return
        try:
            self.service.report_grasp({"ok": bool(ok)})
        except Exception as exc:  # noqa: BLE001
            self._handle_policy_exception(exc)
            return
        if not self.failed:
            self._state(self.phase, grasp_ok=bool(ok))

    def result(self) -> None:
        self.running = False
        self.needs_reset = True
        self._invalidate()
        self._state("DONE")

    def close(self) -> None:
        self.running = False
        self._invalidate()
        self.closed = True
        close = getattr(self.worker, "close", None)
        if callable(close):
            close()


__all__ = [
    "DoraPolicyRuntime",
    "IDENTITY_KEYS",
    "Identity",
    "InferenceWorker",
    "ObservationRecord",
    "PendingAction",
]
