"""Dora 对接入口：CLI、事件循环与出站编码（``python -m rekep_policy dora``）。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Callable, Sequence

from ..config import load_config
from ..profile import load_robot_profile
from ..server import PolicyService

from .config import DEFAULT_POLICY_CONFIG, DoraNodeConfig
from .messages import (
    decode_bool,
    decode_policy_command,
    encode_action,
    encode_command_status,
    encode_json,
)
from .runtime import DoraPolicyRuntime


def _print_log(message: str) -> None:
    print(message, flush=True)


def build_service(
    config: DoraNodeConfig,
    *,
    log: Callable[[str], None] = _print_log,
) -> PolicyService:
    policy_config = load_config(config.policy_config)
    log(
        f"[rekep-dora] policy config: {policy_config.summary()} "
        f"assume_grasp_success={config.assume_grasp_success}"
    )
    return PolicyService(
        policy_config,
        log=log,
        assume_grasp_success=config.assume_grasp_success,
    )


def check_config(config: DoraNodeConfig) -> dict[str, Any]:
    """离线自检：加载 Dora 配置 + 策略配置 + 机器人 profile，不建模型/不连 Dora。"""
    policy_config = load_config(config.policy_config)
    profile = load_robot_profile(policy_config.profile)
    return {
        "policy_id": config.policy_id,
        "policy_type": "rekep",
        "valid": True,
        "policy_config": str(config.policy_config),
        "profile": str(policy_config.profile),
        "action_space": profile.action_space,
        "action_names": list(profile.action_names),
        "plan_source": policy_config.resolve_plan_source(),
        "perception": policy_config.perception.backend,
        "synchronization": config.observation.synchronization,
        "assume_grasp_success": config.assume_grasp_success,
        "inputs": {
            "tick": config.inputs.tick,
            "command": config.inputs.command,
            "state": config.inputs.state,
            "result": config.inputs.result,
            "grasp_feedback": config.inputs.grasp_feedback,
            "images": dict(config.inputs.images),
            "depths": dict(config.inputs.depths),
            "extras": dict(config.inputs.extras),
        },
        "outputs": {
            "action": config.outputs.action,
            "action_format": config.outputs.action_format,
            "state": config.outputs.state,
            "error": config.outputs.error,
            "status": config.outputs.status,
        },
    }


def run_node(
    config: DoraNodeConfig,
    *,
    node: Any = None,
    service: Any = None,
    log: Callable[[str], None] = _print_log,
    clock: Callable[[], float] | None = None,
) -> int:
    """运行 Dora 事件循环；``node`` / ``service`` 可注入以便单测。"""
    if service is None:
        service = build_service(config, log=log)
    if node is None:
        from dora import Node

        node = Node()

    outputs = config.outputs

    def emit(port: str, payload: Any, metadata: dict[str, Any]) -> None:
        if port == outputs.action:
            value = encode_action(
                payload["values"],
                payload["names"],
                outputs,
                emit_chunk_end=config.emit_chunk_end,
                chunk_end_sentinel=config.chunk_end_sentinel,
            )
        elif port == outputs.status:
            value = encode_command_status(payload)
        else:
            value = encode_json(payload)
        node.send_output(port, value, metadata)
        if port == outputs.state and isinstance(payload, dict):
            state = payload.get("state")
            if state is not None:
                log(f"[rekep-dora] state={state}")
        elif port == outputs.error and isinstance(payload, dict):
            code = payload.get("code")
            if code is not None:
                message = payload.get("message") or ""
                print(f"[rekep-dora] error={code} {message}", file=sys.stderr, flush=True)

    runtime_kwargs: dict[str, Any] = {"log": log}
    if clock is not None:
        runtime_kwargs["clock"] = clock
    runtime = DoraPolicyRuntime(config, service, emit, **runtime_kwargs)

    rc = 0
    try:
        for event in node:
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "STOP":
                break
            if kind == "ERROR":
                runtime.fail_input("transport_error", "Dora transport reported an error")
                rc = 1
                break
            if kind != "INPUT":
                continue
            port = event.get("id")
            metadata = event.get("metadata") or {}
            try:
                if port == config.inputs.command:
                    command = decode_policy_command(event.get("value"))
                    runtime.command(
                        command["policy_id"],
                        command["command"],
                        command["inputs"],
                        request_id=command.get("request_id", ""),
                    )
                elif port == config.inputs.state:
                    runtime.observe(port, event.get("value"), metadata)
                elif (
                    port in config.inputs.images
                    or port in config.inputs.depths
                    or port in config.inputs.extras
                ):
                    runtime.observe(port, event.get("value"), metadata)
                elif config.inputs.grasp_feedback and port == config.inputs.grasp_feedback:
                    runtime.grasp_feedback(decode_bool(event.get("value")))
                elif port == config.inputs.result:
                    runtime.result()
                    if config.runtime.exit_on_result:
                        break
                elif port == config.inputs.tick:
                    pass
                # 未声明的附加输入（心跳/预留端口）忽略
                runtime.tick()
            except Exception as exc:  # noqa: BLE001 - 单个非法负载不能打死事件循环
                runtime.fail_input(
                    "invalid_input", f"invalid input payload ({type(exc).__name__})"
                )
                rc = 1
            if runtime.failed:
                rc = 1
    finally:
        runtime.close()
    return rc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rekep-policy-node dora", description="ReKep policy Dora integration"
    )
    parser.add_argument(
        "--config",
        "-c",
        default=os.environ.get("REKEP_POLICY_CONFIG") or str(DEFAULT_POLICY_CONFIG),
        help=f"策略 YAML（默认 {DEFAULT_POLICY_CONFIG}，Dora 选项在其中的 dora: 段）",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="离线校验配置与 profile，不加载模型/不连接 Dora",
    )
    args = parser.parse_args(argv)
    try:
        config = DoraNodeConfig.load(args.config)
        if args.check_config:
            print(json.dumps(check_config(config), ensure_ascii=False, indent=2))
            return 0
        return run_node(config, log=_print_log)
    except (ValueError, OSError, ImportError) as exc:
        print(
            f"ReKep Dora startup failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
