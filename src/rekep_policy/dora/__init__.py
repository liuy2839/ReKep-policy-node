"""ReKep 策略的 Dora 对接层（可选依赖，核心策略模块不导入 dora/forge）。

- ``config``：``policy.yaml`` 的 ``dora:`` 段（端口映射、观测装配、同步/超时）
- ``messages``：Arrow / Forge 消息编解码与通用 JSON 回退
- ``runtime``：观测装配、生命周期状态机、单后台推理与错误上报
- ``main``：Dora 事件循环与 CLI（``python -m rekep_policy dora``）
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
