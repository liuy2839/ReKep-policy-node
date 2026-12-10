"""HTTP 推理节点的最小客户端。

先启动：``python -m rekep_policy serve --port 8080``
"""

from __future__ import annotations

import json
import urllib.request

BASE = "http://127.0.0.1:8080"


def call(method: str, path: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        BASE + path, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read().decode("utf-8"))


def observation() -> dict:
    return {
        "state": [0.45, -0.05, 0.60, 0.0, 0.0, 0.0, 1.0, -1.0]
        + [0.0] * 7,
        "state_names": [f"ee_pose.{i}" for i in range(7)]
        + ["gripper.0"]
        + [f"arm_joint_state.{i}" for i in range(7)],
        "scene_objects": json.load(open("examples/scene_objects.json", encoding="utf-8")),
    }


def main() -> None:
    print(call("GET", "/health"))
    print(call("POST", "/v1/reset", {"instruction": "pick the red cube and place it in the blue region"}))
    for step in range(20):
        result = call("POST", "/v1/act", observation())
        print(step, result["intent"], result["done"])
        if result["intent"].get("type") == "close_gripper":
            call("POST", "/v1/report_grasp", {"ok": True})
        if result["done"]:
            break


if __name__ == "__main__":
    main()
