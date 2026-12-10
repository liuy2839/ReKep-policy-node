# 接入一个宿主（benchmark / 机器人 / 仿真）

策略本身不导入任何宿主 SDK。宿主只需要做两件事：把观测填成
`Observation`，把 `PolicyAction.values` 映射回自己的动作向量。下面用伪代码
说明，不依赖具体 benchmark。

## 1. 进程内嵌入

```python
from rekep_policy import build_policy, load_config, Observation

policy = build_policy(load_config("configs/policy.yaml"), assume_grasp_success=False)
policy.reset_episode()
policy.set_instruction(instruction)

while not done:
    obs = Observation(
        state=host.state_vector(),
        state_names=host.state_names(),        # 与 profile 的前缀一致
        scene_objects=host.scene_objects(),    # 可选；与 keypoints 二选一
        images=host.images(),                  # 可选，DINOv2/VLM 需要
    )
    action = policy.act(obs)
    if action.values is not None:
        host.apply(action.values, names=action.names)
    if action.intent.get("type") == "close_gripper":
        policy.report_grasp(host.grasped())
    done = action.done
```

要点：

- `profile` 的 `action_names` 必须与 `host.apply` 期望的分量名逐字一致；
  不一致时 `compose_*_action` 会留下未控制分量，行为不会报错但会跑偏。
- `assume_grasp_success=True`（默认）适合宿主没有抓取反馈、且希望闭合后立即
  推进的场景；有反馈时用 `False` + `report_grasp`。
- `policy.act` 返回 `None` 动作（`intent.type == "waiting"`）表示本帧无指令，
  保持上一帧即可。
- 未传 `reset_joint_pos` 时，执行器会在首帧按观测里的 `arm_joint_state.*`
  维度自适应；需要指定固定 reset 姿态时传 `build_policy(..., reset_joint_pos=...)`
  或设 `REKEP_RESET_JOINT_POS`。
- 观测/动作的四元数顺序默认 **xyzw**；宿主用 wxyz 时设
  `REKEP_QUAT_CONVENTION=wxyz`（或配置 `execution.quat_convention`），不要自己
  预转换——求解器边界会统一处理。

## 2. 经 HTTP 接入

宿主持有策略进程的地址即可，不需要 Python 同进程：

```text
POST /v1/reset   {"instruction": "..."}
POST /v1/act     <Observation JSON>
POST /v1/report_grasp {"ok": true}
```

一次 `act` 的响应：

```json
{
  "action": [0.45, -0.05, 0.60, 0.0, 0.0, 0.0, 1.0, -1.0],
  "action_names": ["ee_pose.0", "...", "gripper.0"],
  "intent": {"type": "cartesian", "pose7": [0.45, -0.05, 0.60, 0.0, 0.0, 0.0, 1.0], "gripper": "open"},
  "done": false,
  "plan": {"plan_id": "plan_...", "num_stages": 3, "source": "vlm"}
}
```

大图用 `{"npy_b64": "..."}` 上传，避免 JSON 数组膨胀（见 `schema.py`）。

## 3. 替换任意一层

| 层 | 协议 | 典型替换 |
| --- | --- | --- |
| 感知 | `keypoints(obs) -> snapshot`，可选 `world_state(obs, snapshot)` | 自己的关键点跟踪器 |
| 规划 | `plan(instruction, snapshot) -> plan` | 固定计划、缓存、另一个 VLM |
| 执行 | `start_episode(plan, snapshot)` / `step(world) -> intent` | 另一套求解器/运动学 |
| IK | `solve_ik_result(pose_homo, ...)` | 机器人 SDK 的 IK |

`build_policy(...)` 之后直接替换属性即可：

```python
policy = build_policy(config)
policy.perception = MyTracker()
policy.planner = MyPlanner()
```

## 4. 与 benchmark 的边界

- 本仓不注册 dora 端口、不实现 Forge `PolicyCommand`、不读 benchmark 配置。
- benchmark 侧只需一个薄宿主：订阅自己的观测 → 调 `act` → 发布动作。
- 这样策略可以同时被仿真、真机和 benchmark 复用；升级策略不影响 benchmark
  协议，反之亦然。
