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

## 3. 经 Dora 数据流接入

Dora 对接在 `src/rekep_policy/dora/` 子包中，配置写在现有 `configs/policy.yaml`
的 `dora:` 段；不绑定任何 benchmark。示例数据流见
[examples/dora_dataflow.yaml](../examples/dora_dataflow.yaml)。

```bash
pip install -e ".[dora]"
python -m rekep_policy dora --config configs/policy.yaml --check-config
# dataflow.yaml 中由数据流拉起推理：
#   args: -m rekep_policy dora --config configs/policy.yaml
```

### 端口

| 方向 | 默认端口 | 消息与语义 |
| --- | --- | --- |
| 入 | `policy_command` | Forge `PolicyCommand` 或 JSON；命令：`start / set_instruction / reset_scene / reset / pause / resume / stop / describe` |
| 入 | `proprio_state` | Forge `JointState(name, position)` 或通用数值数组/JSON |
| 入 | `image/<cam>` | 默认不启用；在 `inputs.images` 配 `Dora 端口: Observation.images 主题` |
| 入 | `depth/<cam>` | 默认不启用；在 `inputs.depths` 配置，深度编码 `32FC1`/`16UC1` |
| 入 | `extras` | 在 `dora.inputs.extras` 配 `Dora 端口: scene_objects/keypoints/camera_info/is_grasping/metadata`；默认 `configs/policy.yaml` 启用 `scene_objects`（配合默认场景物体感知） |
| 入 | `grasp_feedback` | `{"ok": bool}`；`assume_grasp_success: false` 时回告抓取结果 |
| 入 | `tick` | 心跳；驱动超时检查与结果轮询（完全观测到达时即触发推理，不依赖 tick） |
| 入 | `benchmark_result` | 回合结束信号；`exit_on_result` 决定是否退出事件循环 |
| 出 | `action` | 默认 Forge `JointCommand`（`name=profile.action_names`, `mode=position`, `position=...`）；无 forge-msgs 或 `action_format=json/array` 时回退 |
| 出 | `policy_state` | 单行 JSON：`state`（`READY/WAIT_RESET/WAIT_OBSERVATION/INFER/WAIT_ACK/DONE/ERROR/...`）、身份、计划摘要、`action_id` |
| 出 | `policy_error` | 单行 JSON：`code`、`message`、身份；失败后停发动作 |
| 出 | `policy_command_status` | 命令回执（Forge `PolicyCommandStatus`）；`describe` 返回动作/状态/相机契约 |

所有端口名、图像/深度/附加观测映射、状态分量名、输出格式都在
[configs/policy.yaml](../configs/policy.yaml) 的 `dora:` 段配置；策略算法参数
也在同一份 YAML 里（核心 `load_config` 忽略 `dora:` 段）。

### 观测与状态

- 状态分量名：`observation.state_names` 为空时使用 Forge `JointState.name`；
  非空时要求输入 `name` 与之逐字一致（通用向量则按该列表命名）。
- 每帧需要收齐：`proprio_state` + `inputs.images` + `inputs.depths` + `inputs.extras`
  中声明的全部端口。缺端口不会触发推理。
- 状态里的末端位姿前缀/关节前缀由策略配置 `perception.ee_pose_prefix` /
  `perception.arm_prefix` 读取；与宿主命名不一致时改策略 YAML，而不是改节点代码。
- `PolicyCommand.inputs_json` 可顺带携带 `instruction`、`context` 以及静态观测字段
  （`scene_objects/keypoints/camera_info/is_grasping/metadata` 或 `observation` 对象）。

### 生命周期与同步模式

命令语义与 Forge 策略节点一致：

```text
start → set_instruction(instruction) → reset_scene → 每帧完整观测 → action ...
```

- `set_instruction` 后需要 `reset_scene` 才接收观测；`reset_scene` 保持运行态，
  `reset` 会回到 READY（需再次 `start`）。
- `pause / resume / stop` 都会作废旧推理结果；legacy 模式禁止 `pause`（无法区分
  旧帧），严格模式要求 `resume` 后先做一次新身份 `reset_scene`。
- `describe` 无副作用，返回握手契约（`protocol_version=policy.handshake/v1`）。
- **legacy_lockstep**（默认）：无身份元数据，下一帧完整观测隐式确认上一动作；
  要求每端口按序、每步一条消息。动作元数据附本地生成的合成身份。
- **correlated_observation**：观测/命令元数据携带
  `episode_id, epoch, obs_id, step_id, instruction_version`；每帧动作元数据回带
  源观测身份 + `action_id/chunk_id/row_index`，下一帧必须携带匹配的
  `last_action_id`。跨端口乱序到达的观测按身份缓存，reset 绑定身份后回放；
  旧 epoch 与重复帧被丢弃；缺失/错误确认上报 `invalid_feedback`。
- 抓取反馈：`assume_grasp_success: true` 时闭合夹爪后直接推进；设为 `false` 时宿主
  执行完闭合动作后向 `grasp_feedback` 发 `{"ok": true/false}`。
- 输出动作格式：`outputs.action_format` 为 `auto`（有 forge-msgs 发 `JointCommand`，
  否则回退 JSON）、`joint_command`、`json` 或 `array`。

### 失败与超时

- 单次策略 `step` 在后台线程执行；超时（`inference_deadline_ms`）、动作后等待下一帧
  （`feedback_timeout_ms`）、reset 后等待首帧（`observation_timeout_ms`）都会触发
  `policy_error`（0 表示关闭该检查）。
- 非法输入、缺失身份、错误确认、策略 `PolicyError` 都发 `policy_error` 并停止发动作；
  节点保持存活，等待 `STOP` 或 `benchmark_result` 以便宿主收尾。

## 4. 替换任意一层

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

## 5. 与 benchmark 的边界

- 核心策略模块（`src/rekep_policy/` 除 `dora/` 子包外）不注册 dora 端口、不实现
  Forge `PolicyCommand`、不读 benchmark 配置（`tests/test_factory.py` 有 AST 检查）。
- Dora 对接子包 `src/rekep_policy/dora/` 只实现通用传输协议，端口名/观测通道/状态名
  全部配置化，并有单独的 AST 检查确保不导入 benchmark；宿主侧只需按自己的端口名填
  `configs/policy.yaml` 的 `dora:` 段，不需要改对接层代码。
- benchmark 侧只需一个薄宿主：把观测发到策略节点端口 → 收 `action` 执行。
- 这样策略可以同时被仿真、真机和 benchmark 复用；升级策略不影响 benchmark
  协议，反之亦然。
