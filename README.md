# rekep-policy-node

一个可独立调用、独立运行的 ReKep 策略节点：输入观测，输出动作。

节点自带 VLM 约束生成、AST 安全沙箱、子目标/路径求解与可选的 MuJoCo 运行器。
核心算法层不依赖 dora / Forge / benchmark；既可以嵌入宿主进程作为算法接口，
也可以作为 HTTP 推理节点或 Dora 数据流节点单独启动。

| 调用方式 | 入口 | 适用场景 |
| --- | --- | --- |
| Python 嵌入 | `build_policy(config).act(observation)` | 宿主已有仿真/机器人循环 |
| HTTP 推理节点 | `python -m rekep_policy serve` | 跨语言、跨进程、远程调用 |
| Dora 对接 | `python -m rekep_policy dora --config configs/policy.yaml` | 被 Dora 数据流拉起推理（Forge/通用 JSON 端口可配） |
| 独立仿真 | `python -m rekep_policy run` | 不接任何 benchmark，直接验证策略 |
| 只推理 | `python -m rekep_policy plan` | 生成/检查约束计划，不执行 |

## 架构

```text
                ┌──────────────────────────────────────────┐
Observation ──► │ perception  关键点 / 物体中心 / 世界状态  │
                ├──────────────────────────────────────────┤
                │ planner     模板 / VLM / 缓存回放 + 沙箱  │
                ├──────────────────────────────────────────┤
                │ executor    子目标求解 → 路径求解 → 状态机 │
                ├──────────────────────────────────────────┤
                │ profile     动作命名映射 / ee 或 joint     │
                └──────────────────────────────────────────┘
                                   │
                                   ▼
                              PolicyAction
                    （按 profile 排序的动作向量 + 语义 intent）
```

- **感知**：`scene_objects`（物体位姿 → 中心关键点）或 `dino`（RGB + depth →
  DINOv2 关键点）。
- **规划**：模板规划离线可用；配置 VLM 后由视觉语言模型生成 ReKep 约束程序；
  也支持从固定计划目录回放。
- **执行**：参考实现的分阶段子目标/路径求解器（子目标带约束校验与多起点重试），
  步进式状态机每帧至多产出一个动作；安全层会过滤非法位姿、低空和障碍物附近的动作。
  没有真实 path 约束时（如模板计划）走确定性的"抬起—平移—落下"路径，只有约束
  确实随位置变化时才调用随机路径优化——后者在无约束下会绕路，且耗时不可控。
- **独立仿真**：`src/rekep_policy/sim/` 提供一个 MuJoCo Franka Panda 宿主，
  用来在没有任何 benchmark 的情况下跑完整 episode。

## 安装

```bash
# 只做模板规划 / 场景物体感知
pip install -e .

# 参考求解器（subgoal/path）
pip install -e ".[solver]"

# VLM 约束生成
pip install -e ".[vlm]"

# DINOv2 视觉感知
pip install -e ".[dino]"

# Dora 对接（Forge 消息 + Arrow；forge-msgs 需要 Python ≥ 3.11）
pip install -e ".[dora]"

# 独立 MuJoCo 运行器（Linux headless 还需系统库 libEGL.so.1）
pip install -e ".[sim]"

# 全量
pip install -e ".[all]"
```

Python ≥ 3.10。参考求解器依赖 `numba`；MuJoCo 的 SDF/碰撞点还依赖
`open3d` + `trimesh`。DINOv2 需要本地 repo 与权重（见环境变量）。

`configs/`、`assets/`、`third_party/rekep-ref/` 随源码提供，因此按可编辑安装
（`pip install -e .`）或直接在仓库内运行；若把 wheel 装到别处，需要用
`REKEP_POLICY_CONFIG`、`REKEP_REF_RUNTIME` 等变量自行指向这些文件。

## 快速开始

```bash
# 0) 配置/动作维度自检 + 依赖体检
python -m rekep_policy info
python -m rekep_policy doctor

# 1) 只生成计划（不需要 MuJoCo）
python -m rekep_policy plan -i "pick the red cube and place it in the blue region" \
    --scene-objects examples/scene_objects.json --full

# 2) 配了 VLM key 后用 VLM 生成约束
export REKEP_VLM_API_KEY=...
export REKEP_VLM_BASE_URL=https://api.example.com/v1
export REKEP_VLM_MODEL=your-vision-model
python -m rekep_policy plan -i "stack the red cube on the blue cube" \
    --scene-objects examples/scene_objects.json --source vlm

# 3) 在 MuJoCo 里独立跑一集
python -m rekep_policy run -i "pick the red cube and place it in the blue region"

# headless 且没有 EGL/OSMesa 时：关闭视频即可完全不碰 GL
MUJOCO_GL=disable python -m rekep_policy run -i "pick the red cube and place it in the blue region" --no-video

# 4) 启动 HTTP 推理节点
python -m rekep_policy serve --host 127.0.0.1 --port 8080

# 5) Dora 对接：离线校验配置（不连 dora / 不建模型）
python -m rekep_policy dora --config configs/policy.yaml --check-config
# 在 Dora 数据流里被拉起推理（见 examples/dora_dataflow.yaml）
python -m rekep_policy dora --config configs/policy.yaml
```

## Python 接口

```python
import numpy as np
from rekep_policy import build_policy, load_config, Observation

policy = build_policy(load_config())
policy.set_instruction("pick the red cube and place it in the blue region")

obs = Observation(
    state=np.array([...]),          # 宿主状态向量
    state_names=["ee_pose.0", ...], # 与 state 等长
    scene_objects=[
        {"name": "red_cube", "type": "rigid", "position": [0.45, -0.15, 0.025],
         "quat_wxyz": [1, 0, 0, 0]},
        {"name": "region_blue", "type": "geometry", "position": [0.62, 0.20, 0.006],
         "quat_wxyz": [1, 0, 0, 0]},
    ],
)
action = policy.act(obs)            # PolicyAction(values, names, intent, done)
print(action.values, action.intent)
```

时序：

1. 第一次 `act()`：感知 → 规划（模板/VLM）→ 执行器 `start_episode` → 返回第一个
   动作或 `None`（求解中）。
2. 之后每帧 `act()`：返回一个 Cartesian 位姿 + 夹爪意图，或 `close_gripper` /
   `open_gripper` / `None`。
3. 宿主执行完 `close_gripper` 后，若构造时 `assume_grasp_success=False`，调用
   `policy.report_grasp(ok)`；默认 True 时策略按成功推进（适合没有抓取反馈的宿主）。
4. `action.done` 为真后保持位姿即可结束 episode。

## 观测 / 动作契约

### 观测（`Observation`）

| 字段 | 必需 | 说明 |
| --- | --- | --- |
| `state` + `state_names` | 是 | 宿主状态向量；profile 按名字取末端位姿/关节 |
| `scene_objects` | 二选一 | `{name, type, position, quat_wxyz}`；`type=rigid` 为可动物体 |
| `keypoints` | 二选一 | 直接给出世界系关键点 `[[x,y,z], ...]` |
| `images` / `depths` / `camera_info` | DINOv2 时必需 | RGB、深度、相机内参/外参 |
| `is_grasping` | 否 | 抓取状态（由宿主判断） |

四元数顺序由 `execution.quat_convention` 指定，默认 **xyzw**（与 MuJoCo 一致）；
观测与动作使用同一顺序，策略在求解器边界统一转成 xyzw 再转回。位置单位米、
world 系。宿主用 wxyz 时设 `REKEP_QUAT_CONVENTION=wxyz`。

### 动作（`PolicyAction`）

- `values`：按 profile `action_names` 排序的 `float` 向量。
- `intent`：底层语义，便于宿主做安全层/日志：
  `{"type": "cartesian", "pose7": [...], "gripper": "open|close|hold"}`、
  `{"type": "close_gripper"}`、`{"type": "open_gripper"}`、`{"type": "waiting"}`、
  `{"type": "done"}`。
- `done`：本 episode 是否结束。

`configs/profiles/franka_panda_ee.json` 是独立仿真的 8 维映射：
`[x,y,z,qx,qy,qz,qw,gripper]`，gripper `-1=开 / +1=闭`。
`configs/profiles/arx_x5_ee.example.json` 给出一个双臂 ee 映射示例，便于换成
其他机器人时对照字段（只是动作命名，不包含任何 benchmark 代码）。

## HTTP 协议

```text
GET  /health                 → 版本、profile、action_names、plan_source
POST /v1/reset               {instruction?}            开始新 episode
POST /v1/instruction         {instruction}             设置任务
POST /v1/act                 Observation JSON → {action, action_names, intent, done, plan}
POST /v1/plan                {instruction, observation} → {plan, summary}（不改执行状态）
POST /v1/report_grasp        {ok}                      闭合夹爪后的抓取反馈
GET  /v1/state               → 最近计划 / 阶段事件 / last_intent
```

大数组可写成 `{"npy_b64": "..."}`（`np.save` 的 base64），避免 JSON 膨胀。
`examples/http_client.py` 是一个最小客户端。

服务端一个进程只持有一个策略实例，请求用锁串行化；需要并行请启动多个进程。

## Dora 对接

`src/rekep_policy/dora/` 是策略与 Dora 数据流之间的可选对接层；端口名、观测映射、
同步模式和超时都在现有 `configs/policy.yaml` 的 `dora:` 段配置，不绑定任何
benchmark。其余核心策略模块仍不导入 dora / forge / benchmark。

| 方向 | 默认端口 | 消息 |
| --- | --- | --- |
| 入 | `policy_command` | Forge `PolicyCommand` 或 JSON：`start / set_instruction / reset_scene / reset / pause / resume / stop / describe` |
| 入 | `proprio_state` | Forge `JointState`（`name` + `position`）或通用数值数组/JSON |
| 入 | `image/*` / `depth/*` / 附加观测端口 | 按 `dora.inputs` 映射到 `Observation.images` / `depths` / `scene_objects` 等 |
| 入 | `grasp_feedback` | `{"ok": bool}`；`assume_grasp_success=false` 时回告抓取结果 |
| 入 | `tick` | 心跳，驱动推理结果轮询与超时检查 |
| 入 | `benchmark_result` | 回合结束信号（`exit_on_result` 控制是否退出） |
| 出 | `action` | 默认 Forge `JointCommand`（`name/position` 按 profile），无 forge-msgs 回退 JSON |
| 出 | `policy_state` | JSON：状态机相位、身份、计划摘要、动作 id |
| 出 | `policy_error` | JSON：错误码/消息/身份；策略失败后停发动作 |
| 出 | `policy_command_status` | 命令回执（Forge `PolicyCommandStatus`），含 `describe` 握手契约 |

- **被数据流拉起**：`args: -m rekep_policy dora --config configs/policy.yaml`
  （也可用已安装的 `rekep-policy-node dora ...`）。
- **观测驱动**：配置的状态 + 相机/深度/附加端口收齐才算一帧，一帧至多推理一次、
  产出一个动作；推理在单后台线程执行，不阻塞事件循环。
- **同步模式**：`legacy_lockstep`（下一帧完整观测隐式确认上一动作）或
  `correlated_observation`（按 `episode_id/epoch/obs_id/step_id/instruction_version`
  严格对齐并校验 `last_action_id`）。跨端口乱序到达的观测在 reset 绑定身份后回放。
- **抓取反馈**：默认 `assume_grasp_success: true`（无反馈宿主）；置 `false` 后由
  `grasp_feedback` 端口回告，或由后续观测携带。
- **输出格式**：`dora.outputs.action_format` 为 `auto` / `joint_command` / `json` / `array`。
- 完整字段与协议见 [configs/policy.yaml](configs/policy.yaml)、
  [examples/dora_dataflow.yaml](examples/dora_dataflow.yaml) 与
  [docs/integration.md](docs/integration.md)。

## 配置

[`configs/policy.yaml`](configs/policy.yaml) 分四块：

| 块 | 关键字段 |
| --- | --- |
| `policy` | `instruction`、`plan_source`（auto/template/vlm/cache）、`profile` |
| `perception` | `backend`（scene_objects/dino）、相机话题、状态分量前缀 |
| `execution` | 姿态模式、采样预算、到位判据、阶段预算、执行节奏 |
| `sim` | 场景 XML、分辨率、最大帧数、视频输出、工作空间 |

环境变量覆盖（部署时不改文件）：

| 变量 | 作用 |
| --- | --- |
| `REKEP_POLICY_CONFIG` | 默认配置文件路径 |
| `REKEP_PLAN_SOURCE` | `template` / `vlm` / `cache` / `auto` |
| `REKEP_PERCEPTION` | `scene_objects` / `dino` |
| `REKEP_ORIENTATION_MODE` | `current` / `downward` / `solver` / `grasp_solver`（`downward` 要求垂直姿态可达；低处目标建议用默认 `current`） |
| `REKEP_QUAT_CONVENTION` | 宿主观测/动作的四元数顺序：`xyzw`（默认）/ `wxyz` |
| `REKEP_SUBGOAL_RETRIES` / `REKEP_SUBGOAL_TOL` | 子目标求解重试次数（默认 4）/ 约束容差（默认 0.02 m） |
| `REKEP_DEBUG_SUBGOAL` / `REKEP_DEBUG_PATH` | 设为 `1` 打印每阶段子目标/约束违反量与路径控制点 |
| `REKEP_MAX_JOINT_JUMP` | 仿真宿主拒收关节空间跳变超过该值（默认 1.5 rad）的 IK 解 |
| `REKEP_ARTIFACT_DIR` | overlay、视频、VLM trace 输出目录 |
| `REKEP_PLAN_CACHE` | 固定计划回放目录（跳过 VLM） |
| `REKEP_REF_RUNTIME` | 用外部参考运行时替代随包 `third_party/rekep-ref` |
| `REKEP_VLM_API_KEY` / `REKEP_VLM_BASE_URL` / `REKEP_VLM_MODEL` | VLM |
| `REKEP_VLM_TEXT_ONLY` | `1` 时去掉图像分块（纯文本 VLM） |
| `REKEP_DINOV2_REPO` / `REKEP_DINOV2_WEIGHTS` / `REKEP_DINOV2_MODEL` | 本地 DINOv2 |
| `REKEP_GRASP_DEPTH` / `REKEP_MAX_STAGES` / `REKEP_STAGE_FRAME_BUDGET` 等 | 执行器默认值（YAML 未写时生效） |

## 目录

```text
src/rekep_policy/
├── policy.py          步进策略核心（无宿主依赖）
├── planner.py         模板 / VLM / 缓存计划 + AST 沙箱
├── executor.py        子目标/路径求解与执行状态机
├── perception.py      DINOv2 关键点提议（纯函数）
├── scene_perception.py scene_objects / depth-dino 感知适配
├── profile.py         动作命名映射与 IK 接口
├── factory.py         装配（唯一决定默认实现的地方）
├── schema.py          Observation / PolicyAction
├── config.py          YAML 配置
├── ik.py              StubIK / ObjectIK
├── server.py          HTTP 推理节点
├── cli.py             info / doctor / plan / run / serve / dora
├── dora/              可选 Dora 对接子包（不导入 benchmark）
│   ├── config.py      policy.yaml 的 dora: 段（端口/观测映射/同步/超时）
│   ├── messages.py    Arrow / Forge 消息编解码与通用 JSON 回退
│   ├── runtime.py     观测装配、生命周期、单后台推理与错误上报
│   └── main.py        Dora 事件循环与 CLI
└── sim/               MuJoCo 环境、运行器、成功判定
third_party/rekep-ref/ 随包的参考算法模块（MIT）
configs/               policy.yaml（含 dora: 段）+ 机器人 profile
assets/franka-panda/   MuJoCo 场景（Menagerie）
examples/              HTTP / MuJoCo / Dora 数据流示例
tests/                 纯逻辑测试（不依赖 MuJoCo/权重）
```

## 测试

```bash
pip install -e ".[dev]"
pytest -q
```

覆盖：沙箱白名单、模板计划与目标选择、计划缓存、路径插值兜底、姿态投影、
region 关键词、策略状态机、执行器抓取→释放时序、HTTP 服务的 plan/health，
以及 Dora 配置校验、Forge/JSON 消息编解码、生命周期与身份对齐、超时与错误上报。

MuJoCo 与 DINOv2 相关路径标记为可选；完整仿真冒烟：

```bash
pip install -e ".[sim]"
python -m rekep_policy run -i "pick the red cube and place it in the blue region" --no-video
```

## PAOS Node 打包

Node 登记文件见 `node.json`（`operator-rekep-policy` / `0.1.0` / `linux` /
`x86_64` / `directory_tar_gz`）。在 Linux x86_64 环境（如 WSL Ubuntu 或 Linux
服务器）准备 Python 3.11+ 构建环境后执行：

```bash
python3 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -e ".[dora]" pyinstaller
bash scripts/build_bundle.sh
```

Windows 无法直接构建 Linux Node，可在 WSL Ubuntu 或 Linux 服务器中执行上述命令；
若仓库位于 Windows 盘且已有 Windows `.venv`，建议将 Linux 虚拟环境建在仓库外，
并用 `REKEP_NODE_PYTHON=/path/to/venv/bin/python bash scripts/build_bundle.sh`
指定解释器。目标运行环境较旧（如 Ubuntu 24.04）时，应在同代 glibc 或容器中构建。

脚本会用 PyInstaller 生成自带 Python、Dora/Forge 依赖和配置数据的目录包，运行包内
`--check-config` 自检并校验归档布局，输出到：

```text
dist/release/operator-rekep-policy-0.1.0-linux-x86_64.tar.gz
dist/release/operator-rekep-policy-0.1.0-linux-x86_64.tar.gz.sha256
```

更新版本时同步修改 `pyproject.toml` 与 `node.json` 的版本、制品 ID 和 `bundle`
路径；已发布版本不可覆盖。可用 `REKEP_NODE_PYTHON` 指定现有构建解释器，或用
`REKEP_NODE_BUNDLE_OUTPUT_DIR` 指定其他输出目录。PAOS 平台页面上传与审核步骤见平台
`node-registration.md` 文档；页面登记不需要上传 `node.json`。

## 边界

- 本仓不包含任何 benchmark 适配代码。宿主只需把观测填成 `Observation`，
  再把 `PolicyAction.values` 映射回自己的动作向量（见
  [docs/integration.md](docs/integration.md)）。
- Dora 对接在 `src/rekep_policy/dora/` 子包中：端口名、观测通道与状态名全部可配，
  不硬编码任何 benchmark 的相机/动作/状态布局；核心策略模块的 AST 边界测试保证
  它们不导入 dora / forge / benchmark，Dora 子包也单独检查不导入 benchmark。
- 仿真运行器是验证手段，不是策略的一部分；真机只需实现观测/动作两端映射。
- `third_party/rekep-ref` 是随仓库固定版本的参考算法，不自动跟随外部更新；
  升级见 [third_party/rekep-ref/UPSTREAM.md](third_party/rekep-ref/UPSTREAM.md)。
