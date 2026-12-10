"""MuJoCo 独立环境的关键回归：home keyframe 与 IK 无副作用。

这两个问题都曾在真实 episode 里造成严重故障：
- qpos0 全 0 是手臂竖直的奇异构型，IK 几乎解不出桌面目标；
- IK 评估会临时改 qpos，不恢复就等于"规划时把机器人瞬移"。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from rekep_policy.sim.env import MujocoReKepEnv  # noqa: E402

SCENE = Path(__file__).resolve().parents[1] / "assets" / "franka-panda" / "tabletop_panda.xml"


@pytest.fixture()
def env():
    env = MujocoReKepEnv(
        SCENE,
        height=64,
        width=64,
        bounds_min=(0.10, -0.50, 0.0),
        bounds_max=(0.85, 0.45, 1.20),
        record_frames=False,
    )
    yield env
    env.close()


def test_reset_uses_home_keyframe(env):
    q = env.get_arm_joint_postions()
    assert not np.allclose(q, 0.0), "reset 落到了奇异的全 0 构型"
    assert np.allclose(env.reset_joint_positions(), q)


def test_ik_does_not_mutate_simulation_state(env):
    q_before = env.get_arm_joint_postions().copy()
    pos_before = env.data.site_xpos[env.pinch_id].copy()
    try:
        env.ik((0.30, 0.0, 0.35), env.target_rot, seed=q_before)
    except RuntimeError:
        pass  # 是否可达不重要，重要的是状态不能变
    assert np.allclose(env.get_arm_joint_postions(), q_before)
    assert np.allclose(env.data.site_xpos[env.pinch_id], pos_before)


def test_grasp_does_not_accumulate_body_velocity(env):
    """运动学吸附期间不把接触冲量攒成速度，否则松手会"弹射"物体。"""
    env.reset()
    home_rot = env.data.site_xmat[env.pinch_id].reshape(3, 3).copy()
    q = env.ik((0.45, -0.15, 0.025), home_rot, seed=env.reset_joint_positions())
    env.data.qpos[env.arm_qposadr] = q
    mujoco.mj_forward(env.model, env.data)
    env.close_gripper()
    assert env._grasp_label is not None, "测试姿态下应能吸附红块"

    body = env.label_body[env._grasp_label]
    jnt = int(env.model.body_jntadr[body])
    dadr = int(env.model.jnt_dofadr[jnt])
    env.data.qvel[dadr:dadr + 6] = 1.0
    env.settle(5)
    assert np.allclose(env.data.qvel[dadr:dadr + 6], 0.0)
