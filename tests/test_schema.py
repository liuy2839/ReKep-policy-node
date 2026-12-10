"""观测 / 动作的序列化与校验。"""

from __future__ import annotations

import numpy as np

from rekep_policy.schema import Observation, PolicyAction


def test_observation_roundtrip_small_arrays():
    obs = Observation(
        state=np.array([1.0, 2.0]),
        state_names=["a", "b"],
        scene_objects=[{"name": "cube", "type": "rigid", "position": [0, 0, 0]}],
    )
    payload = obs.to_dict()
    restored = Observation.from_dict(payload)
    assert restored.state_names == ["a", "b"]
    assert np.allclose(restored.state, [1.0, 2.0])
    assert restored.scene_objects[0]["name"] == "cube"


def test_observation_large_array_uses_npy_b64():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    obs = Observation(state=np.zeros(8), state_names=[f"s{i}" for i in range(8)], images={"head": image})
    payload = obs.to_dict()
    assert "npy_b64" in payload["images"]["head"]
    restored = Observation.from_dict(payload)
    assert restored.images["head"].shape == (64, 64, 3)


def test_state_name_length_mismatch_raises():
    import pytest

    with pytest.raises(ValueError):
        Observation(state=np.zeros(2), state_names=["only_one"])


def test_policy_action_none_is_waiting():
    action = PolicyAction(values=None, names=["a"], intent={"type": "waiting"})
    assert action.to_dict()["action"] is None
