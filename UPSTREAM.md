# Provenance

This repository is an extraction, not a fork. The policy code was assembled from
two working repositories and then decoupled from their host protocols.

| Source | Commit | What was taken |
| --- | --- | --- |
| `CATxingxing/rekep-skill-paos` | `272b9fa117a33e6bd183d45af7597a3215b8e3b6` | MuJoCo environment (`src/rekep_sim/env`), Franka scene assets, planning/solver/sandbox semantics, VLM trace conventions |
| `liuy2839/ReKep-runner` | `2fecc28a9a8b5089c8dd8357378bf0096c5eae59` | Stepping `planner` / `executor` / `perception`, policy core state machine, robot-profile action mapping |
| `PhyAgentOS-rekep-real-plugin` | `c532a28ddd69809bbc63ac0604d72866582e047f` | Reference algorithm modules vendored under `third_party/rekep-ref` (MIT) |

## What changed during extraction

- Removed `dora-rs` / `forge-*` / benchmark adapters and configs.
- Added a host-neutral `Observation` / `PolicyAction` contract (Python + JSON).
- Added `factory.py`, `config.py`, `cli.py`, `server.py`, and an optional
  `sim/` MuJoCo host so the policy can run without any benchmark.
- Made executor knobs configurable (previously module-level environment reads).
- Added grasp-feedback mode (`assume_grasp_success=False` + `report_grasp`).
- Template planner now selects the mentioned object/region instead of always
  taking the first one, and supports stacking.
- Vendored reference modules use one lazy `open3d` import; algorithm code is
  unchanged (see `third_party/rekep-ref/UPSTREAM.md`).
