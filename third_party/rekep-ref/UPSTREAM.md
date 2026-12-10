# Vendored ReKep reference runtime

This directory is a **subset** of the upstream reference implementation, copied
verbatim except for one lazy-import patch.

- Upstream: `PhyAgentOS-rekep-real-plugin`
- Commit: `c532a28ddd69809bbc63ac0604d72866582e047f`
- License: MIT (`LICENSE`)
- Source path: `runtime/`

## Why vendored

The policy must run without the original skill repository or any benchmark
checkout. These modules are imported with flat names (`import path_solver`,
`from utils import ...`), so `rekep_policy.perception._ensure_refimpl()` adds
this directory to `sys.path`.

## Included files

| File | Purpose |
| --- | --- |
| `keypoint_proposal.py` | DINOv2 keypoint proposal |
| `constraint_generation.py` | VLM constraint-program generation |
| `path_solver.py` | Cartesian path solver |
| `subgoal_solver.py` | Subgoal solver |
| `transform_utils.py` | SE(3)/quaternion transforms |
| `utils.py` | interpolation / collision / point-cloud helpers |
| `vlm_client.py` | OpenAI-compatible VLM HTTP client |
| `vlm_query/prompt_template.txt` | constraint-generation prompt |

## Local modifications

Only `utils.py`: `open3d` is imported inside `farthest_point_sampling()`
instead of at module import time. This removes open3d from the dependency set
of the solver-only installation. Algorithmic functions are unchanged.
