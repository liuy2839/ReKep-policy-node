"""在 MuJoCo 里独立运行一集（不接 benchmark）。

    python examples/run_mujoco.py -i "pick the red cube and place it in the blue region"
"""

from __future__ import annotations

import argparse
import json

from rekep_policy import load_config
from rekep_policy.sim.runner import SimRunner


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", default=None)
    parser.add_argument("--instruction", "-i", required=True)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--video", default=None)
    args = parser.parse_args()

    runner = SimRunner(
        load_config(args.config),
        args.instruction,
        max_frames=args.max_frames,
        video_path=args.video,
    )
    try:
        result = runner.run()
    finally:
        runner.close()
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0 if result.status in ("succeeded", "finished") else 1


if __name__ == "__main__":
    raise SystemExit(main())
