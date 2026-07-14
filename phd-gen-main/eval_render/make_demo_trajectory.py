#!/usr/bin/env python3
"""Generate a short ego-only trajectory JSON for render-only Difix demos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--num_frames", type=int, default=60)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--x0", type=float, default=3.5)
    parser.add_argument("--y0", type=float, default=0.0)
    parser.add_argument("--phi", type=float, default=0.0)
    parser.add_argument("--speed", type=float, default=3.0, help="m/s along +x")
    parser.add_argument("--car_name", type=str, default="test_ego_car_1")
    parser.add_argument(
        "--load_car_name",
        type=str,
        default="",
        help="Optional fixed 3DRealCar folder name; empty = sampled later",
    )
    args = parser.parse_args()

    frames = []
    for i in range(args.num_frames):
        t = i * args.dt
        x = args.x0 + args.speed * t
        y = args.y0
        pos = {"x": x, "y": y, "z": 0.0, "phi": args.phi}
        if args.load_car_name:
            pos["load_car_name"] = args.load_car_name
        frames.append(
            {
                "timestamp": t,
                "position_info": {args.car_name: pos},
                "control_info": {
                    args.car_name: {"lon_acc": 0.0, "ste_wheel": 0.0}
                },
                "moving_info": {args.car_name: {"u": args.speed}},
            }
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(frames, f, indent=2)
    print(f"[ok] wrote {out} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
