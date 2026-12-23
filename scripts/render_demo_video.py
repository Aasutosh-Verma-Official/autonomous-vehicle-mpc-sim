"""CLI entry point to render the 1280x720 split-screen MPC + EKF demo video."""

from __future__ import annotations

import json
from pathlib import Path
from autonomous_vehicle_mpc.video import render_split_screen_demo


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_mp4 = root / "outputs" / "autonomous_vehicle_mpc_demo.mp4"
    info = render_split_screen_demo(output_mp4=out_mp4, seed=42, fps=20, playback_speed=1.25)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
