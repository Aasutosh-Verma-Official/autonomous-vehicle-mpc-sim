"""CLI entry point to run the full 240 Hz PyBullet EKF + MPC benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from autonomous_vehicle_mpc.benchmark import run_full_benchmark


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_path = root / "outputs" / "benchmark_results.json"
    res = run_full_benchmark(output_json=out_path, seed=42)
    print("Benchmark saved to:", out_path)
    print("\n=== EKF Sensor Fusion Summary (MPC Run, seed=42) ===")
    print(json.dumps(res["ekf_summary"], indent=2))
    print("\n=== Controller Comparison ===")
    for name, m in res["controllers"].items():
        print(f"\n[{name.upper()}]")
        for k in (
            "lap_completed",
            "distance_m",
            "track_length_m",
            "lap_time_s",
            "avg_speed_mps",
            "cte_rmse_cm",
            "cte_max_cm",
            "steer_rate_rms_radps",
            "cone_collisions",
            "traffic_collisions",
            "off_track_time_s",
            "min_traffic_clearance_m",
        ):
            print(f"  {k}: {m[k]}")


if __name__ == "__main__":
    main()
