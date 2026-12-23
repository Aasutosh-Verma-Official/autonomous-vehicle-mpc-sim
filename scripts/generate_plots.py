"""CLI entry point to generate the 3 publication-grade 300 DPI benchmark plots."""

from __future__ import annotations

from pathlib import Path
from autonomous_vehicle_mpc.plotting import generate_all_plots


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    paths = generate_all_plots(
        benchmark_json=root / "outputs" / "benchmark_results.json",
        output_dir=root / "outputs",
    )
    for p in paths:
        print(f"Generated: {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
