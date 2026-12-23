# Autonomous Vehicle Sensor Fusion (EKF) & Model Predictive Control (MPC) Suite

A 240 Hz PyBullet autonomous driving simulation and benchmark suite built in Python from scratch. It pairs a 5-state nonlinear **Extended Kalman Filter (EKF)** fusing multi-rate wheel odometry, IMU, and GPS (with a 20 m tunnel dropout) against a **Receding-Horizon Linearized QP Model Predictive Controller (MPC)**, benchmarked head-to-head against **Stanley** and **Pure Pursuit** on a 109.91 m closed-loop circuit with a low-grip wet-road S-chicane and moving traffic.

---

## Why This Project Exists

Simple path-following demos often run on dry flat tracks with ground-truth pose feedback. On a real autonomous vehicle, two problems break that setup immediately:

1. **Sensor degradation:** Wheel encoders accumulate slip error on wet asphalt, while GPS drops out completely inside tunnels and underpasses.
2. **Dynamic limits under preview:** Geometric controllers like Pure Pursuit react only to a single lookahead point. Without curvature preview, wet-road friction awareness, or explicit steering constraints, they enter tight wet corners too fast and slide off the road.

This repository tests the full estimation-and-control pipeline end to end in a deterministic 240 Hz rigid-body physics simulator (`seed=42`).

---

## Key Features

- **Procedural 4-Wheel Ackermann Vehicle URDF:** Exact inner/outer front-wheel Ackermann steering geometry, 4 rolling wheels with dynamic tire friction, and a roof LiDAR/GPS/IMU mast.
- **109.91 m Multi-Turn Circuit:** Periodic cubic-spline track with Frenet projection, red/white curbs, knockdown boundary cones, a **low-grip wet-road S-chicane (`mu = 0.46` vs. `1.35` dry)**, a **20 m 3D GPS-dropout tunnel**, and **two moving traffic vehicles**.
- **5-State Nonlinear EKF Sensor Fusion:** Fuses 50 Hz wheel odometry (with 14% wet-road tire slip bias), 100 Hz IMU (gyro + longitudinal accelerometer with bias and noise), and 5 Hz GNSS (position + Doppler heading, dropped inside the tunnel) using an analytical 5×5 Jacobian and Joseph-form covariance updates.
- **Three Path-Tracking Controllers:**
  - **Pure Pursuit** (geometric lookahead baseline)
  - **Stanley Controller** (nonlinear heading + cross-track feedback)
  - **Receding-Horizon Linearized QP MPC** (`N = 14`, `dt = 0.10 s`, curvature feedforward linearization, explicit steering & steering-rate bounds, wet-road lateral acceleration budgeting, and dynamic traffic passing corridor)
- **Split-Screen 720p Demo Video & 300 DPI Analysis Plots:** Live 3D chase camera alongside a real-time HUD rendering the glowing green MPC horizon cone and live EKF 95% covariance ellipse.

---

## Verified Benchmark Results (240 Hz PyBullet, `seed=42`)

### 1. EKF Sensor Fusion vs. Raw Sensors (109.91 m Full Lap)

| Estimator | Position RMSE | Max Position Error | Heading RMSE | Notes |
| --- | ---: | ---: | ---: | --- |
| **5-State EKF (Fused)** | **34.56 cm** | **107.75 cm** | **1.79°** | **96.7%** 95% NEES consistency; **18.24 cm** post-tunnel RMSE |
| Raw 5 Hz GPS | 43.40 cm | — | — | Unavailable inside the 20 m tunnel zone |
| Dead-Reckoned Wheel Odometry | 658.37 cm | 1187.25 cm (final drift) | 28.75° | Compounds wet-road tire slip and steering bias |

- **94.8%** lower position RMSE and **93.8%** lower heading RMSE than dead-reckoned wheel odometry.
- **20.4%** lower position RMSE than raw 5 Hz GPS across the full lap, even while dead-reckoning through the 20 m GPS-dropout tunnel (peak tunnel error `106.61 cm`, snapping back to `18.24 cm` RMSE after exit).

![EKF Sensor Fusion](outputs/ekf_sensor_fusion.png)

### 2. Path Tracking & Optimal Control Comparison

| Controller (with EKF Feedback) | Lap Completed | Cross-Track RMSE | Max Lateral Error | Cone / Traffic Collisions | Off-Track Time | Min Traffic Clearance | Lap Time / Avg Speed |
| --- | :---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **Receding-Horizon MPC** | **Yes** | **36.09 cm** | **109.20 cm** | **0 / 0** | **0.00 s** | **1.70 m** | 28.47 s / 3.97 m/s |
| Stanley Controller | Yes | 51.17 cm | 206.23 cm | 1 / 0 | 0.00 s | 1.73 m | 25.20 s / 4.38 m/s |
| Pure Pursuit | Yes | 98.09 cm | 364.66 cm | 3 / 0 | 1.35 s | 1.69 m | 22.25 s / 4.91 m/s |

- **MPC + EKF** cuts cross-track RMSE by **63.2%** vs. Pure Pursuit and **29.5%** vs. Stanley, reduces max lateral error by **70.1%** vs. Pure Pursuit, and is the only controller to finish the wet S-chicane and traffic circuit with **0 collisions** and **0.00 s off-track**.

![MPC vs Baselines Tracking](outputs/mpc_vs_baselines_tracking.png)

![Quantitative Benchmark Scorecard](outputs/vehicle_benchmark_summary.png)

---

## Demo Video

The 1280×720 split-screen demo video is included at [`outputs/autonomous_vehicle_mpc_demo.mp4`](outputs/autonomous_vehicle_mpc_demo.mp4) (22.8 s, 20 fps, H.264 Main, ~1.49 MB):
- **Left:** 240 Hz PyBullet 3D chase camera driving past moving traffic, across the blue low-grip wet-road S-chicane, and under the overhead GPS-dropout tunnel arches.
- **Right:** Live planning and estimation HUD showing the glowing green 14-step MPC prediction cone, the live cyan/amber EKF 95% covariance ellipse expanding inside the tunnel and snapping tight upon exit, and real-time telemetry cards.

---

## Quick Start

### 1. Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. Run the Deterministic Benchmark

```bash
python scripts/run_benchmark.py
```

### 3. Generate All 3 Publication Plots

```bash
python scripts/generate_plots.py
```

### 4. Render the 720p Split-Screen Demo Video

```bash
python scripts/render_demo_video.py
```

### 5. Run the Test Suite

```bash
pytest -v
```

---

## Repository Structure

```text
autonomous-vehicle-mpc-sim/
├── docs/
│   └── CONCEPTS_AND_MATH.md        # Detailed mathematical derivations (EKF, Jacobian, QP MPC, Stanley)
├── outputs/
│   ├── autonomous_vehicle_mpc_demo.mp4
│   ├── benchmark_results.json
│   ├── ekf_sensor_fusion.png
│   ├── mpc_vs_baselines_tracking.png
│   └── vehicle_benchmark_summary.png
├── scripts/
│   ├── run_benchmark.py
│   ├── generate_plots.py
│   └── render_demo_video.py
├── src/autonomous_vehicle_mpc/
│   ├── urdf/vehicle_urdf.py        # Procedural 4-wheel Ackermann car URDF & steering geometry
│   ├── track.py                    # Periodic cubic-spline circuit, Frenet frame, hazard zones
│   ├── scene.py                    # 240 Hz PyBullet environment, wet friction, traffic & collisions
│   ├── ekf.py                      # 5-state nonlinear EKF & multi-rate sensor suite
│   ├── controllers.py              # Pure Pursuit, Stanley, and Linearized QP MPC
│   ├── benchmark.py                # Deterministic full-lap benchmark runner
│   ├── plotting.py                 # 300 DPI dark-theme analysis figures
│   └── video.py                    # 1280x720 split-screen video renderer
├── tests/
│   └── test_vehicle_mpc.py         # 10 unit & integration tests
├── LICENSE
└── pyproject.toml
```

---

## Further Reading

See [`docs/CONCEPTS_AND_MATH.md`](docs/CONCEPTS_AND_MATH.md) for step-by-step explanations of the Ackermann bicycle model, Frenet error dynamics, EKF Jacobian linearization, Joseph-form covariance updates, NEES consistency, and the dense convex QP formulation behind the MPC controller.

## License

MIT License — Copyright (c) 2026 Aasutosh Verma.
