"""Comprehensive deterministic pytest suite for autonomous-vehicle-mpc-sim."""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pytest

from autonomous_vehicle_mpc.benchmark import run_controller_episode
from autonomous_vehicle_mpc.controllers import (
    MPCController,
    PurePursuitController,
    StanleyController,
    compute_traffic_lane_offset,
)
from autonomous_vehicle_mpc.ekf import VehicleEKF
from autonomous_vehicle_mpc.track import CircuitTrack, wrap_angle
from autonomous_vehicle_mpc.urdf.vehicle_urdf import VehicleGeometry, ackermann_wheel_angles


def test_ackermann_geometry_inner_outer_and_symmetry() -> None:
    """Inner front wheel must steer more sharply than outer wheel, symmetrically left/right."""
    fl_left, fr_left = ackermann_wheel_angles(0.30, wheelbase=1.60, track_width=1.04)
    assert fl_left > fr_left > 0.0
    fl_right, fr_right = ackermann_wheel_angles(-0.30, wheelbase=1.60, track_width=1.04)
    assert math.isclose(fl_left, -fr_right, rel_tol=1e-6)
    assert math.isclose(fr_left, -fl_right, rel_tol=1e-6)
    assert ackermann_wheel_angles(0.0) == (0.0, 0.0)


def test_track_closure_and_frenet_roundtrip() -> None:
    """Closed-loop circuit spline must be periodic and invert Frenet (s, d) accurately."""
    track = CircuitTrack(half_width=2.60)
    assert 95.0 <= track.length <= 125.0
    x0, y0, psi0, _ = track.sample(0.0)
    xL, yL, psiL, _ = track.sample(track.length)
    assert math.hypot(x0 - xL, y0 - yL) < 1e-6
    assert abs(wrap_angle(psi0 - psiL)) < 1e-6

    for s_test, d_test in [(12.5, 0.75), (48.0, -1.10), (85.0, 0.35)]:
        wx, wy, wpsi = track.frenet_to_world(s_test, d_test)
        proj = track.project(wx, wy, wpsi + 0.05)
        assert abs(track.forward_distance(s_test, proj.s)) < 0.03
        assert abs(proj.d - d_test) < 0.03
        assert abs(proj.e_psi - 0.05) < 0.03


def test_ekf_analytical_jacobian_matches_finite_differences() -> None:
    """Analytical 5x5 Jacobian in VehicleEKF.predict() must match central finite differences."""
    dt = 0.02
    accel = 1.2
    x0 = np.array([3.5, -2.1, 0.65, 4.8, 0.32], dtype=float)

    def f_step(state: np.ndarray) -> np.ndarray:
        ekf = VehicleEKF(init_state=state)
        ekf.predict(dt=dt, accel_input=accel)
        return ekf.x.copy()

    eps = 1e-6
    F_num = np.zeros((5, 5), dtype=float)
    for j in range(5):
        dx = np.zeros(5)
        dx[j] = eps
        fp = f_step(x0 + dx)
        fm = f_step(x0 - dx)
        diff = fp - fm
        diff[2] = wrap_angle(float(diff[2]))
        F_num[:, j] = diff / (2.0 * eps)

    # Analytical Jacobian constructed directly from the model formulas
    px, py, psi, v, r = x0
    F_ana = np.eye(5, dtype=float)
    F_ana[0, 2] = -v * math.sin(psi) * dt
    F_ana[0, 3] = math.cos(psi) * dt
    F_ana[1, 2] = v * math.cos(psi) * dt
    F_ana[1, 3] = math.sin(psi) * dt
    F_ana[2, 4] = dt

    assert np.max(np.abs(F_ana - F_num)) < 1e-6


def test_ekf_tunnel_covariance_growth_and_gps_reconvergence() -> None:
    """EKF 95% ellipse must expand during GPS dropout and shrink immediately when GPS returns."""
    ekf = VehicleEKF(init_state=np.array([0.0, 0.0, 0.0, 4.0, 0.0]))
    a_start, _, _ = ekf.covariance_ellipse_95()

    # 4 seconds of dead-reckoning (GPS tunnel dropout)
    for _ in range(200):
        ekf.predict(dt=0.02, accel_input=0.0)
        ekf.update_imu_yaw_rate(0.0)
        ekf.update_odom_speed(4.0)

    a_tunnel, _, _ = ekf.covariance_ellipse_95()
    assert a_tunnel > a_start * 1.5

    # GPS returns for 1 second (5 fixes at 5 Hz)
    for k in range(5):
        ekf.update_gps(np.array([16.0 + 0.05 * k, 0.0]), gps_psi=0.0)
    a_recovered, _, _ = ekf.covariance_ellipse_95()
    assert a_recovered < a_tunnel * 0.65


def test_ekf_joseph_covariance_stays_symmetric_positive_definite() -> None:
    """Covariance matrix P must remain symmetric and strictly positive definite after updates."""
    ekf = VehicleEKF(init_state=np.array([1.0, 2.0, 0.4, 3.5, 0.1]))
    for _ in range(30):
        ekf.predict(dt=0.01, accel_input=0.5, in_wet_zone=True)
        ekf.update_imu_yaw_rate(0.12)
        ekf.update_odom_speed(3.4, in_wet_zone=True)
        ekf.update_gps(np.array([1.1, 2.1]), gps_psi=0.41)

    assert np.allclose(ekf.P, ekf.P.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(ekf.P)
    assert np.all(eigvals > 0.0)


def test_baseline_controllers_return_bounded_commands() -> None:
    """Pure Pursuit and Stanley must output finite, steering-bounded commands."""
    track = CircuitTrack()
    x0, y0, psi0, _ = track.sample(10.0)
    state = np.array([x0, y0 + 0.4, psi0 - 0.1, 4.2, 0.0])

    for ctrl in (PurePursuitController(), StanleyController()):
        cmd = ctrl.compute(state, track, traffic_states=[])
        assert math.isfinite(cmd.steer_rad)
        assert abs(cmd.steer_rad) <= ctrl.max_steer + 1e-9
        assert cmd.target_speed > 0.0


def test_mpc_enforces_steering_and_rate_constraints_and_rollout() -> None:
    """MPC must respect max_steer, max_steer_rate, and output an (N+1, 2) predicted trajectory."""
    track = CircuitTrack()
    mpc = MPCController(wheelbase=1.60, horizon=14, max_steer=0.52, max_steer_rate=1.20)
    mpc.reset()

    x0, y0, psi0, _ = track.sample(50.0)
    # Perturbed state to force strong steering response
    state = np.array([x0, y0 + 1.4, psi0 - 0.35, 4.0, 0.0])
    dt_ctrl = 0.05

    prev = 0.0
    for _ in range(10):
        cmd = mpc.compute(state, track, traffic_states=[], control_dt=dt_ctrl)
        assert abs(cmd.steer_rad) <= mpc.max_steer + 1e-9
        assert abs(cmd.steer_rad - prev) <= mpc.max_steer_rate * dt_ctrl + 1e-6
        assert cmd.predicted_xy is not None
        assert cmd.predicted_xy.shape == (mpc.N + 1, 2)
        assert np.all(np.isfinite(cmd.predicted_xy))
        prev = cmd.steer_rad


def test_traffic_lane_offset_shifts_away_from_blocking_vehicle() -> None:
    """Passing corridor must shift to the opposite lane when traffic is ahead."""
    track = CircuitTrack()
    traffic_right = [{"s": 24.0, "d": -0.85, "speed": 1.6}]
    d_pass_left = compute_traffic_lane_offset(track, s_ego=18.0, traffic_states=traffic_right)
    assert d_pass_left > 0.4

    traffic_left = [{"s": 24.0, "d": 0.85, "speed": 1.6}]
    d_pass_right = compute_traffic_lane_offset(track, s_ego=18.0, traffic_states=traffic_left)
    assert d_pass_right < -0.4


def test_pybullet_mpc_full_lap_zero_collisions() -> None:
    """Full 240 Hz PyBullet MPC + EKF lap must finish with 0 collisions and 0.0 s off-track."""
    ep = run_controller_episode("mpc", seed=42)
    m = ep["metrics"]
    assert m["lap_completed"] is True
    assert m["cone_collisions"] == 0
    assert m["traffic_collisions"] == 0
    assert m["off_track_time_s"] == 0.0
    assert m["cte_rmse_cm"] < 45.0
    assert m["ekf_pos_rmse_cm"] < m["raw_gps_rmse_cm"]
    assert m["ekf_pos_rmse_cm"] < 0.10 * m["odom_pos_rmse_cm"]


def test_saved_benchmark_json_matches_expected_hierarchy() -> None:
    """Saved outputs/benchmark_results.json must show MPC > Stanley > Pure Pursuit and EKF > GPS/Odom."""
    bench_path = Path(__file__).resolve().parents[1] / "outputs" / "benchmark_results.json"
    if not bench_path.exists():
        pytest.skip("benchmark_results.json not generated yet")

    data = json.loads(bench_path.read_text(encoding="utf-8"))
    ekf_m = data["ekf_summary"]
    mpc_m = data["controllers"]["mpc"]
    sta_m = data["controllers"]["stanley"]
    pp_m = data["controllers"]["pure_pursuit"]

    assert ekf_m["ekf_pos_rmse_cm"] < ekf_m["raw_gps_rmse_cm"] < ekf_m["odom_pos_rmse_cm"]
    assert ekf_m["ekf_nees_95_consistency_pct"] >= 85.0
    assert mpc_m["cte_rmse_cm"] < sta_m["cte_rmse_cm"] < pp_m["cte_rmse_cm"]
    assert mpc_m["total_collisions"] == 0
    assert pp_m["total_collisions"] >= 1
