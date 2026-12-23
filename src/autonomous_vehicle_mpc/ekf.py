"""Extended Kalman Filter (EKF) sensor fusion for an Ackermann autonomous vehicle.

State vector (5D):
    x = [px, py, psi, v, r]^T
where:
    px, py : vehicle rear-axle position in world frame (m)
    psi    : vehicle heading angle (rad)
    v      : longitudinal speed (m/s)
    r      : yaw rate (rad/s)

Fuses three realistic multi-rate noisy sensors:
1. Wheel Odometry (50 Hz) : noisy speed with longitudinal tire slip bias on wet road
2. IMU (100 Hz)           : noisy yaw rate (with gyro bias) + longitudinal acceleration
3. GNSS / GPS (5 Hz)      : noisy 2D position + Doppler course-over-ground heading,
                            with complete dropout inside the 20 m tunnel zone
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np

from .track import wrap_angle


@dataclass
class SensorNoiseConfig:
    """Noise & bias parameters for multi-rate vehicle sensors."""

    odom_rate_hz: float = 50.0
    imu_rate_hz: float = 100.0
    gps_rate_hz: float = 5.0

    odom_speed_std: float = 0.09         # m/s
    odom_dry_slip_bias: float = 0.015    # 1.5% dry wheel slip
    odom_wet_slip_bias: float = 0.140    # 14.0% wet-road tire slip
    odom_steer_bias_rad: float = 0.014   # Steering calibration drift for pure wheel-odom baseline

    imu_yaw_rate_std: float = 0.022      # rad/s
    imu_gyro_bias: float = 0.003         # rad/s residual gyro bias
    imu_accel_std: float = 0.16          # m/s^2

    gps_pos_std: float = 0.30            # m (30 cm 1-sigma GPS noise)
    gps_heading_std_rad: float = 0.045   # rad (~2.6 deg GNSS Doppler course-over-ground noise)


class VehicleEKF:
    """5-state nonlinear Extended Kalman Filter with analytical Jacobian."""

    def __init__(
        self,
        wheelbase: float = 1.60,
        init_state: np.ndarray | None = None,
    ) -> None:
        self.wheelbase = float(wheelbase)

        self.x = (
            np.zeros(5, dtype=float)
            if init_state is None
            else np.array(init_state, dtype=float).copy()
        )
        self.P = np.diag([0.03, 0.03, 0.002, 0.04, 0.01]).astype(float)

        # Process noise spectral densities scaled by dt in predict()
        self.q_diag = np.array([0.038, 0.038, 0.0025, 0.28, 0.50], dtype=float)

        # Measurement noise covariances
        self.R_odom = np.array([[0.11**2]], dtype=float)
        self.R_imu_yaw = np.array([[0.024**2]], dtype=float)
        self.R_gps = np.diag([0.30**2, 0.30**2]).astype(float)
        self.R_gps_psi = np.array([[0.045**2]], dtype=float)

    def predict(
        self,
        dt: float,
        accel_input: float,
        steer_cmd: float = 0.0,
        in_wet_zone: bool = False,
    ) -> None:
        """Nonlinear CTRV state prediction and analytical Jacobian covariance propagation."""
        del steer_cmd  # Kept in signature for API clarity; yaw rate is driven by 100 Hz IMU
        px, py, psi, v, r = self.x
        cos_p = math.cos(psi)
        sin_p = math.sin(psi)

        # Nonlinear Constant-Turn-Rate-and-Acceleration (CTRA) state transition f(x, u)
        px_next = px + v * cos_p * dt
        py_next = py + v * sin_p * dt
        psi_next = wrap_angle(psi + r * dt)
        v_next = max(0.0, v + accel_input * dt)
        r_next = r

        # Analytical Jacobian F = df/dx (5x5)
        F = np.eye(5, dtype=float)
        F[0, 2] = -v * sin_p * dt
        F[0, 3] = cos_p * dt
        F[1, 2] = v * cos_p * dt
        F[1, 3] = sin_p * dt
        F[2, 4] = dt

        # Slightly higher process noise on wet road due to tire lateral/longitudinal slip
        wet_mult = 1.6 if in_wet_zone else 1.0
        Q = np.diag(self.q_diag * dt * wet_mult)

        self.x = np.array([px_next, py_next, psi_next, v_next, r_next], dtype=float)
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)

    def _joseph_update(self, H: np.ndarray, y_innov: np.ndarray, R: np.ndarray) -> None:
        """Numerically stable Joseph-form Kalman measurement update."""
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y_innov
        self.x[2] = wrap_angle(float(self.x[2]))
        I_KH = np.eye(5) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)

    def update_odom_speed(self, v_meas: float, in_wet_zone: bool = False) -> None:
        """Update longitudinal speed state from 50 Hz wheel encoders."""
        H = np.array([[0.0, 0.0, 0.0, 1.0, 0.0]], dtype=float)
        # Inflate wheel-odom measurement variance on wet road to de-weight slip bias
        R = self.R_odom * (25.0 if in_wet_zone else 1.0)
        innov = np.array([v_meas - self.x[3]], dtype=float)
        self._joseph_update(H, innov, R)

    def update_imu_yaw_rate(self, r_meas: float) -> None:
        """Update yaw-rate state from 100 Hz IMU gyroscope."""
        H = np.array([[0.0, 0.0, 0.0, 0.0, 1.0]], dtype=float)
        innov = np.array([r_meas - self.x[4]], dtype=float)
        self._joseph_update(H, innov, self.R_imu_yaw)

    def update_gps(self, gps_xy: np.ndarray, gps_psi: float | None = None) -> None:
        """Update 2D position (and optional Doppler course heading) from 5 Hz GNSS fix."""
        H_pos = np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0],
            ],
            dtype=float,
        )
        innov_pos = np.asarray(gps_xy, dtype=float) - self.x[:2]
        self._joseph_update(H_pos, innov_pos, self.R_gps)

        if gps_psi is not None:
            H_psi = np.array([[0.0, 0.0, 1.0, 0.0, 0.0]], dtype=float)
            innov_psi = np.array([wrap_angle(float(gps_psi) - float(self.x[2]))], dtype=float)
            self._joseph_update(H_psi, innov_psi, self.R_gps_psi)

    def position_nees(self, true_xy: np.ndarray) -> float:
        """Compute 2D Normalized Estimation Error Squared (NEES) for position."""
        err = np.asarray(true_xy, dtype=float) - self.x[:2]
        P_xy = self.P[:2, :2] + 1e-9 * np.eye(2)
        return float(err.T @ np.linalg.inv(P_xy) @ err)

    def covariance_ellipse_95(self) -> tuple[float, float, float]:
        """Return (semi_major_m, semi_minor_m, angle_rad) for 95% confidence (chi2=5.991)."""
        P_xy = 0.5 * (self.P[:2, :2] + self.P[:2, :2].T)
        eigvals, eigvecs = np.linalg.eigh(P_xy)
        eigvals = np.maximum(eigvals, 1e-9)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]
        scale = math.sqrt(5.9914645)  # 95% quantile of chi-squared(df=2)
        a = scale * math.sqrt(float(eigvals[0]))
        b = scale * math.sqrt(float(eigvals[1]))
        angle = math.atan2(float(eigvecs[1, 0]), float(eigvecs[0, 0]))
        return a, b, angle


class MultiRateSensorSuite:
    """Deterministic multi-rate sensor simulator + pure wheel-odometry dead-reckoner."""

    def __init__(
        self,
        init_pose: tuple[float, float, float],
        wheelbase: float = 1.60,
        config: SensorNoiseConfig = SensorNoiseConfig(),
        seed: int = 42,
    ) -> None:
        self.cfg = config
        self.wheelbase = float(wheelbase)
        self.rng = np.random.default_rng(seed)

        # Pure wheel-odometry dead-reckoning baseline state [x, y, psi]
        self.odom_pose = np.array(init_pose, dtype=float)
        self.last_gps_xy = np.array([init_pose[0], init_pose[1]], dtype=float)
        self.last_imu_accel = 0.0
        self._prev_v_true = 0.0

    def step(
        self,
        step_idx: int,
        dt: float,
        true_state: dict[str, float],
        steer_cmd: float,
        in_wet_zone: bool,
        in_tunnel: bool,
        ekf: VehicleEKF,
    ) -> dict[str, object]:
        """Advance multi-rate sensors, update EKF and wheel-odom baseline, return telemetry."""
        v_true = float(true_state["v"])
        r_true = float(true_state["yaw_rate"])

        imu_period = max(1, round((1.0 / dt) / self.cfg.imu_rate_hz))
        odom_period = max(1, round((1.0 / dt) / self.cfg.odom_rate_hz))
        gps_period = max(1, round((1.0 / dt) / self.cfg.gps_rate_hz))

        imu_updated = False
        if step_idx % imu_period == 0:
            a_true = (v_true - self._prev_v_true) / max(imu_period * dt, 1e-6)
            self._prev_v_true = v_true
            self.last_imu_accel = float(np.clip(a_true, -8.0, 8.0) + self.rng.normal(0.0, self.cfg.imu_accel_std))
            r_imu = float(r_true + self.cfg.imu_gyro_bias + self.rng.normal(0.0, self.cfg.imu_yaw_rate_std))
            imu_updated = True
        else:
            r_imu = None

        ekf.predict(dt=dt, accel_input=self.last_imu_accel, steer_cmd=steer_cmd, in_wet_zone=in_wet_zone)

        if imu_updated and r_imu is not None:
            ekf.update_imu_yaw_rate(r_imu)

        odom_updated = False
        if step_idx % odom_period == 0:
            slip = self.cfg.odom_wet_slip_bias if in_wet_zone else self.cfg.odom_dry_slip_bias
            v_odom = max(0.0, float(v_true * (1.0 - slip) + self.rng.normal(0.0, self.cfg.odom_speed_std)))
            ekf.update_odom_speed(v_odom, in_wet_zone=in_wet_zone)
            odom_updated = True

            # Pure dead-reckoned Wheel Odometry baseline integrates biased speed & steer
            dt_odom = odom_period * dt
            psi_o = float(self.odom_pose[2])
            steer_biased = steer_cmd + self.cfg.odom_steer_bias_rad
            yaw_scale = 0.80 if in_wet_zone else 1.0
            r_odom = yaw_scale * (v_odom / self.wheelbase) * math.tan(max(-0.58, min(0.58, steer_biased)))
            self.odom_pose[0] += v_odom * math.cos(psi_o) * dt_odom
            self.odom_pose[1] += v_odom * math.sin(psi_o) * dt_odom
            self.odom_pose[2] = wrap_angle(psi_o + r_odom * dt_odom)

        gps_fix: np.ndarray | None = None
        if (step_idx % gps_period == 0) and (not in_tunnel):
            gps_fix = np.array(
                [
                    true_state["x"] + self.rng.normal(0.0, self.cfg.gps_pos_std),
                    true_state["y"] + self.rng.normal(0.0, self.cfg.gps_pos_std),
                ],
                dtype=float,
            )
            gps_psi = (
                wrap_angle(float(true_state["psi"]) + float(self.rng.normal(0.0, self.cfg.gps_heading_std_rad)))
                if v_true > 1.2
                else None
            )
            ekf.update_gps(gps_fix, gps_psi=gps_psi)
            self.last_gps_xy = gps_fix.copy()

        return {
            "imu_updated": imu_updated,
            "odom_updated": odom_updated,
            "gps_available": not in_tunnel,
            "gps_fix": gps_fix,
            "odom_pose": self.odom_pose.copy(),
            "ekf_state": ekf.x.copy(),
            "nees": ekf.position_nees(np.array([true_state["x"], true_state["y"]])),
            "ellipse_95": ekf.covariance_ellipse_95(),
        }
