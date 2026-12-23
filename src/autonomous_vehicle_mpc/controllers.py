"""Path-tracking and optimal controllers for the Ackermann autonomous vehicle.

Implements three controllers on the exact same circuit and state interface:
1. PurePursuitController : geometric lookahead baseline
2. StanleyController     : nonlinear heading + cross-track feedback law
3. MPCController         : receding-horizon linearized convex QP Model Predictive Controller
                           with explicit steering, steering-rate, curvature-friction speed
                           limits, and dynamic traffic passing corridor
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize

from .track import CircuitTrack, wrap_angle


@dataclass
class ControlCommand:
    """Controller output at each control tick."""

    steer_rad: float
    target_speed: float
    target_d: float
    predicted_xy: np.ndarray | None = None   # Shape (N+1, 2) for MPC visualization


def compute_traffic_lane_offset(
    track: CircuitTrack,
    s_ego: float,
    traffic_states: list[dict[str, float]],
    lookahead_m: float = 15.0,
    lookbehind_m: float = 4.5,
    pass_offset: float = 1.05,
) -> float:
    """Compute smooth lateral passing offset d_target around nearby traffic vehicles."""
    d_target = 0.0
    for agent in traffic_states:
        ds = track.forward_distance(s_ego, float(agent["s"]))
        if -lookbehind_m <= ds <= lookahead_m:
            if ds >= 0.0:
                weight = 0.5 * (1.0 + math.cos(math.pi * ds / lookahead_m))
            else:
                weight = 0.5 * (1.0 + math.cos(math.pi * abs(ds) / lookbehind_m))
            pass_side = 1.0 if float(agent["d"]) <= 0.0 else -1.0
            candidate = pass_side * pass_offset * weight
            if abs(candidate) > abs(d_target):
                d_target = candidate
    return float(np.clip(d_target, -1.25, 1.25))


class PurePursuitController:
    """Geometric Pure Pursuit lookahead baseline controller."""

    def __init__(
        self,
        wheelbase: float = 1.60,
        max_steer: float = 0.52,
        cruise_speed: float = 5.40,
        min_lookahead: float = 2.70,
        lookahead_gain: float = 0.42,
    ) -> None:
        self.wheelbase = float(wheelbase)
        self.max_steer = float(max_steer)
        self.cruise_speed = float(cruise_speed)
        self.min_lookahead = float(min_lookahead)
        self.lookahead_gain = float(lookahead_gain)

    def reset(self) -> None:
        pass

    def compute(
        self,
        state: np.ndarray,
        track: CircuitTrack,
        traffic_states: list[dict[str, float]],
    ) -> ControlCommand:
        px, py, psi, v = float(state[0]), float(state[1]), float(state[2]), float(state[3])
        proj = track.project(px, py, psi)
        d_target = compute_traffic_lane_offset(track, proj.s, traffic_states, lookahead_m=11.0)

        ld = max(self.min_lookahead, self.min_lookahead + self.lookahead_gain * v)
        gx, gy, _ = track.frenet_to_world(proj.s + ld, d_target)

        alpha = wrap_angle(math.atan2(gy - py, gx - px) - psi)
        steer = math.atan2(2.0 * self.wheelbase * math.sin(alpha), ld)
        steer = float(np.clip(steer, -self.max_steer, self.max_steer))

        speed_cmd = self.cruise_speed if abs(proj.kappa) < 0.16 else self.cruise_speed * 0.86
        return ControlCommand(steer_rad=steer, target_speed=speed_cmd, target_d=d_target)


class StanleyController:
    """Nonlinear Stanley heading + cross-track error feedback controller."""

    def __init__(
        self,
        wheelbase: float = 1.60,
        max_steer: float = 0.52,
        k_e: float = 1.65,
        k_soft: float = 0.80,
        cruise_speed: float = 4.90,
    ) -> None:
        self.wheelbase = float(wheelbase)
        self.max_steer = float(max_steer)
        self.k_e = float(k_e)
        self.k_soft = float(k_soft)
        self.cruise_speed = float(cruise_speed)

    def reset(self) -> None:
        pass

    def compute(
        self,
        state: np.ndarray,
        track: CircuitTrack,
        traffic_states: list[dict[str, float]],
    ) -> ControlCommand:
        px, py, psi, v = float(state[0]), float(state[1]), float(state[2]), float(state[3])
        fx = px + self.wheelbase * math.cos(psi)
        fy = py + self.wheelbase * math.sin(psi)
        proj = track.project(fx, fy, psi)
        d_target = compute_traffic_lane_offset(track, proj.s, traffic_states, lookahead_m=13.0)

        e_ct = proj.d - d_target
        heading_term = wrap_angle(proj.psi_path - psi)
        ct_term = math.atan2(-self.k_e * e_ct, max(0.2, v) + self.k_soft)
        steer = float(np.clip(heading_term + ct_term, -self.max_steer, self.max_steer))

        a_lat_lim = 3.1
        v_curv = math.sqrt(a_lat_lim / (abs(proj.kappa) + 1e-4))
        speed_cmd = float(min(self.cruise_speed, max(2.6, v_curv)))
        return ControlCommand(steer_rad=steer, target_speed=speed_cmd, target_d=d_target)


class MPCController:
    """Receding-Horizon Linearized Quadratic-Program (QP) Model Predictive Controller."""

    def __init__(
        self,
        wheelbase: float = 1.60,
        horizon: int = 14,
        dt_mpc: float = 0.10,
        max_steer: float = 0.52,
        max_steer_rate: float = 1.20,   # rad/s
        max_speed: float = 6.20,
        min_speed: float = 2.25,
    ) -> None:
        self.wheelbase = float(wheelbase)
        self.N = int(horizon)
        self.dt = float(dt_mpc)
        self.max_steer = float(max_steer)
        self.max_steer_rate = float(max_steer_rate)
        self.max_speed = float(max_speed)
        self.min_speed = float(min_speed)

        # Stage & terminal weights tuned for tight cross-track accuracy & smooth steering
        self.w_ey = 30.0
        self.w_epsi = 24.0
        self.w_ey_term = 52.0
        self.w_epsi_term = 34.0
        self.w_u = 0.6
        self.w_du = 36.0

        self.prev_steer = 0.0
        self._warm_u = np.zeros(self.N, dtype=float)

    def reset(self) -> None:
        self.prev_steer = 0.0
        self._warm_u = np.zeros(self.N, dtype=float)

    def _horizon_speed_profile(
        self,
        s_now: float,
        v_now: float,
        track: CircuitTrack,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute curvature- & wet-road-aware reference speed, curvature, and s along horizon."""
        N = self.N
        s_h = np.zeros(N + 1, dtype=float)
        v_h = np.zeros(N + 1, dtype=float)
        k_h = np.zeros(N + 1, dtype=float)

        s_curr = s_now
        v_curr = max(self.min_speed, min(self.max_speed, v_now))
        for k in range(N + 1):
            s_h[k] = s_curr
            _, _, _, kappa = track.sample(s_curr)
            k_h[k] = kappa

            max_k_ahead = abs(kappa)
            wet_ahead = track.is_in_wet_zone(s_curr)
            for ds_p in (2.0, 4.0, 6.5):
                _, _, _, kp = track.sample(s_curr + ds_p)
                max_k_ahead = max(max_k_ahead, abs(kp))
                if track.is_in_wet_zone(s_curr + ds_p):
                    wet_ahead = True

            # Friction-aware lateral acceleration budget
            a_lat_budget = 1.55 if wet_ahead else 4.60
            v_target = min(self.max_speed, math.sqrt(a_lat_budget / (max_k_ahead + 1e-4)))
            v_target = max(self.min_speed, v_target)

            dv_max_up = 2.8 * self.dt
            dv_max_dn = 4.0 * self.dt
            if v_target > v_curr:
                v_curr = min(v_target, v_curr + dv_max_up)
            else:
                v_curr = max(v_target, v_curr - dv_max_dn)
            v_h[k] = v_curr
            s_curr = (s_curr + v_curr * self.dt) % track.length

        return s_h, v_h, k_h

    def compute(
        self,
        state: np.ndarray,
        track: CircuitTrack,
        traffic_states: list[dict[str, float]],
        control_dt: float = 0.05,
    ) -> ControlCommand:
        px, py, psi, v = float(state[0]), float(state[1]), float(state[2]), float(state[3])
        proj = track.project(px, py, psi)

        s_h, v_h, k_h = self._horizon_speed_profile(proj.s, max(v, 2.2), track)

        d_ref = np.zeros(self.N + 1, dtype=float)
        for k in range(self.N + 1):
            shifted_traffic = [
                {
                    "s": (float(ag["s"]) + float(ag["speed"]) * (k * self.dt)) % track.length,
                    "d": float(ag["d"]),
                }
                for ag in traffic_states
            ]
            d_ref[k] = compute_traffic_lane_offset(
                track, s_h[k], shifted_traffic, lookahead_m=15.0, lookbehind_m=4.5, pass_offset=1.08
            )

        N = self.N
        z0 = np.array([proj.d, proj.e_psi], dtype=float)

        Phi = np.zeros((2 * N, 2), dtype=float)
        Gamma = np.zeros((2 * N, N), dtype=float)
        C_vec = np.zeros(2 * N, dtype=float)
        z_ref = np.zeros(2 * N, dtype=float)

        A_list: list[np.ndarray] = []
        B_list: list[np.ndarray] = []
        c_list: list[np.ndarray] = []

        for k in range(N):
            vk = max(1.4, float(v_h[k]))
            kk = float(k_h[k])
            # Linearize tan(delta) around exact curvature feedforward delta_ff = atan(L * kappa)
            delta_ff = float(np.clip(math.atan(self.wheelbase * kk), -self.max_steer, self.max_steer))
            sec2_ff = 1.0 / max(math.cos(delta_ff) ** 2, 0.25)
            tan_ff = math.tan(delta_ff)
            A_k = np.array(
                [
                    [1.0, vk * self.dt],
                    [0.0, 1.0],
                ],
                dtype=float,
            )
            wet_gain = 0.88 if track.is_in_wet_zone(s_h[k]) else 1.0
            B_k = np.array(
                [
                    [0.0],
                    [(vk / self.wheelbase) * self.dt * sec2_ff * wet_gain],
                ],
                dtype=float,
            )
            # First-order Taylor residual: (v/L)*(tan_ff - sec2_ff*delta_ff)*dt - v*kappa*dt
            c_psi = ((vk / self.wheelbase) * wet_gain * (tan_ff - sec2_ff * delta_ff) - vk * kk) * self.dt
            c_k = np.array([0.0, c_psi], dtype=float)
            A_list.append(A_k)
            B_list.append(B_k)
            c_list.append(c_k)

        A_prod = np.eye(2)
        c_acc = np.zeros(2)
        for k in range(N):
            A_k, B_k, c_k = A_list[k], B_list[k], c_list[k]
            A_prod = A_k @ A_prod
            c_acc = A_k @ c_acc + c_k
            Phi[2 * k : 2 * k + 2, :] = A_prod
            C_vec[2 * k : 2 * k + 2] = c_acc

            for j in range(k):
                Gamma[2 * k : 2 * k + 2, j] = A_k @ Gamma[2 * (k - 1) : 2 * k, j]
            Gamma[2 * k : 2 * k + 2, k] = B_k[:, 0]

            d_slope = (d_ref[min(N, k + 1)] - d_ref[k]) / max(v_h[k] * self.dt, 0.25)
            z_ref[2 * k] = d_ref[k + 1]
            z_ref[2 * k + 1] = float(np.clip(math.atan(d_slope), -0.35, 0.35))

        q_diag = np.zeros(2 * N, dtype=float)
        for k in range(N):
            q_diag[2 * k] = self.w_ey_term if k == N - 1 else self.w_ey
            q_diag[2 * k + 1] = self.w_epsi_term if k == N - 1 else self.w_epsi
        Q_bar = np.diag(q_diag)

        D = np.eye(N, dtype=float)
        for k in range(1, N):
            D[k, k - 1] = -1.0
        d0 = np.zeros(N, dtype=float)
        d0[0] = self.prev_steer

        err0 = Phi @ z0 + C_vec - z_ref
        H = 2.0 * (Gamma.T @ Q_bar @ Gamma + self.w_u * np.eye(N) + self.w_du * (D.T @ D))
        H = 0.5 * (H + H.T) + 1e-6 * np.eye(N)
        g = 2.0 * (Gamma.T @ Q_bar @ err0 - self.w_du * (D.T @ d0))

        def qp_obj_and_grad(u: np.ndarray) -> tuple[float, np.ndarray]:
            Hu = H @ u
            val = 0.5 * float(u @ Hu) + float(g @ u)
            grad = Hu + g
            return val, grad

        bounds = [(-self.max_steer, self.max_steer)] * N
        u_init = np.clip(np.append(self._warm_u[1:], self._warm_u[-1]), -self.max_steer, self.max_steer)

        res = minimize(
            qp_obj_and_grad,
            u_init,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 35, "ftol": 1e-9},
        )
        u_opt = np.clip(res.x, -self.max_steer, self.max_steer)
        self._warm_u = u_opt.copy()

        max_delta_step = self.max_steer_rate * control_dt
        steer_cmd = float(
            np.clip(
                u_opt[0],
                self.prev_steer - max_delta_step,
                self.prev_steer + max_delta_step,
            )
        )
        steer_cmd = float(np.clip(steer_cmd, -self.max_steer, self.max_steer))
        self.prev_steer = steer_cmd

        pred_xy = np.zeros((N + 1, 2), dtype=float)
        rx, ry, rpsi = px, py, psi
        pred_xy[0] = [rx, ry]
        for k in range(N):
            vk = float(v_h[k])
            dk = float(u_opt[k])
            rx += vk * math.cos(rpsi) * self.dt
            ry += vk * math.sin(rpsi) * self.dt
            rpsi = wrap_angle(rpsi + (vk / self.wheelbase) * math.tan(dk) * self.dt)
            pred_xy[k + 1] = [rx, ry]

        return ControlCommand(
            steer_rad=steer_cmd,
            target_speed=float(v_h[1]),
            target_d=float(d_ref[0]),
            predicted_xy=pred_xy,
        )
