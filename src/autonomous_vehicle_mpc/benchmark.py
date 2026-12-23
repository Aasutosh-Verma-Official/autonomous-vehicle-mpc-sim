"""Deterministic seed=42 benchmark suite for EKF Sensor Fusion & MPC vs. Baselines.

Runs all three controllers (Pure Pursuit, Stanley, Receding-Horizon MPC) over a full
closed-loop lap of the 240 Hz PyBullet circuit with wet-road friction drop, 20 m GPS
tunnel dropout, and two moving traffic vehicles, then saves exact metrics and
trajectories to outputs/benchmark_results.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from .controllers import ControlCommand, MPCController, PurePursuitController, StanleyController
from .ekf import MultiRateSensorSuite, SensorNoiseConfig, VehicleEKF
from .scene import AutonomousCircuitEnv
from .track import wrap_angle


def run_controller_episode(
    controller_name: str,
    seed: int = 42,
    max_time_s: float = 34.0,
    control_hz: float = 20.0,
    record_hz: float = 20.0,
) -> dict[str, object]:
    """Run one deterministic full-lap PyBullet episode and collect verified metrics."""
    env = AutonomousCircuitEnv(gui=False)
    try:
        true_st = env.reset(s_start=1.5, d_start=0.0)
        init_vec = np.array([true_st["x"], true_st["y"], true_st["psi"], 0.0, 0.0], dtype=float)
        ekf = VehicleEKF(wheelbase=env.geom.wheelbase, init_state=init_vec)
        sensors = MultiRateSensorSuite(
            init_pose=(true_st["x"], true_st["y"], true_st["psi"]),
            wheelbase=env.geom.wheelbase,
            config=SensorNoiseConfig(),
            seed=seed,
        )

        if controller_name == "mpc":
            ctrl = MPCController(wheelbase=env.geom.wheelbase)
        elif controller_name == "stanley":
            ctrl = StanleyController(wheelbase=env.geom.wheelbase)
        elif controller_name == "pure_pursuit":
            ctrl = PurePursuitController(wheelbase=env.geom.wheelbase)
        else:
            raise ValueError(f"Unknown controller: {controller_name}")
        ctrl.reset()

        ctrl_period = max(1, round((1.0 / env.DT) / control_hz))
        rec_period = max(1, round((1.0 / env.DT) / record_hz))
        ctrl_dt = ctrl_period * env.DT

        cmd = ControlCommand(steer_rad=0.0, target_speed=3.5, target_d=0.0)
        prev_steer_applied = 0.0

        # Accumulators
        cum_s = 0.0
        prev_s = env.track.project(true_st["x"], true_st["y"], true_st["psi"]).s
        lap_completed = False
        lap_time_s = max_time_s

        cone_collisions = 0
        traffic_collisions = 0
        in_cone_contact = False
        in_traffic_contact = False
        off_track_steps = 0
        min_traffic_dist = float("inf")

        # Per-record telemetry series
        t_log: list[float] = []
        s_log: list[float] = []
        true_xy: list[list[float]] = []
        ekf_xy: list[list[float]] = []
        odom_xy: list[list[float]] = []
        gps_xy: list[list[float]] = []
        gps_t: list[float] = []
        gps_err_m: list[float] = []

        ekf_pos_err: list[float] = []
        odom_pos_err: list[float] = []
        ekf_psi_err_deg: list[float] = []
        odom_psi_err_deg: list[float] = []
        ekf_sigma_95: list[float] = []
        nees_list: list[float] = []

        cte_m: list[float] = []
        steer_rad_log: list[float] = []
        steer_rate_log: list[float] = []
        speed_log: list[float] = []
        wet_flag_log: list[int] = []
        tunnel_flag_log: list[int] = []

        max_steps = int(max_time_s / env.DT)
        traffic_states = [env.track.traffic_state_at(sp, 0.0) for sp in env.track.traffic_specs]

        for step_idx in range(max_steps):
            proj_true = env.track.project(true_st["x"], true_st["y"], true_st["psi"])
            in_wet = env.track.is_in_wet_zone(proj_true.s)
            in_tunnel = env.track.is_in_tunnel(proj_true.s)

            # Control update at 20 Hz using EKF state feedback
            if step_idx % ctrl_period == 0:
                if controller_name == "mpc":
                    cmd = ctrl.compute(ekf.x, env.track, traffic_states, control_dt=ctrl_dt)
                else:
                    cmd = ctrl.compute(ekf.x, env.track, traffic_states)
                steer_rate = (cmd.steer_rad - prev_steer_applied) / ctrl_dt
                prev_steer_applied = cmd.steer_rad
            else:
                steer_rate = 0.0

            # Physics step at 240 Hz
            true_st, traffic_states = env.step(cmd.steer_rad, cmd.target_speed)

            # Multi-rate sensor fusion update
            sens = sensors.step(
                step_idx=step_idx,
                dt=env.DT,
                true_state=true_st,
                steer_cmd=cmd.steer_rad,
                in_wet_zone=in_wet,
                in_tunnel=in_tunnel,
                ekf=ekf,
            )

            # Track lap progress
            proj_after = env.track.project(true_st["x"], true_st["y"], true_st["psi"])
            ds = env.track.forward_distance(prev_s, proj_after.s)
            if ds > -1.0:
                cum_s += ds
            prev_s = proj_after.s

            # Collision & off-track tracking
            cone_hit, traffic_hit, t_dist = env.check_collisions()
            min_traffic_dist = min(min_traffic_dist, t_dist)
            if cone_hit and not in_cone_contact:
                cone_collisions += 1
            if traffic_hit and not in_traffic_contact:
                traffic_collisions += 1
            in_cone_contact = cone_hit
            in_traffic_contact = traffic_hit

            if abs(proj_after.d) > env.track.half_width:
                off_track_steps += 1

            # Record GPS errors when fix arrives
            if sens["gps_fix"] is not None:
                gfix = sens["gps_fix"]
                gps_xy.append([float(gfix[0]), float(gfix[1])])
                gps_t.append(float(env.sim_time))
                gps_err_m.append(float(math.hypot(gfix[0] - true_st["x"], gfix[1] - true_st["y"])))

            # Log telemetry at 20 Hz
            if step_idx % rec_period == 0:
                ekf_st = sens["ekf_state"]
                od_st = sens["odom_pose"]
                e_ekf = math.hypot(float(ekf_st[0]) - true_st["x"], float(ekf_st[1]) - true_st["y"])
                e_od = math.hypot(float(od_st[0]) - true_st["x"], float(od_st[1]) - true_st["y"])
                h_ekf = abs(math.degrees(wrap_angle(float(ekf_st[2]) - true_st["psi"])))
                h_od = abs(math.degrees(wrap_angle(float(od_st[2]) - true_st["psi"])))
                a95, _, _ = sens["ellipse_95"]

                t_log.append(float(env.sim_time))
                s_log.append(float(cum_s))
                true_xy.append([true_st["x"], true_st["y"]])
                ekf_xy.append([float(ekf_st[0]), float(ekf_st[1])])
                odom_xy.append([float(od_st[0]), float(od_st[1])])

                ekf_pos_err.append(float(e_ekf))
                odom_pos_err.append(float(e_od))
                ekf_psi_err_deg.append(float(h_ekf))
                odom_psi_err_deg.append(float(h_od))
                ekf_sigma_95.append(float(a95))
                nees_list.append(float(sens["nees"]))

                # Cross-track error relative to the planned reference lateral offset d_target
                cte_m.append(float(proj_after.d - cmd.target_d))
                steer_rad_log.append(float(cmd.steer_rad))
                steer_rate_log.append(float(steer_rate))
                speed_log.append(float(true_st["speed"]))
                wet_flag_log.append(1 if in_wet else 0)
                tunnel_flag_log.append(1 if in_tunnel else 0)

            if cum_s >= env.track.length:
                lap_completed = True
                lap_time_s = float(env.sim_time)
                break

        # Compute summary metrics
        cte_arr = np.asarray(cte_m, dtype=float)
        ekf_arr = np.asarray(ekf_pos_err, dtype=float)
        od_arr = np.asarray(odom_pos_err, dtype=float)
        gps_arr = np.asarray(gps_err_m, dtype=float) if gps_err_m else np.array([0.0])
        h_ekf_arr = np.asarray(ekf_psi_err_deg, dtype=float)
        h_od_arr = np.asarray(odom_psi_err_deg, dtype=float)
        sr_arr = np.asarray(steer_rate_log, dtype=float)
        sp_arr = np.asarray(speed_log, dtype=float)
        nees_arr = np.asarray(nees_list, dtype=float)
        tun_arr = np.asarray(tunnel_flag_log, dtype=int)

        tunnel_ekf_peak_cm = float(np.max(ekf_arr[tun_arr == 1]) * 100.0) if np.any(tun_arr == 1) else 0.0
        post_tunnel_idx = np.where(tun_arr == 1)[0]
        if len(post_tunnel_idx) > 0 and post_tunnel_idx[-1] + 15 < len(ekf_arr):
            post_tun_rmse_cm = float(
                np.sqrt(np.mean(ekf_arr[post_tunnel_idx[-1] + 10 :] ** 2)) * 100.0
            )
        else:
            post_tun_rmse_cm = float(np.sqrt(np.mean(ekf_arr**2)) * 100.0)

        metrics = {
            "controller": controller_name,
            "lap_completed": bool(lap_completed),
            "distance_m": round(float(cum_s), 2),
            "track_length_m": round(float(env.track.length), 2),
            "lap_time_s": round(float(lap_time_s), 2),
            "avg_speed_mps": round(float(np.mean(sp_arr)), 2),
            "cte_rmse_cm": round(float(np.sqrt(np.mean(cte_arr**2)) * 100.0), 2),
            "cte_max_cm": round(float(np.max(np.abs(cte_arr)) * 100.0), 2),
            "steer_rate_rms_radps": round(float(np.sqrt(np.mean(sr_arr**2))), 3),
            "cone_collisions": int(cone_collisions),
            "traffic_collisions": int(traffic_collisions),
            "total_collisions": int(cone_collisions + traffic_collisions),
            "off_track_time_s": round(float(off_track_steps * env.DT), 2),
            "min_traffic_clearance_m": round(float(min_traffic_dist), 2),
            "ekf_pos_rmse_cm": round(float(np.sqrt(np.mean(ekf_arr**2)) * 100.0), 2),
            "ekf_pos_max_cm": round(float(np.max(ekf_arr) * 100.0), 2),
            "ekf_heading_rmse_deg": round(float(np.sqrt(np.mean(h_ekf_arr**2))), 2),
            "ekf_nees_95_consistency_pct": round(float(np.mean(nees_arr <= 5.991) * 100.0), 1),
            "ekf_tunnel_peak_err_cm": round(tunnel_ekf_peak_cm, 2),
            "ekf_post_tunnel_rmse_cm": round(post_tun_rmse_cm, 2),
            "odom_pos_rmse_cm": round(float(np.sqrt(np.mean(od_arr**2)) * 100.0), 2),
            "odom_final_drift_cm": round(float(od_arr[-1] * 100.0), 2),
            "odom_heading_rmse_deg": round(float(np.sqrt(np.mean(h_od_arr**2))), 2),
            "raw_gps_rmse_cm": round(float(np.sqrt(np.mean(gps_arr**2)) * 100.0), 2),
        }

        return {
            "metrics": metrics,
            "series": {
                "t": t_log,
                "s": s_log,
                "true_xy": true_xy,
                "ekf_xy": ekf_xy,
                "odom_xy": odom_xy,
                "gps_xy": gps_xy,
                "gps_t": gps_t,
                "gps_err_m": gps_err_m,
                "ekf_pos_err": ekf_pos_err,
                "odom_pos_err": odom_pos_err,
                "ekf_psi_err_deg": ekf_psi_err_deg,
                "odom_psi_err_deg": odom_psi_err_deg,
                "ekf_sigma_95": ekf_sigma_95,
                "nees": nees_list,
                "cte_m": cte_m,
                "steer_rad": steer_rad_log,
                "steer_rate": steer_rate_log,
                "speed": speed_log,
                "wet_flag": wet_flag_log,
                "tunnel_flag": tunnel_flag_log,
            },
        }
    finally:
        env.close()


def run_full_benchmark(
    output_json: str | Path = "outputs/benchmark_results.json",
    seed: int = 42,
) -> dict[str, object]:
    """Run Pure Pursuit, Stanley, and MPC episodes and save verified results JSON."""
    results: dict[str, object] = {
        "seed": seed,
        "physics_hz": 240,
        "control_hz": 20,
        "controllers": {},
        "series": {},
    }

    for name in ("pure_pursuit", "stanley", "mpc"):
        ep = run_controller_episode(name, seed=seed)
        results["controllers"][name] = ep["metrics"]
        results["series"][name] = ep["series"]

    # Highlight EKF sensor fusion metrics from the flagship MPC + EKF run
    mpc_m = results["controllers"]["mpc"]
    results["ekf_summary"] = {
        "ekf_pos_rmse_cm": mpc_m["ekf_pos_rmse_cm"],
        "ekf_pos_max_cm": mpc_m["ekf_pos_max_cm"],
        "ekf_heading_rmse_deg": mpc_m["ekf_heading_rmse_deg"],
        "ekf_nees_95_consistency_pct": mpc_m["ekf_nees_95_consistency_pct"],
        "ekf_tunnel_peak_err_cm": mpc_m["ekf_tunnel_peak_err_cm"],
        "ekf_post_tunnel_rmse_cm": mpc_m["ekf_post_tunnel_rmse_cm"],
        "odom_pos_rmse_cm": mpc_m["odom_pos_rmse_cm"],
        "odom_final_drift_cm": mpc_m["odom_final_drift_cm"],
        "odom_heading_rmse_deg": mpc_m["odom_heading_rmse_deg"],
        "raw_gps_rmse_cm": mpc_m["raw_gps_rmse_cm"],
        "ekf_vs_odom_pos_reduction_pct": round(
            100.0 * (1.0 - mpc_m["ekf_pos_rmse_cm"] / max(mpc_m["odom_pos_rmse_cm"], 1e-6)), 1
        ),
        "ekf_vs_gps_pos_reduction_pct": round(
            100.0 * (1.0 - mpc_m["ekf_pos_rmse_cm"] / max(mpc_m["raw_gps_rmse_cm"], 1e-6)), 1
        ),
    }

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
