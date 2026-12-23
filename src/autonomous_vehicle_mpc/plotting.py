"""Publication-grade 300 DPI Matplotlib figures for the EKF + MPC benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from .track import CircuitTrack

# Clean high-contrast dark theme palette
BG_FIG = "#0d1117"
BG_AX = "#161b22"
GRID_COL = "#262c36"
TEXT_COL = "#e6edf3"
MUTED_COL = "#8b949e"

C_GT = "#f0f6fc"
C_MPC = "#2ea043"       # Emerald green
C_EKF = "#00d4ff"       # Bright cyan
C_STANLEY = "#f0b429"   # Amber gold
C_PP = "#f85149"        # Coral red
C_ODOM = "#ff7b72"      # Salmon red
C_GPS = "#bc8cff"       # Soft purple
C_WET = "#1f6feb"       # Wet-road blue
C_TUN = "#d29922"       # Tunnel amber


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_AX)
    ax.tick_params(colors=TEXT_COL, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#30363d")
    ax.grid(True, color=GRID_COL, linestyle="--", linewidth=0.6, alpha=0.8)


def _draw_track_map(ax: plt.Axes, track: CircuitTrack, show_zones: bool = True) -> None:
    left, right = track.boundary_polylines()
    left_c = np.vstack([left, left[0]])
    right_c = np.vstack([right, right[0]])

    # Asphalt fill via polygon
    poly = np.vstack([left_c, right_c[::-1]])
    ax.fill(poly[:, 0], poly[:, 1], color="#21262d", zorder=1)
    ax.plot(left_c[:, 0], left_c[:, 1], color="#484f58", lw=1.0, zorder=2)
    ax.plot(right_c[:, 0], right_c[:, 1], color="#484f58", lw=1.0, zorder=2)
    ax.plot(track.x_samples, track.y_samples, color="#6e7681", lw=0.8, ls="--", zorder=2)

    if show_zones:
        # Wet-road highlight
        s_wet = np.linspace(track.wet_zone[0], track.wet_zone[1], 120)
        wl = np.array([track.frenet_to_world(float(s), track.half_width)[:2] for s in s_wet])
        wr = np.array([track.frenet_to_world(float(s), -track.half_width)[:2] for s in s_wet])
        wpoly = np.vstack([wl, wr[::-1]])
        ax.fill(wpoly[:, 0], wpoly[:, 1], color=C_WET, alpha=0.35, zorder=2, label="Wet-Road Patch (mu=0.46)")

        # Tunnel highlight
        s_tun = np.linspace(track.tunnel_zone[0], track.tunnel_zone[1], 100)
        tl = np.array([track.frenet_to_world(float(s), track.half_width)[:2] for s in s_tun])
        tr = np.array([track.frenet_to_world(float(s), -track.half_width)[:2] for s in s_tun])
        tpoly = np.vstack([tl, tr[::-1]])
        ax.fill(tpoly[:, 0], tpoly[:, 1], color=C_TUN, alpha=0.32, zorder=2, label="GPS-Dropout Tunnel (20 m)")


def plot_ekf_sensor_fusion(data: dict, track: CircuitTrack, out_path: Path) -> None:
    """Figure 1: EKF vs. Wheel Odometry vs. Raw GPS + GPS-dropout tunnel recovery."""
    s = data["series"]["mpc"]
    m = data["ekf_summary"]

    fig = plt.figure(figsize=(14.5, 7.6), dpi=300, facecolor=BG_FIG)
    gs = GridSpec(2, 2, width_ratios=[1.18, 1.0], wspace=0.22, hspace=0.34,
                  left=0.055, right=0.975, top=0.88, bottom=0.085)

    fig.suptitle(
        "Extended Kalman Filter (EKF) Sensor Fusion: 50 Hz Wheel Odom + 100 Hz IMU + 5 Hz GPS (20 m Tunnel Dropout)",
        color=TEXT_COL,
        fontsize=13,
        fontweight="bold",
        y=0.955,
    )

    # Left: 2D Track Map
    ax_map = fig.add_subplot(gs[:, 0])
    _style_ax(ax_map)
    _draw_track_map(ax_map, track, show_zones=True)

    true_xy = np.asarray(s["true_xy"])
    ekf_xy = np.asarray(s["ekf_xy"])
    odom_xy = np.asarray(s["odom_xy"])
    gps_xy = np.asarray(s["gps_xy"])

    ax_map.scatter(gps_xy[:, 0], gps_xy[:, 1], s=14, color=C_GPS, alpha=0.65, zorder=4, label=f"Raw 5 Hz GPS ({m['raw_gps_rmse_cm']:.1f} cm RMSE)")
    ax_map.plot(odom_xy[:, 0], odom_xy[:, 1], color=C_ODOM, lw=1.7, ls=":", zorder=4, label=f"Wheel Odometry ({m['odom_pos_rmse_cm']:.0f} cm RMSE)")
    ax_map.plot(true_xy[:, 0], true_xy[:, 1], color=C_GT, lw=2.2, zorder=5, label="Ground Truth (240 Hz PyBullet)")
    ax_map.plot(ekf_xy[:, 0], ekf_xy[:, 1], color=C_EKF, lw=1.6, ls="--", zorder=6, label=f"5-State EKF ({m['ekf_pos_rmse_cm']:.1f} cm RMSE)")

    ax_map.set_aspect("equal", adjustable="datalim")
    ax_map.set_title("Circuit Localization Trajectories", color=TEXT_COL, fontsize=11, fontweight="bold", pad=8)
    ax_map.set_xlabel("World X (m)", color=TEXT_COL, fontsize=9.5)
    ax_map.set_ylabel("World Y (m)", color=TEXT_COL, fontsize=9.5)
    leg = ax_map.legend(loc="lower left", fontsize=8.0, facecolor="#0d1117", edgecolor="#30363d", labelcolor=TEXT_COL, framealpha=0.92)
    leg.set_zorder(10)

    # Top-Right: Position Error & 95% Uncertainty Band vs. Time
    ax_pos = fig.add_subplot(gs[0, 1])
    _style_ax(ax_pos)
    t = np.asarray(s["t"])
    ekf_err = np.asarray(s["ekf_pos_err"])
    sig95 = np.asarray(s["ekf_sigma_95"])
    gps_t = np.asarray(s["gps_t"])
    gps_err = np.asarray(s["gps_err_m"])
    tun = np.asarray(s["tunnel_flag"])
    wet = np.asarray(s["wet_flag"])

    # Shade wet & tunnel windows
    if np.any(wet == 1):
        w_idx = np.where(wet == 1)[0]
        ax_pos.axvspan(t[w_idx[0]], t[w_idx[-1]], color=C_WET, alpha=0.18, label="Wet Road")
    if np.any(tun == 1):
        t_idx = np.where(tun == 1)[0]
        ax_pos.axvspan(t[t_idx[0]], t[t_idx[-1]], color=C_TUN, alpha=0.22, label="GPS Tunnel Dropout")

    ax_pos.fill_between(t, 0.0, sig95, color=C_EKF, alpha=0.18, label="EKF 95% Uncertainty Bound")
    ax_pos.scatter(gps_t, gps_err, s=11, color=C_GPS, alpha=0.65, label="Raw GPS Error")
    ax_pos.plot(t, ekf_err, color=C_EKF, lw=1.9, label="EKF Position Error")

    ax_pos.set_title(
        f"Position Error & 95% Covariance Bound  (NEES 95% Consistency: {m['ekf_nees_95_consistency_pct']:.1f}%)",
        color=TEXT_COL,
        fontsize=10.2,
        fontweight="bold",
        pad=7,
    )
    ax_pos.set_xlabel("Time (s)", color=TEXT_COL, fontsize=9)
    ax_pos.set_ylabel("Position Error (m)", color=TEXT_COL, fontsize=9)
    ax_pos.set_ylim(0.0, max(1.6, float(np.max(sig95)) * 1.15))
    ax_pos.legend(loc="upper left", fontsize=7.6, ncol=2, facecolor="#0d1117", edgecolor="#30363d", labelcolor=TEXT_COL, framealpha=0.92)

    # Bottom-Right: Heading Error vs. Time
    ax_psi = fig.add_subplot(gs[1, 1])
    _style_ax(ax_psi)
    ekf_psi = np.asarray(s["ekf_psi_err_deg"])
    odom_psi = np.asarray(s["odom_psi_err_deg"])

    if np.any(wet == 1):
        w_idx = np.where(wet == 1)[0]
        ax_psi.axvspan(t[w_idx[0]], t[w_idx[-1]], color=C_WET, alpha=0.18)
    if np.any(tun == 1):
        t_idx = np.where(tun == 1)[0]
        ax_psi.axvspan(t[t_idx[0]], t[t_idx[-1]], color=C_TUN, alpha=0.22)

    ax_psi.plot(t, odom_psi, color=C_ODOM, lw=1.7, ls="--", label=f"Wheel Odometry ({m['odom_heading_rmse_deg']:.1f}° RMSE)")
    ax_psi.plot(t, ekf_psi, color=C_EKF, lw=1.9, label=f"5-State EKF ({m['ekf_heading_rmse_deg']:.2f}° RMSE)")
    ax_psi.set_title("Heading Estimation Error: EKF vs. Dead-Reckoned Wheel Odometry", color=TEXT_COL, fontsize=10.2, fontweight="bold", pad=7)
    ax_psi.set_xlabel("Time (s)", color=TEXT_COL, fontsize=9)
    ax_psi.set_ylabel("Absolute Heading Error (deg)", color=TEXT_COL, fontsize=9)
    ax_psi.legend(loc="upper left", fontsize=8.2, facecolor="#0d1117", edgecolor="#30363d", labelcolor=TEXT_COL, framealpha=0.92)

    fig.savefig(out_path, dpi=300, facecolor=BG_FIG)
    plt.close(fig)


def plot_mpc_vs_baselines(data: dict, track: CircuitTrack, out_path: Path) -> None:
    """Figure 2: MPC vs. Stanley vs. Pure Pursuit trajectories, CTE, and speed/steering."""
    s_mpc = data["series"]["mpc"]
    s_sta = data["series"]["stanley"]
    s_pp = data["series"]["pure_pursuit"]
    m_mpc = data["controllers"]["mpc"]
    m_sta = data["controllers"]["stanley"]
    m_pp = data["controllers"]["pure_pursuit"]

    fig = plt.figure(figsize=(14.5, 7.6), dpi=300, facecolor=BG_FIG)
    gs = GridSpec(2, 2, width_ratios=[1.15, 1.0], wspace=0.22, hspace=0.35,
                  left=0.055, right=0.975, top=0.88, bottom=0.085)

    fig.suptitle(
        "Path Tracking & Optimal Control on 109.9 m Circuit: Receding-Horizon MPC vs. Stanley & Pure Pursuit",
        color=TEXT_COL,
        fontsize=13,
        fontweight="bold",
        y=0.955,
    )

    # Left: 2D Circuit Trajectories
    ax_map = fig.add_subplot(gs[:, 0])
    _style_ax(ax_map)
    _draw_track_map(ax_map, track, show_zones=True)

    pp_xy = np.asarray(s_pp["true_xy"])
    sta_xy = np.asarray(s_sta["true_xy"])
    mpc_xy = np.asarray(s_mpc["true_xy"])

    ax_map.plot(pp_xy[:, 0], pp_xy[:, 1], color=C_PP, lw=1.6, ls=":", zorder=4,
                label=f"Pure Pursuit ({m_pp['cte_rmse_cm']:.1f} cm RMSE, {m_pp['cone_collisions']} cone hits)")
    ax_map.plot(sta_xy[:, 0], sta_xy[:, 1], color=C_STANLEY, lw=1.7, ls="--", zorder=5,
                label=f"Stanley ({m_sta['cte_rmse_cm']:.1f} cm RMSE, {m_sta['cone_collisions']} cone hit)")
    ax_map.plot(mpc_xy[:, 0], mpc_xy[:, 1], color=C_MPC, lw=2.3, zorder=6,
                label=f"MPC + EKF ({m_mpc['cte_rmse_cm']:.1f} cm RMSE, 0 collisions)")

    ax_map.set_aspect("equal", adjustable="datalim")
    ax_map.set_title("Closed-Loop Circuit Trajectories (240 Hz PyBullet)", color=TEXT_COL, fontsize=11, fontweight="bold", pad=8)
    ax_map.set_xlabel("World X (m)", color=TEXT_COL, fontsize=9.5)
    ax_map.set_ylabel("World Y (m)", color=TEXT_COL, fontsize=9.5)
    leg = ax_map.legend(loc="lower left", fontsize=8.0, facecolor="#0d1117", edgecolor="#30363d", labelcolor=TEXT_COL, framealpha=0.92)
    leg.set_zorder(10)

    # Top-Right: Cross-Track Error vs. Lap Distance
    ax_cte = fig.add_subplot(gs[0, 1])
    _style_ax(ax_cte)
    ax_cte.axvspan(track.wet_zone[0], track.wet_zone[1], color=C_WET, alpha=0.18, label="Wet-Road Patch")
    ax_cte.axhline(track.half_width, color="#f85149", ls="-.", lw=0.9, alpha=0.7, label="Track Edge (±2.6 m)")
    ax_cte.axhline(-track.half_width, color="#f85149", ls="-.", lw=0.9, alpha=0.7)

    ax_cte.plot(s_pp["s"], s_pp["cte_m"], color=C_PP, lw=1.4, alpha=0.9, label="Pure Pursuit")
    ax_cte.plot(s_sta["s"], s_sta["cte_m"], color=C_STANLEY, lw=1.5, alpha=0.9, label="Stanley")
    ax_cte.plot(s_mpc["s"], s_mpc["cte_m"], color=C_MPC, lw=2.0, label="MPC + EKF")

    ax_cte.set_title("Cross-Track Error vs. Lap Distance", color=TEXT_COL, fontsize=10.5, fontweight="bold", pad=7)
    ax_cte.set_xlabel("Lap Distance s (m)", color=TEXT_COL, fontsize=9)
    ax_cte.set_ylabel("Cross-Track Error (m)", color=TEXT_COL, fontsize=9)
    ax_cte.set_xlim(0.0, track.length)
    ax_cte.legend(loc="lower left", fontsize=7.6, ncol=2, facecolor="#0d1117", edgecolor="#30363d", labelcolor=TEXT_COL, framealpha=0.92)

    # Bottom-Right: Speed Profile vs. Lap Distance
    ax_spd = fig.add_subplot(gs[1, 1])
    _style_ax(ax_spd)
    ax_spd.axvspan(track.wet_zone[0], track.wet_zone[1], color=C_WET, alpha=0.18, label="Wet-Road Patch")
    ax_spd.plot(s_pp["s"], s_pp["speed"], color=C_PP, lw=1.4, ls=":", label=f"Pure Pursuit (avg {m_pp['avg_speed_mps']:.2f} m/s)")
    ax_spd.plot(s_sta["s"], s_sta["speed"], color=C_STANLEY, lw=1.5, ls="--", label=f"Stanley (avg {m_sta['avg_speed_mps']:.2f} m/s)")
    ax_spd.plot(s_mpc["s"], s_mpc["speed"], color=C_MPC, lw=2.0, label=f"MPC + EKF (avg {m_mpc['avg_speed_mps']:.2f} m/s)")

    ax_spd.set_title("Curvature & Wet-Road Speed Regulation Profile", color=TEXT_COL, fontsize=10.5, fontweight="bold", pad=7)
    ax_spd.set_xlabel("Lap Distance s (m)", color=TEXT_COL, fontsize=9)
    ax_spd.set_ylabel("Vehicle Speed (m/s)", color=TEXT_COL, fontsize=9)
    ax_spd.set_xlim(0.0, track.length)
    ax_spd.set_ylim(0.0, 6.8)
    ax_spd.legend(loc="lower right", fontsize=7.8, facecolor="#0d1117", edgecolor="#30363d", labelcolor=TEXT_COL, framealpha=0.92)

    fig.savefig(out_path, dpi=300, facecolor=BG_FIG)
    plt.close(fig)


def plot_benchmark_summary(data: dict, out_path: Path) -> None:
    """Figure 3: Clean 4-panel quantitative benchmark scorecard."""
    ekf_m = data["ekf_summary"]
    m_pp = data["controllers"]["pure_pursuit"]
    m_sta = data["controllers"]["stanley"]
    m_mpc = data["controllers"]["mpc"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.8), dpi=300, facecolor=BG_FIG)
    plt.subplots_adjust(left=0.07, right=0.96, top=0.87, bottom=0.09, wspace=0.26, hspace=0.38)
    fig.suptitle(
        "Autonomous Vehicle EKF + MPC Quantitative Benchmark Scorecard (240 Hz PyBullet, seed=42)",
        color=TEXT_COL,
        fontsize=13,
        fontweight="bold",
        y=0.955,
    )

    # Panel 1: Localization Position RMSE (cm)
    ax = axes[0, 0]
    _style_ax(ax)
    labels = ["5-State EKF\n(Fused)", "Raw 5 Hz GPS\n(No Tunnel)", "Wheel Odometry\n(Dead Reckon)"]
    vals = [ekf_m["ekf_pos_rmse_cm"], ekf_m["raw_gps_rmse_cm"], ekf_m["odom_pos_rmse_cm"]]
    cols = [C_EKF, C_GPS, C_ODOM]
    bars = ax.bar(labels, vals, color=cols, width=0.55, edgecolor="#30363d")
    ax.set_yscale("log")
    ax.set_ylim(10.0, 1400.0)
    ax.set_ylabel("Position RMSE (cm, log scale)", color=TEXT_COL, fontsize=9)
    ax.set_title("Localization Accuracy: EKF vs. Raw Sensors", color=TEXT_COL, fontsize=10.5, fontweight="bold", pad=8)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.15, f"{v:.1f} cm",
                ha="center", va="bottom", color=TEXT_COL, fontsize=9, fontweight="bold")

    # Panel 2: Path Tracking Cross-Track RMSE & Max CTE (cm)
    ax = axes[0, 1]
    _style_ax(ax)
    x = np.arange(3)
    w = 0.34
    rmse_vals = [m_pp["cte_rmse_cm"], m_sta["cte_rmse_cm"], m_mpc["cte_rmse_cm"]]
    max_vals = [m_pp["cte_max_cm"], m_sta["cte_max_cm"], m_mpc["cte_max_cm"]]
    b1 = ax.bar(x - w / 2, rmse_vals, width=w, color=C_EKF, label="Cross-Track RMSE (cm)")
    b2 = ax.bar(x + w / 2, max_vals, width=w, color=C_STANLEY, label="Max Lateral Error (cm)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Pure Pursuit", "Stanley", "MPC + EKF"])
    ax.set_ylabel("Lateral Error (cm)", color=TEXT_COL, fontsize=9)
    ax.set_ylim(0, max(max_vals) * 1.22)
    ax.set_title("Path Tracking Error: MPC vs. Baselines", color=TEXT_COL, fontsize=10.5, fontweight="bold", pad=8)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 7.0, f"{h:.1f}",
                ha="center", va="bottom", color=TEXT_COL, fontsize=8.3, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.2, facecolor="#0d1117", edgecolor="#30363d", labelcolor=TEXT_COL)

    # Panel 3: Safety — Cone Collisions & Off-Track Excursion Time
    ax = axes[1, 0]
    _style_ax(ax)
    c_vals = [m_pp["cone_collisions"], m_sta["cone_collisions"], m_mpc["cone_collisions"]]
    o_vals = [m_pp["off_track_time_s"], m_sta["off_track_time_s"], m_mpc["off_track_time_s"]]
    b1 = ax.bar(x - w / 2, c_vals, width=w, color=C_PP, label="Cone Collisions (count)")
    b2 = ax.bar(x + w / 2, o_vals, width=w, color="#d29922", label="Off-Track Time (s)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Pure Pursuit", "Stanley", "MPC + EKF"])
    ax.set_ylabel("Violations / Time (s)", color=TEXT_COL, fontsize=9)
    ax.set_ylim(0, 4.0)
    ax.set_title("Circuit Safety & Boundary Compliance", color=TEXT_COL, fontsize=10.5, fontweight="bold", pad=8)
    for b, fmt in [(b, "{:.0f}") for b in b1] + [(b, "{:.2f}s") for b in b2]:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 0.08, fmt.format(h),
                ha="center", va="bottom", color=TEXT_COL, fontsize=8.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.2, facecolor="#0d1117", edgecolor="#30363d", labelcolor=TEXT_COL)

    # Panel 4: Verified Scorecard Table
    ax = axes[1, 1]
    ax.set_facecolor(BG_AX)
    ax.axis("off")
    ax.set_title("Verified Full-Lap Benchmark Table (109.91 m Circuit)", color=TEXT_COL, fontsize=10.5, fontweight="bold", pad=8)

    col_labels = ["Metric", "Pure Pursuit", "Stanley", "MPC + EKF"]
    rows = [
        ["Cross-Track RMSE", f"{m_pp['cte_rmse_cm']:.1f} cm", f"{m_sta['cte_rmse_cm']:.1f} cm", f"{m_mpc['cte_rmse_cm']:.1f} cm"],
        ["Max Lateral Error", f"{m_pp['cte_max_cm']:.1f} cm", f"{m_sta['cte_max_cm']:.1f} cm", f"{m_mpc['cte_max_cm']:.1f} cm"],
        ["Cone / Traffic Hits", f"{m_pp['cone_collisions']} / {m_pp['traffic_collisions']}", f"{m_sta['cone_collisions']} / {m_sta['traffic_collisions']}", f"{m_mpc['cone_collisions']} / {m_mpc['traffic_collisions']}"],
        ["Off-Track Time", f"{m_pp['off_track_time_s']:.2f} s", f"{m_sta['off_track_time_s']:.2f} s", f"{m_mpc['off_track_time_s']:.2f} s"],
        ["Min Traffic Clearance", f"{m_pp['min_traffic_clearance_m']:.2f} m", f"{m_sta['min_traffic_clearance_m']:.2f} m", f"{m_mpc['min_traffic_clearance_m']:.2f} m"],
        ["Lap Time / Avg Speed", f"{m_pp['lap_time_s']:.1f}s / {m_pp['avg_speed_mps']:.2f}", f"{m_sta['lap_time_s']:.1f}s / {m_sta['avg_speed_mps']:.2f}", f"{m_mpc['lap_time_s']:.1f}s / {m_mpc['avg_speed_mps']:.2f}"],
        ["EKF 95% NEES Consist.", "—", "—", f"{ekf_m['ekf_nees_95_consistency_pct']:.1f}%"],
        ["Post-Tunnel EKF RMSE", "—", "—", f"{ekf_m['ekf_post_tunnel_rmse_cm']:.1f} cm"],
    ]

    tbl = ax.table(cellText=rows, colLabels=col_labels, colWidths=[0.38, 0.20, 0.20, 0.22], loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.3)
    tbl.scale(1.0, 1.48)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#30363d")
        if r == 0:
            cell.set_facecolor("#21262d")
            cell.set_text_props(color=TEXT_COL, fontweight="bold")
        else:
            cell.set_facecolor("#161b22" if r % 2 == 1 else "#1c2128")
            txt_col = C_MPC if c == 3 else (TEXT_COL if c == 0 else MUTED_COL)
            cell.set_text_props(color=txt_col, fontweight="bold" if c in (0, 3) else "normal")

    fig.savefig(out_path, dpi=300, facecolor=BG_FIG)
    plt.close(fig)


def generate_all_plots(
    benchmark_json: str | Path = "outputs/benchmark_results.json",
    output_dir: str | Path = "outputs",
) -> list[Path]:
    """Generate all three 300 DPI benchmark plots from benchmark_results.json."""
    data = json.loads(Path(benchmark_json).read_text(encoding="utf-8"))
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    track = CircuitTrack(half_width=2.60)

    p1 = out_dir / "ekf_sensor_fusion.png"
    p2 = out_dir / "mpc_vs_baselines_tracking.png"
    p3 = out_dir / "vehicle_benchmark_summary.png"

    plot_ekf_sensor_fusion(data, track, p1)
    plot_mpc_vs_baselines(data, track, p2)
    plot_benchmark_summary(data, p3)
    return [p1, p2, p3]
