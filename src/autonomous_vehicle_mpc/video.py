"""1280x720 split-screen demo video renderer for Autonomous Vehicle EKF + MPC.

Left panel  (640x720): Live 3D PyBullet chase camera through wet road, traffic, and GPS tunnel.
Right panel (640x720): Live telemetry & planning HUD with glowing green MPC receding-horizon
                       trajectory cone, live cyan EKF 95% covariance ellipse, and status badges.
Encodes to H.264 Main (level 3.1, yuv420p, +faststart) balanced at ~1.2-1.6 MB.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .controllers import ControlCommand, MPCController
from .ekf import MultiRateSensorSuite, SensorNoiseConfig, VehicleEKF
from .scene import AutonomousCircuitEnv
from .track import CircuitTrack


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


class TelemetryHUDRenderer:
    """Fast, razor-sharp Pillow renderer for the 640x720 right-hand telemetry & planning HUD."""

    def __init__(self, track: CircuitTrack, width: int = 640, height: int = 720) -> None:
        self.track = track
        self.W = width
        self.H = height
        self.font_title = _load_font(18, bold=True)
        self.font_sub = _load_font(13, bold=False)
        self.font_badge = _load_font(13, bold=True)
        self.font_val = _load_font(19, bold=True)
        self.font_lbl = _load_font(11, bold=False)

        # World-to-pixel transform for the 2D circuit map area (x in [24, 616], y in [58, 478])
        xs = track.x_samples
        ys = track.y_samples
        self.x_min, self.x_max = float(np.min(xs) - 4.8), float(np.max(xs) + 4.8)
        self.y_min, self.y_max = float(np.min(ys) - 4.8), float(np.max(ys) + 4.8)

        map_w = 592.0
        map_h = 415.0
        self.scale = min(map_w / (self.x_max - self.x_min), map_h / (self.y_max - self.y_min))
        cx_world = 0.5 * (self.x_min + self.x_max)
        cy_world = 0.5 * (self.y_min + self.y_max)
        self.cx_px = 320.0
        self.cy_px = 266.0
        self.cx_world = cx_world
        self.cy_world = cy_world

        # Pre-render static dark-theme track background for speed
        self._bg_img = self._build_static_background()

    def w2p(self, x: float, y: float) -> tuple[float, float]:
        px = self.cx_px + (x - self.cx_world) * self.scale
        py = self.cy_px - (y - self.cy_world) * self.scale
        return px, py

    def _build_static_background(self) -> Image.Image:
        img = Image.new("RGB", (self.W, self.H), (13, 17, 23))
        draw = ImageDraw.Draw(img)

        # Header bar
        draw.rectangle([0, 0, self.W, 48], fill=(22, 27, 34))
        draw.line([0, 48, self.W, 48], fill=(48, 54, 61), width=1)
        draw.text((18, 12), "LIVE PLANNING & EKF SENSOR FUSION HUD", fill=(230, 237, 243), font=self.font_title)

        # Map panel frame
        draw.rounded_rectangle([14, 56, self.W - 14, 486], radius=10, fill=(19, 24, 31), outline=(48, 54, 61), width=1)

        # Subtle coordinate grid inside map
        for gx in range(-20, 25, 10):
            px, _ = self.w2p(float(gx), 0.0)
            if 20 < px < self.W - 20:
                draw.line([px, 62, px, 480], fill=(30, 36, 44), width=1)
        for gy in range(-15, 20, 5):
            _, py = self.w2p(0.0, float(gy))
            if 62 < py < 480:
                draw.line([20, py, self.W - 20, py], fill=(30, 36, 44), width=1)

        # Draw track asphalt polygon
        left, right = self.track.boundary_polylines()
        left_px = [self.w2p(float(x), float(y)) for x, y in left]
        right_px = [self.w2p(float(x), float(y)) for x, y in right]
        draw.polygon(left_px + right_px[::-1], fill=(38, 44, 52))

        # Wet-road zone polygon (blue)
        s_wet = np.linspace(self.track.wet_zone[0], self.track.wet_zone[1], 80)
        wl = [self.w2p(*self.track.frenet_to_world(float(s), self.track.half_width)[:2]) for s in s_wet]
        wr = [self.w2p(*self.track.frenet_to_world(float(s), -self.track.half_width)[:2]) for s in s_wet]
        draw.polygon(wl + wr[::-1], fill=(24, 64, 118))

        # GPS-dropout tunnel polygon (amber)
        s_tun = np.linspace(self.track.tunnel_zone[0], self.track.tunnel_zone[1], 70)
        tl = [self.w2p(*self.track.frenet_to_world(float(s), self.track.half_width)[:2]) for s in s_tun]
        tr = [self.w2p(*self.track.frenet_to_world(float(s), -self.track.half_width)[:2]) for s in s_tun]
        draw.polygon(tl + tr[::-1], fill=(96, 68, 22))

        # Outer boundaries & centerline
        draw.line(left_px + [left_px[0]], fill=(100, 110, 122), width=2)
        draw.line(right_px + [right_px[0]], fill=(100, 110, 122), width=2)
        center_px = [self.w2p(float(x), float(y)) for x, y in zip(self.track.x_samples[::4], self.track.y_samples[::4])]
        for i in range(0, len(center_px) - 1, 2):
            draw.line([center_px[i], center_px[i + 1]], fill=(120, 128, 138), width=1)

        # Zone map callouts
        wx, wy = self.w2p(9.0, 13.6)
        draw.text((wx - 45, wy - 8), "WET ROAD (mu=0.46)", fill=(96, 175, 255), font=self.font_lbl)
        tx, ty = self.w2p(-16.5, 13.0)
        draw.text((tx - 48, ty - 8), "GPS TUNNEL (NO FIX)", fill=(245, 185, 66), font=self.font_lbl)

        # Compact legend at bottom-left of map box
        ly = 456
        draw.line([28, ly + 6, 48, ly + 6], fill=(46, 230, 108), width=3)
        draw.text((54, ly), "MPC Horizon (N=14)", fill=(210, 220, 230), font=self.font_lbl)
        draw.ellipse([186, ly + 1, 198, ly + 11], outline=(0, 212, 255), width=2)
        draw.text((204, ly), "EKF 95% Ellipse (2.5x)", fill=(210, 220, 230), font=self.font_lbl)
        draw.rectangle([356, ly + 2, 368, ly + 10], fill=(240, 150, 42))
        draw.text((374, ly), "Traffic Vehicles", fill=(210, 220, 230), font=self.font_lbl)

        return img

    def render(
        self,
        true_st: dict[str, float],
        ekf_state: np.ndarray,
        ellipse_95: tuple[float, float, float],
        pred_xy: np.ndarray | None,
        trail_xy: list[tuple[float, float]],
        traffic_states: list[dict[str, float]],
        gps_fix: np.ndarray | None,
        steer_rad: float,
        cte_m: float,
        ekf_err_m: float,
        lap_pct: float,
        in_wet: bool,
        in_tunnel: bool,
        sim_time: float,
        collisions: int,
    ) -> np.ndarray:
        img = self._bg_img.copy()
        draw = ImageDraw.Draw(img)

        # Driven trail
        if len(trail_xy) >= 2:
            pts = [self.w2p(x, y) for x, y in trail_xy]
            draw.line(pts, fill=(46, 160, 67), width=2)

        # Latest GPS fix dot
        if gps_fix is not None and not in_tunnel:
            gx, gy = self.w2p(float(gps_fix[0]), float(gps_fix[1]))
            draw.ellipse([gx - 4, gy - 4, gx + 4, gy + 4], fill=(188, 140, 255))

        # Moving traffic vehicles
        for idx, ag in enumerate(traffic_states):
            tx, ty = self.w2p(float(ag["x"]), float(ag["y"]))
            col = (56, 139, 253) if idx == 0 else (240, 150, 42)
            draw.rounded_rectangle([tx - 7, ty - 5, tx + 7, ty + 5], radius=2, fill=col, outline=(240, 246, 252), width=1)

        # Glowing green MPC receding-horizon predicted trajectory cone
        if pred_xy is not None and len(pred_xy) >= 2:
            pred_pts = [self.w2p(float(p[0]), float(p[1])) for p in pred_xy]
            # Outer soft glow + bright emerald core
            draw.line(pred_pts, fill=(22, 110, 56), width=9)
            draw.line(pred_pts, fill=(56, 245, 128), width=4)
            for k in range(2, len(pred_pts), 3):
                px, py = pred_pts[k]
                draw.ellipse([px - 2.5, py - 2.5, px + 2.5, py + 2.5], fill=(210, 255, 225))

        # Live EKF 95% Covariance Ellipse (2.5x visual scale so growth in tunnel is unmistakable)
        ex, ey = float(ekf_state[0]), float(ekf_state[1])
        a95, b95, ang = ellipse_95
        vis_scale = 2.5
        a_px = max(4.0, a95 * vis_scale * self.scale)
        b_px = max(4.0, b95 * vis_scale * self.scale)
        ecx, ecy = self.w2p(ex, ey)
        ell_pts = []
        for deg in range(0, 360, 12):
            th = math.radians(deg)
            lx = a_px * math.cos(th)
            ly = b_px * math.sin(th)
            rx = lx * math.cos(ang) - ly * math.sin(ang)
            ry = lx * math.sin(ang) + ly * math.cos(ang)
            ell_pts.append((ecx + rx, ecy - ry))
        ell_col = (245, 185, 66) if in_tunnel else (0, 212, 255)
        draw.line(ell_pts + [ell_pts[0]], fill=ell_col, width=2)

        # Ego vehicle marker (bright white arrow)
        vx, vy = self.w2p(true_st["x"], true_st["y"])
        psi = true_st["psi"]
        nose = (vx + 9.0 * math.cos(psi), vy - 9.0 * math.sin(psi))
        rear_l = (vx - 6.0 * math.cos(psi) - 5.0 * math.sin(psi), vy + 6.0 * math.sin(psi) - 5.0 * math.cos(psi))
        rear_r = (vx - 6.0 * math.cos(psi) + 5.0 * math.sin(psi), vy + 6.0 * math.sin(psi) + 5.0 * math.cos(psi))
        draw.polygon([nose, rear_l, rear_r], fill=(240, 246, 252), outline=(0, 212, 255))

        # Status badges row (y = 496..534)
        surf_bg = (22, 68, 128) if in_wet else (26, 56, 38)
        surf_fg = (120, 200, 255) if in_wet else (86, 224, 130)
        surf_txt = "SURFACE: WET PATCH (mu=0.46)" if in_wet else "SURFACE: DRY ASPHALT (mu=1.35)"
        draw.rounded_rectangle([14, 496, 314, 534], radius=7, fill=surf_bg, outline=surf_fg, width=1)
        draw.text((28, 507), surf_txt, fill=surf_fg, font=self.font_badge)

        gps_bg = (110, 68, 16) if in_tunnel else (20, 62, 74)
        gps_fg = (255, 200, 74) if in_tunnel else (72, 224, 255)
        gps_txt = "GPS: TUNNEL DROPOUT (IMU+ODOM)" if in_tunnel else "GPS: LOCKED 5 Hz + IMU + ODOM"
        draw.rounded_rectangle([326, 496, self.W - 14, 534], radius=7, fill=gps_bg, outline=gps_fg, width=1)
        draw.text((340, 507), gps_txt, fill=gps_fg, font=self.font_badge)

        # Telemetry KPI cards (2 rows x 3 cols, y = 546..704)
        cards = [
            ("SPEED", f"{true_st['speed']:.2f} m/s", (230, 237, 243)),
            ("STEER ANGLE", f"{math.degrees(steer_rad):+5.1f} deg", (0, 212, 255)),
            ("CROSS-TRACK ERR", f"{cte_m * 100.0:+5.1f} cm", (86, 224, 130) if abs(cte_m) < 0.7 else (245, 185, 66)),
            ("EKF POS ERROR", f"{ekf_err_m * 100.0:4.1f} cm", (245, 185, 66) if in_tunnel else (0, 212, 255)),
            ("LAP PROGRESS", f"{min(100.0, lap_pct):5.1f}%  ({sim_time:4.1f}s)", (230, 237, 243)),
            ("COLLISIONS", f"{collisions}  (SAFE)" if collisions == 0 else f"{collisions}", (86, 224, 130) if collisions == 0 else (248, 81, 73)),
        ]
        cw, ch = 196, 70
        for idx, (lbl, val, col) in enumerate(cards):
            row = idx // 3
            c = idx % 3
            x0 = 14 + c * (cw + 12)
            y0 = 546 + row * (ch + 12)
            draw.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], radius=8, fill=(22, 27, 34), outline=(48, 54, 61), width=1)
            draw.text((x0 + 12, y0 + 10), lbl, fill=(139, 148, 158), font=self.font_lbl)
            draw.text((x0 + 12, y0 + 30), val, fill=col, font=self.font_val)

        return np.asarray(img, dtype=np.uint8)


def _overlay_left_banner(frame_rgb: np.ndarray, in_wet: bool, in_tunnel: bool) -> np.ndarray:
    img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img)
    font_b = _load_font(16, bold=True)
    font_s = _load_font(12, bold=False)
    draw.rectangle([0, 0, 640, 48], fill=(13, 17, 23))
    draw.line([0, 48, 640, 48], fill=(48, 54, 61), width=1)
    draw.text((16, 8), "240 Hz PyBullet 3D Chase View — Ackermann AV", fill=(230, 237, 243), font=font_b)
    status = "WET S-CHICANE (LOW GRIP)" if in_wet else ("GPS-DROPOUT TUNNEL" if in_tunnel else "DRY CIRCUIT — MPC + EKF")
    col = (96, 190, 255) if in_wet else ((255, 196, 70) if in_tunnel else (86, 224, 130))
    draw.text((16, 28), status, fill=col, font=font_s)
    return np.asarray(img, dtype=np.uint8)


def _encode_frames_to_mp4(raw_path: Path, out_mp4: Path, fps: int, crf: int) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", "1280x720",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", str(raw_path),
        "-c:v", "libx264",
        "-profile:v", "main",
        "-level", "3.1",
        "-pix_fmt", "yuv420p",
        "-crf", str(crf),
        "-preset", "slow",
        "-movflags", "+faststart",
        "-an",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def render_split_screen_demo(
    output_mp4: str | Path = "outputs/autonomous_vehicle_mpc_demo.mp4",
    seed: int = 42,
    fps: int = 20,
    playback_speed: float = 1.25,
) -> dict[str, object]:
    """Simulate full MPC + EKF lap and render balanced 1280x720 split-screen MP4."""
    out_mp4 = Path(output_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    raw_tmp = out_mp4.with_suffix(".rgb24.tmp")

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
        ctrl = MPCController(wheelbase=env.geom.wheelbase)
        ctrl.reset()
        hud = TelemetryHUDRenderer(env.track, width=640, height=720)

        ctrl_period = max(1, round((1.0 / env.DT) / 20.0))
        ctrl_dt = ctrl_period * env.DT
        # Sample video frames at playback_speed / fps seconds of sim time
        frame_period = max(1, round((playback_speed / fps) / env.DT))

        cmd = ControlCommand(steer_rad=0.0, target_speed=3.5, target_d=0.0)
        cum_s = 0.0
        prev_s = env.track.project(true_st["x"], true_st["y"], true_st["psi"]).s
        trail_xy: list[tuple[float, float]] = []
        collisions = 0
        in_contact = False
        traffic_states = [env.track.traffic_state_at(sp, 0.0) for sp in env.track.traffic_specs]

        n_frames = 0
        max_steps = int(32.0 / env.DT)

        with raw_tmp.open("wb") as f_raw:
            for step_idx in range(max_steps):
                proj_true = env.track.project(true_st["x"], true_st["y"], true_st["psi"])
                in_wet = env.track.is_in_wet_zone(proj_true.s)
                in_tunnel = env.track.is_in_tunnel(proj_true.s)

                if step_idx % ctrl_period == 0:
                    cmd = ctrl.compute(ekf.x, env.track, traffic_states, control_dt=ctrl_dt)

                true_st, traffic_states = env.step(cmd.steer_rad, cmd.target_speed)
                sens = sensors.step(
                    step_idx=step_idx,
                    dt=env.DT,
                    true_state=true_st,
                    steer_cmd=cmd.steer_rad,
                    in_wet_zone=in_wet,
                    in_tunnel=in_tunnel,
                    ekf=ekf,
                )

                proj_after = env.track.project(true_st["x"], true_st["y"], true_st["psi"])
                ds = env.track.forward_distance(prev_s, proj_after.s)
                if ds > -1.0:
                    cum_s += ds
                prev_s = proj_after.s

                cone_hit, traf_hit, _ = env.check_collisions()
                if (cone_hit or traf_hit) and not in_contact:
                    collisions += 1
                in_contact = cone_hit or traf_hit

                if step_idx % frame_period == 0:
                    trail_xy.append((true_st["x"], true_st["y"]))
                    left_rgb = env.render_chase_camera(width=640, height=720)
                    left_rgb = _overlay_left_banner(left_rgb, in_wet=in_wet, in_tunnel=in_tunnel)

                    ekf_st = sens["ekf_state"]
                    ekf_err = math.hypot(float(ekf_st[0]) - true_st["x"], float(ekf_st[1]) - true_st["y"])
                    right_rgb = hud.render(
                        true_st=true_st,
                        ekf_state=ekf_st,
                        ellipse_95=sens["ellipse_95"],
                        pred_xy=cmd.predicted_xy,
                        trail_xy=trail_xy,
                        traffic_states=traffic_states,
                        gps_fix=sens["gps_fix"],
                        steer_rad=cmd.steer_rad,
                        cte_m=float(proj_after.d - cmd.target_d),
                        ekf_err_m=ekf_err,
                        lap_pct=100.0 * cum_s / env.track.length,
                        in_wet=in_wet,
                        in_tunnel=in_tunnel,
                        sim_time=env.sim_time,
                        collisions=collisions,
                    )
                    combined = np.concatenate([left_rgb, right_rgb], axis=1)
                    f_raw.write(combined.tobytes())
                    n_frames += 1

                if cum_s >= env.track.length:
                    break

        # Encode with CRF tuned to land cleanly in balanced ~1.2-1.6 MB target
        chosen_crf = 28
        _encode_frames_to_mp4(raw_tmp, out_mp4, fps=fps, crf=chosen_crf)
        size_mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
        if size_mb > 1.65:
            chosen_crf = 30
            _encode_frames_to_mp4(raw_tmp, out_mp4, fps=fps, crf=chosen_crf)
            size_mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
        elif size_mb < 1.05:
            chosen_crf = 25
            _encode_frames_to_mp4(raw_tmp, out_mp4, fps=fps, crf=chosen_crf)
            size_mb = out_mp4.stat().st_size / (1024.0 * 1024.0)

        return {
            "output_mp4": str(out_mp4),
            "frames": n_frames,
            "fps": fps,
            "duration_s": round(n_frames / float(fps), 2),
            "crf": chosen_crf,
            "size_mb": round(size_mb, 3),
        }
    finally:
        env.close()
        if raw_tmp.exists():
            raw_tmp.unlink()
