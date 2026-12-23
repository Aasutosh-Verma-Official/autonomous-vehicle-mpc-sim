"""Closed-loop multi-turn autonomous driving circuit with Frenet projection.

Defines a ~102 m periodic cubic-spline circuit containing:
- Start/finish straightaway
- Fast sweeping Turn 1
- Tight S-chicane with a marked low-grip wet-road surface
- Tight hairpin turn
- Back straight through a 20 m GPS-dropout tunnel / underpass
- Two moving traffic vehicles cruising along offset lanes
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import CubicSpline


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class TrafficAgentSpec:
    """Specification for a moving traffic vehicle cruising on the circuit."""

    name: str
    s_init: float          # Initial arc-length coordinate along centerline (m)
    d_offset: float        # Constant lateral lane offset from centerline (m, +left / -right)
    speed: float           # Cruise speed along centerline (m/s)
    length: float = 2.20
    width: float = 1.00
    height: float = 0.72
    color_rgba: tuple[float, float, float, float] = (0.18, 0.48, 0.90, 1.0)


@dataclass
class FrenetProjection:
    """Vehicle state projected onto the circuit centerline."""

    s: float               # Arc length along centerline [0, length)
    d: float               # Signed lateral offset (+left of centerline, -right)
    psi_path: float        # Centerline tangent heading (rad)
    e_psi: float           # Heading error wrap(psi - psi_path)
    kappa: float           # Centerline curvature (1/m)
    x_ref: float           # Closest centerline X (m)
    y_ref: float           # Closest centerline Y (m)


class CircuitTrack:
    """Periodic cubic-spline closed-loop circuit with hazard & tunnel zones."""

    def __init__(self, half_width: float = 2.60, n_samples: int = 1200) -> None:
        self.half_width = float(half_width)
        self.cone_offset = self.half_width + 0.25

        # Carefully shaped closed-loop waypoints (counter-clockwise):
        # Start/finish straight -> sweeping Turn 1 -> S-chicane -> hairpin -> back straight
        control_pts = np.array(
            [
                [-14.0, -10.5],
                [ -4.0, -10.5],
                [  8.0, -10.5],
                [ 17.5,  -7.5],
                [ 19.5,   1.0],
                [ 14.5,   8.5],
                [  6.5,   9.5],
                [  1.5,   4.0],   # S-chicane dip
                [ -4.5,   9.8],   # S-chicane crest
                [-13.5,   9.2],
                [-19.5,   3.0],   # Hairpin entry
                [-19.5,  -5.5],   # Hairpin exit
                [-14.0, -10.5],   # Periodic closure
            ],
            dtype=float,
        )

        # Build initial chord-length periodic spline, then re-parameterize by exact arc length
        diffs = np.diff(control_pts, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        u_knots = np.concatenate([[0.0], np.cumsum(seg_lens)])

        cs_x_raw = CubicSpline(u_knots, control_pts[:, 0], bc_type="periodic")
        cs_y_raw = CubicSpline(u_knots, control_pts[:, 1], bc_type="periodic")

        u_dense = np.linspace(0.0, u_knots[-1], 4000, endpoint=False)
        dx_du = cs_x_raw(u_dense, 1)
        dy_du = cs_y_raw(u_dense, 1)
        ds = np.hypot(dx_du, dy_du) * (u_knots[-1] / len(u_dense))
        s_dense = np.concatenate([[0.0], np.cumsum(ds[:-1])])
        self.length = float(np.sum(ds))

        # Uniform arc-length periodic spline
        s_knots = np.linspace(0.0, self.length, 241)
        u_uniform = np.interp(s_knots[:-1], s_dense, u_dense)
        x_uniform = np.append(cs_x_raw(u_uniform), cs_x_raw(u_uniform[0]))
        y_uniform = np.append(cs_y_raw(u_uniform), cs_y_raw(u_uniform[0]))

        self._cs_x = CubicSpline(s_knots, x_uniform, bc_type="periodic")
        self._cs_y = CubicSpline(s_knots, y_uniform, bc_type="periodic")

        # Dense lookup table for fast projection & rendering
        self.s_samples = np.linspace(0.0, self.length, n_samples, endpoint=False)
        self.x_samples = self._cs_x(self.s_samples)
        self.y_samples = self._cs_y(self.s_samples)
        dx = self._cs_x(self.s_samples, 1)
        dy = self._cs_y(self.s_samples, 1)
        ddx = self._cs_x(self.s_samples, 2)
        ddy = self._cs_y(self.s_samples, 2)
        self.psi_samples = np.arctan2(dy, dx)
        denom = np.maximum((dx * dx + dy * dy) ** 1.5, 1e-6)
        self.kappa_samples = (dx * ddy - dy * ddx) / denom

        # Special zones along arc length s (meters):
        # 1) Low-grip wet-road zone covering the tight S-chicane & hairpin entry
        self.wet_zone: tuple[float, float] = (0.40 * self.length, 0.64 * self.length)
        # 2) GPS-dropout tunnel / underpass on the hairpin exit & return straight (~20 m)
        self.tunnel_zone: tuple[float, float] = (0.68 * self.length, 0.87 * self.length)

        # Two moving traffic vehicles cruising in offset lanes
        self.traffic_specs: list[TrafficAgentSpec] = [
            TrafficAgentSpec(
                name="traffic_sedan_1",
                s_init=17.0,
                d_offset=-0.85,
                speed=1.70,
                color_rgba=(0.15, 0.45, 0.88, 1.0),
            ),
            TrafficAgentSpec(
                name="traffic_suv_2",
                s_init=0.72 * self.length,
                d_offset=0.85,
                speed=1.55,
                color_rgba=(0.92, 0.56, 0.14, 1.0),
            ),
        ]

    def sample(self, s: float) -> tuple[float, float, float, float]:
        """Return (x, y, psi, kappa) at arc length s (wrapped modulo track length)."""
        s_mod = float(s) % self.length
        x = float(self._cs_x(s_mod))
        y = float(self._cs_y(s_mod))
        dx = float(self._cs_x(s_mod, 1))
        dy = float(self._cs_y(s_mod, 1))
        ddx = float(self._cs_x(s_mod, 2))
        ddy = float(self._cs_y(s_mod, 2))
        psi = math.atan2(dy, dx)
        kappa = (dx * ddy - dy * ddx) / max((dx * dx + dy * dy) ** 1.5, 1e-6)
        return x, y, psi, kappa

    def frenet_to_world(self, s: float, d: float) -> tuple[float, float, float]:
        """Convert Frenet (s, d) to world (x, y, psi_path)."""
        x, y, psi, _ = self.sample(s)
        nx = -math.sin(psi)
        ny = math.cos(psi)
        return x + d * nx, y + d * ny, psi

    def project(self, x: float, y: float, psi: float) -> FrenetProjection:
        """Project world pose (x, y, psi) onto the nearest centerline point."""
        dx_all = self.x_samples - x
        dy_all = self.y_samples - y
        idx = int(np.argmin(dx_all * dx_all + dy_all * dy_all))
        s0 = float(self.s_samples[idx])

        # Refine s with two Newton/Gauss-Newton steps along the tangent
        s_ref = s0
        for _ in range(2):
            xr, yr, psir, _ = self.sample(s_ref)
            tx, ty = math.cos(psir), math.sin(psir)
            ds_step = (x - xr) * tx + (y - yr) * ty
            s_ref = (s_ref + ds_step) % self.length

        xr, yr, psir, kappa = self.sample(s_ref)
        nx, ny = -math.sin(psir), math.cos(psir)
        d = (x - xr) * nx + (y - yr) * ny
        e_psi = wrap_angle(psi - psir)
        return FrenetProjection(
            s=s_ref,
            d=d,
            psi_path=psir,
            e_psi=e_psi,
            kappa=kappa,
            x_ref=xr,
            y_ref=yr,
        )

    def is_in_wet_zone(self, s: float) -> bool:
        """Return True if arc length s falls inside the low-grip wet-road patch."""
        s_mod = float(s) % self.length
        return self.wet_zone[0] <= s_mod <= self.wet_zone[1]

    def is_in_tunnel(self, s: float) -> bool:
        """Return True if arc length s falls inside the GPS-dropout tunnel."""
        s_mod = float(s) % self.length
        return self.tunnel_zone[0] <= s_mod <= self.tunnel_zone[1]

    def forward_distance(self, s_from: float, s_to: float) -> float:
        """Signed forward arc-length distance along track in [-L/2, L/2]."""
        ds = (s_to - s_from) % self.length
        if ds > 0.5 * self.length:
            ds -= self.length
        return ds

    def traffic_state_at(self, spec: TrafficAgentSpec, sim_time: float) -> dict[str, float]:
        """Compute deterministic world & Frenet pose of a traffic vehicle at sim_time."""
        s = (spec.s_init + spec.speed * sim_time) % self.length
        x, y, psi = self.frenet_to_world(s, spec.d_offset)
        return {
            "name": spec.name,
            "s": s,
            "d": spec.d_offset,
            "x": x,
            "y": y,
            "psi": psi,
            "speed": spec.speed,
            "length": spec.length,
            "width": spec.width,
        }

    def boundary_polylines(self, offset: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return (left_boundary_xy, right_boundary_xy) arrays of shape (N, 2)."""
        off = self.half_width if offset is None else float(offset)
        nx = -np.sin(self.psi_samples)
        ny = np.cos(self.psi_samples)
        left = np.column_stack([self.x_samples + off * nx, self.y_samples + off * ny])
        right = np.column_stack([self.x_samples - off * nx, self.y_samples - off * ny])
        return left, right
