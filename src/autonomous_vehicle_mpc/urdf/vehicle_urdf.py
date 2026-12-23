"""Procedural 4-wheel Ackermann-steered autonomous vehicle URDF generator.

Builds a clean, visually detailed 1:2.2-scale autonomous test car with:
- Rear-axle-centered base_link (simplifies bicycle-model kinematics)
- Front Ackermann steering knuckles (fl_steer_joint, fr_steer_joint)
- Four rolling wheels with realistic inertia and tire visuals
- Sculpted chassis, tinted cabin canopy, LED headlights, taillights, and roof LiDAR/GPS/IMU mast
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VehicleGeometry:
    """Physical dimensions and inertia parameters of the Ackermann vehicle."""

    wheelbase: float = 1.60          # Distance between rear and front axles (m)
    track_width: float = 1.04        # Lateral distance between left and right wheels (m)
    wheel_radius: float = 0.24       # Tire outer radius (m)
    wheel_width: float = 0.16        # Tire width (m)
    chassis_length: float = 2.30     # Overall bumper-to-bumper length (m)
    chassis_width: float = 1.02      # Main body width (m)
    chassis_height: float = 0.34     # Main body lower tub height (m)
    chassis_mass: float = 42.0       # Sprung body mass (kg)
    wheel_mass: float = 2.5          # Individual wheel mass (kg)
    max_steer_rad: float = 0.56      # Mechanical steering limit (rad, ~32 deg)


def ackermann_wheel_angles(
    bicycle_steer: float,
    wheelbase: float = 1.60,
    track_width: float = 1.04,
    max_steer: float = 0.56,
) -> tuple[float, float]:
    """Convert equivalent bicycle steering angle to left/right Ackermann angles.

    Positive steer turns left (counter-clockwise around +Z), so the left wheel
    is the inner wheel and turns through a sharper angle than the right wheel.
    """
    delta = max(-max_steer, min(max_steer, float(bicycle_steer)))
    if abs(delta) < 1e-5:
        return 0.0, 0.0

    turn_radius = wheelbase / math.tan(abs(delta))
    half_track = 0.5 * track_width
    inner = math.atan2(wheelbase, max(0.25, turn_radius - half_track))
    outer = math.atan2(wheelbase, turn_radius + half_track)
    inner = min(max_steer + 0.08, inner)
    outer = min(max_steer + 0.08, outer)

    if delta > 0.0:
        return inner, outer   # Left turn: left is inner, right is outer
    return -outer, -inner     # Right turn: right is inner, left is outer


def build_vehicle_urdf_xml(geom: VehicleGeometry = VehicleGeometry()) -> str:
    """Return the complete URDF XML string for the Ackermann autonomous car."""
    L = geom.wheelbase
    half_T = 0.5 * geom.track_width
    R = geom.wheel_radius
    W = geom.wheel_width
    m_c = geom.chassis_mass
    m_w = geom.wheel_mass

    # Box inertia for chassis centered at x = L/2
    ixx_c = (1.0 / 12.0) * m_c * (geom.chassis_width**2 + geom.chassis_height**2)
    iyy_c = (1.0 / 12.0) * m_c * (geom.chassis_length**2 + geom.chassis_height**2)
    izz_c = (1.0 / 12.0) * m_c * (geom.chassis_length**2 + geom.chassis_width**2)

    # Cylinder inertia for wheel rotating around local Y (cylinder axis is Z, rotated pi/2 around X)
    i_rad = 0.25 * m_w * R**2 + (1.0 / 12.0) * m_w * W**2
    i_ax = 0.5 * m_w * R**2

    cx = 0.5 * L
    cz = 0.14  # Chassis tub center above axle line

    return f"""<?xml version="1.0"?>
<robot name="ackermann_av">
  <material name="body_white"><color rgba="0.93 0.95 0.98 1.0"/></material>
  <material name="accent_cyan"><color rgba="0.06 0.72 0.88 1.0"/></material>
  <material name="cabin_glass"><color rgba="0.10 0.14 0.20 1.0"/></material>
  <material name="bumper_dark"><color rgba="0.16 0.18 0.22 1.0"/></material>
  <material name="tire_rubber"><color rgba="0.09 0.09 0.11 1.0"/></material>
  <material name="rim_silver"><color rgba="0.72 0.76 0.82 1.0"/></material>
  <material name="headlight_led"><color rgba="0.98 0.98 0.82 1.0"/></material>
  <material name="taillight_red"><color rgba="0.95 0.15 0.15 1.0"/></material>
  <material name="sensor_gold"><color rgba="0.95 0.68 0.12 1.0"/></material>

  <!-- Base link origin sits at the center of the rear axle at wheel-center height -->
  <link name="base_link">
    <inertial>
      <origin xyz="{cx:.3f} 0 {cz:.3f}" rpy="0 0 0"/>
      <mass value="{m_c:.3f}"/>
      <inertia ixx="{ixx_c:.4f}" ixy="0" ixz="0" iyy="{iyy_c:.4f}" iyz="0" izz="{izz_c:.4f}"/>
    </inertial>

    <!-- Main lower body tub -->
    <visual>
      <origin xyz="{cx:.3f} 0 {cz:.3f}" rpy="0 0 0"/>
      <geometry><box size="{geom.chassis_length:.3f} {geom.chassis_width:.3f} {geom.chassis_height:.3f}"/></geometry>
      <material name="body_white"/>
    </visual>
    <collision>
      <origin xyz="{cx:.3f} 0 {cz:.3f}" rpy="0 0 0"/>
      <geometry><box size="{geom.chassis_length:.3f} {geom.chassis_width:.3f} {geom.chassis_height:.3f}"/></geometry>
    </collision>

    <!-- Cyan side racing stripe -->
    <visual>
      <origin xyz="{cx:.3f} 0 {cz - 0.04:.3f}" rpy="0 0 0"/>
      <geometry><box size="{geom.chassis_length - 0.10:.3f} {geom.chassis_width + 0.02:.3f} 0.07"/></geometry>
      <material name="accent_cyan"/>
    </visual>

    <!-- Cabin canopy -->
    <visual>
      <origin xyz="{cx - 0.12:.3f} 0 {cz + 0.30:.3f}" rpy="0 0 0"/>
      <geometry><box size="1.15 0.86 0.32"/></geometry>
      <material name="cabin_glass"/>
    </visual>

    <!-- Roof top cap -->
    <visual>
      <origin xyz="{cx - 0.14:.3f} 0 {cz + 0.47:.3f}" rpy="0 0 0"/>
      <geometry><box size="0.96 0.80 0.04"/></geometry>
      <material name="body_white"/>
    </visual>

    <!-- Roof sensor mast + LiDAR puck + GPS dome -->
    <visual>
      <origin xyz="{cx - 0.05:.3f} 0 {cz + 0.56:.3f}" rpy="0 0 0"/>
      <geometry><cylinder radius="0.06" length="0.14"/></geometry>
      <material name="bumper_dark"/>
    </visual>
    <visual>
      <origin xyz="{cx - 0.05:.3f} 0 {cz + 0.65:.3f}" rpy="0 0 0"/>
      <geometry><cylinder radius="0.11" length="0.08"/></geometry>
      <material name="accent_cyan"/>
    </visual>
    <visual>
      <origin xyz="{cx - 0.35:.3f} 0 {cz + 0.52:.3f}" rpy="0 0 0"/>
      <geometry><cylinder radius="0.06" length="0.06"/></geometry>
      <material name="sensor_gold"/>
    </visual>

    <!-- Front bumper & headlights -->
    <visual>
      <origin xyz="{cx + 0.5 * geom.chassis_length + 0.03:.3f} 0 {cz - 0.06:.3f}" rpy="0 0 0"/>
      <geometry><box size="0.08 {geom.chassis_width - 0.04:.3f} 0.16"/></geometry>
      <material name="bumper_dark"/>
    </visual>
    <visual>
      <origin xyz="{cx + 0.5 * geom.chassis_length + 0.01:.3f} 0.34 {cz + 0.05:.3f}" rpy="0 0 0"/>
      <geometry><box size="0.04 0.18 0.07"/></geometry>
      <material name="headlight_led"/>
    </visual>
    <visual>
      <origin xyz="{cx + 0.5 * geom.chassis_length + 0.01:.3f} -0.34 {cz + 0.05:.3f}" rpy="0 0 0"/>
      <geometry><box size="0.04 0.18 0.07"/></geometry>
      <material name="headlight_led"/>
    </visual>

    <!-- Rear bumper & taillights -->
    <visual>
      <origin xyz="{cx - 0.5 * geom.chassis_length - 0.02:.3f} 0 {cz - 0.06:.3f}" rpy="0 0 0"/>
      <geometry><box size="0.06 {geom.chassis_width - 0.04:.3f} 0.16"/></geometry>
      <material name="bumper_dark"/>
    </visual>
    <visual>
      <origin xyz="{cx - 0.5 * geom.chassis_length - 0.01:.3f} 0.35 {cz + 0.05:.3f}" rpy="0 0 0"/>
      <geometry><box size="0.04 0.18 0.07"/></geometry>
      <material name="taillight_red"/>
    </visual>
    <visual>
      <origin xyz="{cx - 0.5 * geom.chassis_length - 0.01:.3f} -0.35 {cz + 0.05:.3f}" rpy="0 0 0"/>
      <geometry><box size="0.04 0.18 0.07"/></geometry>
      <material name="taillight_red"/>
    </visual>
  </link>

  <!-- Front Left Steering Knuckle -->
  <link name="fl_steer_link">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.5"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/>
    </inertial>
  </link>
  <joint name="fl_steer_joint" type="revolute">
    <parent link="base_link"/>
    <child link="fl_steer_link"/>
    <origin xyz="{L:.3f} {half_T:.3f} 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="{-geom.max_steer_rad - 0.1:.3f}" upper="{geom.max_steer_rad + 0.1:.3f}" effort="120" velocity="8.0"/>
  </joint>

  <!-- Front Right Steering Knuckle -->
  <link name="fr_steer_link">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.5"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/>
    </inertial>
  </link>
  <joint name="fr_steer_joint" type="revolute">
    <parent link="base_link"/>
    <child link="fr_steer_link"/>
    <origin xyz="{L:.3f} {-half_T:.3f} 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="{-geom.max_steer_rad - 0.1:.3f}" upper="{geom.max_steer_rad + 0.1:.3f}" effort="120" velocity="8.0"/>
  </joint>

  <!-- Front Left Wheel -->
  <link name="fl_wheel_link">
    <inertial>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <mass value="{m_w:.3f}"/>
      <inertia ixx="{i_rad:.4f}" ixy="0" ixz="0" iyy="{i_rad:.4f}" iyz="0" izz="{i_ax:.4f}"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <geometry><cylinder radius="{R:.3f}" length="{W:.3f}"/></geometry>
      <material name="tire_rubber"/>
    </visual>
    <visual>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <geometry><cylinder radius="{R * 0.56:.3f}" length="{W + 0.01:.3f}"/></geometry>
      <material name="rim_silver"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <geometry><cylinder radius="{R:.3f}" length="{W:.3f}"/></geometry>
    </collision>
  </link>
  <joint name="fl_wheel_joint" type="continuous">
    <parent link="fl_steer_link"/>
    <child link="fl_wheel_link"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
  </joint>

  <!-- Front Right Wheel -->
  <link name="fr_wheel_link">
    <inertial>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <mass value="{m_w:.3f}"/>
      <inertia ixx="{i_rad:.4f}" ixy="0" ixz="0" iyy="{i_rad:.4f}" iyz="0" izz="{i_ax:.4f}"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <geometry><cylinder radius="{R:.3f}" length="{W:.3f}"/></geometry>
      <material name="tire_rubber"/>
    </visual>
    <visual>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <geometry><cylinder radius="{R * 0.56:.3f}" length="{W + 0.01:.3f}"/></geometry>
      <material name="rim_silver"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <geometry><cylinder radius="{R:.3f}" length="{W:.3f}"/></geometry>
    </collision>
  </link>
  <joint name="fr_wheel_joint" type="continuous">
    <parent link="fr_steer_link"/>
    <child link="fr_wheel_link"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
  </joint>

  <!-- Rear Left Wheel -->
  <link name="rl_wheel_link">
    <inertial>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <mass value="{m_w:.3f}"/>
      <inertia ixx="{i_rad:.4f}" ixy="0" ixz="0" iyy="{i_rad:.4f}" iyz="0" izz="{i_ax:.4f}"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <geometry><cylinder radius="{R:.3f}" length="{W:.3f}"/></geometry>
      <material name="tire_rubber"/>
    </visual>
    <visual>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <geometry><cylinder radius="{R * 0.56:.3f}" length="{W + 0.01:.3f}"/></geometry>
      <material name="rim_silver"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <geometry><cylinder radius="{R:.3f}" length="{W:.3f}"/></geometry>
    </collision>
  </link>
  <joint name="rl_wheel_joint" type="continuous">
    <parent link="base_link"/>
    <child link="rl_wheel_link"/>
    <origin xyz="0 {half_T:.3f} 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
  </joint>

  <!-- Rear Right Wheel -->
  <link name="rr_wheel_link">
    <inertial>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <mass value="{m_w:.3f}"/>
      <inertia ixx="{i_rad:.4f}" ixy="0" ixz="0" iyy="{i_rad:.4f}" iyz="0" izz="{i_ax:.4f}"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <geometry><cylinder radius="{R:.3f}" length="{W:.3f}"/></geometry>
      <material name="tire_rubber"/>
    </visual>
    <visual>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <geometry><cylinder radius="{R * 0.56:.3f}" length="{W + 0.01:.3f}"/></geometry>
      <material name="rim_silver"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <geometry><cylinder radius="{R:.3f}" length="{W:.3f}"/></geometry>
    </collision>
  </link>
  <joint name="rr_wheel_joint" type="continuous">
    <parent link="base_link"/>
    <child link="rr_wheel_link"/>
    <origin xyz="0 {-half_T:.3f} 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
  </joint>
</robot>
"""


def write_vehicle_urdf(output_path: str | Path, geom: VehicleGeometry = VehicleGeometry()) -> Path:
    """Write the Ackermann vehicle URDF XML to disk and return the path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_vehicle_urdf_xml(geom), encoding="utf-8")
    return path
