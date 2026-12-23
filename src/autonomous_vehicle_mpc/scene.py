"""240 Hz PyBullet simulation environment for the Ackermann autonomous vehicle circuit.

Builds the 3D track geometry (asphalt, lane markings, curbs, cones, wet-road patch,
overhead GPS-dropout tunnel arches), spawns the procedural 4-wheel Ackermann car and
two moving traffic vehicles, dynamically adjusts tire lateral friction on the wet patch,
and tracks real rigid-body collisions and clearances.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
import numpy as np
import pybullet as p

from .track import CircuitTrack, wrap_angle
from .urdf.vehicle_urdf import VehicleGeometry, ackermann_wheel_angles, write_vehicle_urdf


class AutonomousCircuitEnv:
    """Deterministic 240 Hz PyBullet autonomous driving circuit."""

    DT: float = 1.0 / 240.0

    def __init__(self, gui: bool = False) -> None:
        self.gui = gui
        self.track = CircuitTrack(half_width=2.60)
        self.geom = VehicleGeometry()
        self.client_id: int = p.connect(p.GUI if gui else p.DIRECT)
        self.sim_time: float = 0.0
        self.step_count: int = 0

        self.ego_id: int = -1
        self.ground_id: int = -1
        self.joint_map: dict[str, int] = {}
        self.wheel_links: list[int] = []
        self.cone_ids: list[int] = []
        self.traffic_ids: list[int] = []
        self._urdf_tmp: Path | None = None
        self._in_wet_prev: bool | None = None

        self._setup_world()

    def close(self) -> None:
        """Disconnect from PyBullet and clean up temporary URDF file."""
        if self.client_id >= 0:
            try:
                p.disconnect(self.client_id)
            except Exception:
                pass
            self.client_id = -1
        if self._urdf_tmp is not None and self._urdf_tmp.exists():
            try:
                self._urdf_tmp.unlink()
            except OSError:
                pass

    def _setup_world(self) -> None:
        cid = self.client_id
        p.resetSimulation(physicsClientId=cid)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=cid)
        p.setTimeStep(self.DT, physicsClientId=cid)
        p.setPhysicsEngineParameter(
            numSolverIterations=50,
            fixedTimeStep=self.DT,
            physicsClientId=cid,
        )

        # Ground plane (dark slate grass/tarmac surround)
        ground_col = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=cid)
        ground_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[45.0, 32.0, 0.05],
            rgbaColor=[0.11, 0.15, 0.13, 1.0],
            physicsClientId=cid,
        )
        self.ground_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=ground_col,
            baseVisualShapeIndex=ground_vis,
            basePosition=[0.0, 0.0, -0.05],
            physicsClientId=cid,
        )
        p.changeDynamics(
            self.ground_id,
            -1,
            lateralFriction=1.20,
            rollingFriction=0.005,
            spinningFriction=0.005,
            physicsClientId=cid,
        )

        self._build_track_visuals_and_cones()
        self._spawn_traffic()
        self._spawn_ego()

    def _build_track_visuals_and_cones(self) -> None:
        cid = self.client_id
        L = self.track.length
        hw = self.track.half_width

        # Road surface segments (visual only; tires roll smoothly on the plane)
        n_seg = 110
        seg_len = (L / n_seg) * 1.18
        dry_asphalt_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.5 * seg_len, hw, 0.006],
            rgbaColor=[0.18, 0.19, 0.22, 1.0],
            physicsClientId=cid,
        )
        wet_asphalt_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.5 * seg_len, hw, 0.009],
            rgbaColor=[0.08, 0.24, 0.42, 1.0],
            physicsClientId=cid,
        )
        center_dash_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.32, 0.045, 0.011],
            rgbaColor=[0.95, 0.80, 0.18, 1.0],
            physicsClientId=cid,
        )
        edge_line_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.5 * seg_len, 0.05, 0.010],
            rgbaColor=[0.90, 0.92, 0.95, 1.0],
            physicsClientId=cid,
        )
        curb_red_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.46, 0.13, 0.020],
            rgbaColor=[0.85, 0.16, 0.16, 1.0],
            physicsClientId=cid,
        )
        curb_white_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.46, 0.13, 0.020],
            rgbaColor=[0.94, 0.95, 0.96, 1.0],
            physicsClientId=cid,
        )

        for i in range(n_seg):
            s = (i + 0.5) * (L / n_seg)
            x, y, psi, kappa = self.track.sample(s)
            quat = p.getQuaternionFromEuler([0.0, 0.0, psi])
            in_wet = self.track.is_in_wet_zone(s)

            # Asphalt slab
            p.createMultiBody(
                baseMass=0.0,
                baseVisualShapeIndex=wet_asphalt_vis if in_wet else dry_asphalt_vis,
                basePosition=[x, y, 0.006],
                baseOrientation=quat,
                physicsClientId=cid,
            )

            # Dashed yellow centerline
            if i % 2 == 0:
                p.createMultiBody(
                    baseMass=0.0,
                    baseVisualShapeIndex=center_dash_vis,
                    basePosition=[x, y, 0.011],
                    baseOrientation=quat,
                    physicsClientId=cid,
                )

            # White lane edges + red/white curbs on corners
            nx, ny = -math.sin(psi), math.cos(psi)
            for side in (-1.0, 1.0):
                ex = x + side * (hw - 0.10) * nx
                ey = y + side * (hw - 0.10) * ny
                p.createMultiBody(
                    baseMass=0.0,
                    baseVisualShapeIndex=edge_line_vis,
                    basePosition=[ex, ey, 0.010],
                    baseOrientation=quat,
                    physicsClientId=cid,
                )
                if abs(kappa) > 0.075:
                    cx = x + side * (hw + 0.09) * nx
                    cy = y + side * (hw + 0.09) * ny
                    p.createMultiBody(
                        baseMass=0.0,
                        baseVisualShapeIndex=curb_red_vis if (i % 2 == 0) else curb_white_vis,
                        basePosition=[cx, cy, 0.015],
                        baseOrientation=quat,
                        physicsClientId=cid,
                    )

        # Start/finish checkered stripe at s = 0
        sx, sy, spsi, _ = self.track.sample(0.0)
        squat = p.getQuaternionFromEuler([0.0, 0.0, spsi])
        sf_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.18, hw, 0.013],
            rgbaColor=[0.96, 0.96, 0.96, 1.0],
            physicsClientId=cid,
        )
        p.createMultiBody(
            baseMass=0.0,
            baseVisualShapeIndex=sf_vis,
            basePosition=[sx, sy, 0.013],
            baseOrientation=squat,
            physicsClientId=cid,
        )

        # Boundary traffic cones (real collision bodies) spaced every ~5.0 m
        cone_col = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.14, height=0.45, physicsClientId=cid)
        cone_vis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=0.14,
            length=0.45,
            rgbaColor=[0.96, 0.36, 0.08, 1.0],
            physicsClientId=cid,
        )
        wet_cone_vis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=0.14,
            length=0.45,
            rgbaColor=[0.12, 0.78, 0.98, 1.0],
            physicsClientId=cid,
        )

        self.cone_ids.clear()
        n_cones = int(L / 4.8)
        for i in range(n_cones):
            s = i * (L / n_cones)
            x, y, psi, _ = self.track.sample(s)
            nx, ny = -math.sin(psi), math.cos(psi)
            in_wet = self.track.is_in_wet_zone(s)
            for side in (-1.0, 1.0):
                cx = x + side * self.track.cone_offset * nx
                cy = y + side * self.track.cone_offset * ny
                cone_id = p.createMultiBody(
                    baseMass=0.45,
                    baseCollisionShapeIndex=cone_col,
                    baseVisualShapeIndex=wet_cone_vis if in_wet else cone_vis,
                    basePosition=[cx, cy, 0.23],
                    physicsClientId=cid,
                )
                self.cone_ids.append(cone_id)

        # Overhead 3D GPS-dropout tunnel arches along tunnel_zone
        pillar_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.18, 0.18, 1.35],
            rgbaColor=[0.30, 0.34, 0.40, 1.0],
            physicsClientId=cid,
        )
        roof_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.42, hw + 0.55, 0.14],
            rgbaColor=[0.24, 0.28, 0.34, 1.0],
            physicsClientId=cid,
        )
        amber_strip_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.35, 0.45, 0.04],
            rgbaColor=[0.98, 0.65, 0.12, 1.0],
            physicsClientId=cid,
        )
        s0, s1 = self.track.tunnel_zone
        for s_arch in np.linspace(s0 + 0.8, s1 - 0.8, 7):
            ax, ay, apsi, _ = self.track.sample(float(s_arch))
            aquat = p.getQuaternionFromEuler([0.0, 0.0, apsi])
            nx, ny = -math.sin(apsi), math.cos(apsi)
            for side in (-1.0, 1.0):
                p.createMultiBody(
                    baseMass=0.0,
                    baseVisualShapeIndex=pillar_vis,
                    basePosition=[ax + side * (hw + 0.48) * nx, ay + side * (hw + 0.48) * ny, 1.35],
                    baseOrientation=aquat,
                    physicsClientId=cid,
                )
            p.createMultiBody(
                baseMass=0.0,
                baseVisualShapeIndex=roof_vis,
                basePosition=[ax, ay, 2.75],
                baseOrientation=aquat,
                physicsClientId=cid,
            )
            p.createMultiBody(
                baseMass=0.0,
                baseVisualShapeIndex=amber_strip_vis,
                basePosition=[ax, ay, 2.58],
                baseOrientation=aquat,
                physicsClientId=cid,
            )

    def _spawn_traffic(self) -> None:
        cid = self.client_id
        self.traffic_ids.clear()
        for spec in self.track.traffic_specs:
            st = self.track.traffic_state_at(spec, 0.0)
            col = p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=[0.5 * spec.length, 0.5 * spec.width, 0.5 * spec.height],
                physicsClientId=cid,
            )
            vis = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[0.5 * spec.length, 0.5 * spec.width, 0.5 * spec.height],
                rgbaColor=list(spec.color_rgba),
                physicsClientId=cid,
            )
            body_id = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=[st["x"], st["y"], 0.5 * spec.height + 0.05],
                baseOrientation=p.getQuaternionFromEuler([0.0, 0.0, st["psi"]]),
                physicsClientId=cid,
            )
            self.traffic_ids.append(body_id)

    def _spawn_ego(self) -> None:
        cid = self.client_id
        tmp = tempfile.NamedTemporaryFile(prefix="ackermann_av_", suffix=".urdf", delete=False)
        tmp.close()
        self._urdf_tmp = write_vehicle_urdf(tmp.name, self.geom)

        sx, sy, spsi, _ = self.track.sample(1.5)
        self.ego_id = p.loadURDF(
            str(self._urdf_tmp),
            basePosition=[sx, sy, self.geom.wheel_radius + 0.03],
            baseOrientation=p.getQuaternionFromEuler([0.0, 0.0, spsi]),
            useFixedBase=False,
            physicsClientId=cid,
        )

        self.joint_map.clear()
        self.wheel_links.clear()
        for j in range(p.getNumJoints(self.ego_id, physicsClientId=cid)):
            info = p.getJointInfo(self.ego_id, j, physicsClientId=cid)
            name = info[1].decode("utf-8")
            self.joint_map[name] = j
            if "wheel_joint" in name:
                self.wheel_links.append(j)
                p.changeDynamics(
                    self.ego_id,
                    j,
                    lateralFriction=1.30,
                    rollingFriction=0.005,
                    spinningFriction=0.005,
                    physicsClientId=cid,
                )

    def reset(self, s_start: float = 1.5, d_start: float = 0.0) -> dict[str, float]:
        """Reset ego vehicle and traffic vehicles to start of circuit."""
        cid = self.client_id
        self.sim_time = 0.0
        self.step_count = 0
        self._in_wet_prev = None

        x0, y0, psi0 = self.track.frenet_to_world(s_start, d_start)
        p.resetBasePositionAndOrientation(
            self.ego_id,
            [x0, y0, self.geom.wheel_radius + 0.02],
            p.getQuaternionFromEuler([0.0, 0.0, psi0]),
            physicsClientId=cid,
        )
        p.resetBaseVelocity(self.ego_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], physicsClientId=cid)
        for j in self.joint_map.values():
            p.resetJointState(self.ego_id, j, 0.0, 0.0, physicsClientId=cid)

        self._update_traffic_poses()
        # Settle suspension/tires gently for 10 steps
        for _ in range(10):
            p.stepSimulation(physicsClientId=cid)
        return self.get_true_state()

    def _update_traffic_poses(self) -> list[dict[str, float]]:
        cid = self.client_id
        states: list[dict[str, float]] = []
        for spec, body_id in zip(self.track.traffic_specs, self.traffic_ids):
            st = self.track.traffic_state_at(spec, self.sim_time)
            p.resetBasePositionAndOrientation(
                body_id,
                [st["x"], st["y"], 0.5 * spec.height + 0.05],
                p.getQuaternionFromEuler([0.0, 0.0, st["psi"]]),
                physicsClientId=cid,
            )
            states.append(st)
        return states

    def _apply_surface_friction(self, in_wet: bool) -> None:
        if in_wet == self._in_wet_prev:
            return
        self._in_wet_prev = in_wet
        cid = self.client_id
        # Wet-road patch drops tire lateral friction from 1.35 (dry) to 0.36 (slick wet asphalt)
        mu = 0.46 if in_wet else 1.35
        for link_idx in self.wheel_links:
            p.changeDynamics(self.ego_id, link_idx, lateralFriction=mu, physicsClientId=cid)

    def step(self, steer_rad: float, target_speed: float) -> tuple[dict[str, float], list[dict[str, float]]]:
        """Apply Ackermann steering & wheel velocity drive, step PyBullet by 1/240 s."""
        cid = self.client_id
        state_now = self.get_true_state()
        proj = self.track.project(state_now["x"], state_now["y"], state_now["psi"])
        in_wet = self.track.is_in_wet_zone(proj.s)
        self._apply_surface_friction(in_wet)

        # Exact Ackermann inner/outer front wheel angles
        fl_angle, fr_angle = ackermann_wheel_angles(
            steer_rad,
            wheelbase=self.geom.wheelbase,
            track_width=self.geom.track_width,
            max_steer=self.geom.max_steer_rad,
        )
        p.setJointMotorControl2(
            self.ego_id,
            self.joint_map["fl_steer_joint"],
            p.POSITION_CONTROL,
            targetPosition=fl_angle,
            force=140.0,
            positionGain=0.55,
            velocityGain=1.0,
            physicsClientId=cid,
        )
        p.setJointMotorControl2(
            self.ego_id,
            self.joint_map["fr_steer_joint"],
            p.POSITION_CONTROL,
            targetPosition=fr_angle,
            force=140.0,
            positionGain=0.55,
            velocityGain=1.0,
            physicsClientId=cid,
        )

        # Four-wheel velocity drive with traction-limited torque on wet road
        omega = float(target_speed) / self.geom.wheel_radius
        drive_force = 14.0 if in_wet else 26.0
        for wname in ("rl_wheel_joint", "rr_wheel_joint", "fl_wheel_joint", "fr_wheel_joint"):
            p.setJointMotorControl2(
                self.ego_id,
                self.joint_map[wname],
                p.VELOCITY_CONTROL,
                targetVelocity=omega,
                force=drive_force,
                physicsClientId=cid,
            )

        self.sim_time += self.DT
        self.step_count += 1
        traffic_states = self._update_traffic_poses()
        p.stepSimulation(physicsClientId=cid)
        return self.get_true_state(), traffic_states

    def get_true_state(self) -> dict[str, float]:
        """Read exact ground-truth vehicle rear-axle pose and velocity from PyBullet."""
        cid = self.client_id
        pos, orn = p.getBasePositionAndOrientation(self.ego_id, physicsClientId=cid)
        lin_vel, ang_vel = p.getBaseVelocity(self.ego_id, physicsClientId=cid)
        _, _, yaw = p.getEulerFromQuaternion(orn)
        vx, vy = float(lin_vel[0]), float(lin_vel[1])
        v_long = vx * math.cos(yaw) + vy * math.sin(yaw)
        v_lat = -vx * math.sin(yaw) + vy * math.cos(yaw)
        # PyBullet getBasePositionAndOrientation returns the inertial CoM frame (x = +L/2).
        # Shift back by L/2 along body -X so (x, y) is the exact rear-axle center matching
        # the bicycle kinematic model.
        half_L = 0.5 * self.geom.wheelbase
        x_rear = float(pos[0]) - half_L * math.cos(yaw)
        y_rear = float(pos[1]) - half_L * math.sin(yaw)
        return {
            "x": x_rear,
            "y": y_rear,
            "z": float(pos[2]),
            "psi": wrap_angle(float(yaw)),
            "v": float(v_long),
            "v_lat": float(v_lat - half_L * float(ang_vel[2])),
            "speed": float(math.hypot(vx, vy)),
            "yaw_rate": float(ang_vel[2]),
        }

    def check_collisions(self) -> tuple[bool, bool, float]:
        """Return (cone_hit, traffic_hit, min_traffic_center_dist_m)."""
        cid = self.client_id
        cone_hit = False
        for cone_id in self.cone_ids:
            if p.getContactPoints(bodyA=self.ego_id, bodyB=cone_id, physicsClientId=cid):
                cone_hit = True
                break

        traffic_hit = False
        for tid in self.traffic_ids:
            if p.getContactPoints(bodyA=self.ego_id, bodyB=tid, physicsClientId=cid):
                traffic_hit = True
                break

        ego_st = self.get_true_state()
        min_dist = float("inf")
        for spec in self.track.traffic_specs:
            tst = self.track.traffic_state_at(spec, self.sim_time)
            d = math.hypot(ego_st["x"] - tst["x"], ego_st["y"] - tst["y"])
            min_dist = min(min_dist, d)
        return cone_hit, traffic_hit, min_dist

    def render_chase_camera(
        self,
        width: int = 640,
        height: int = 720,
    ) -> np.ndarray:
        """Render a crisp 3D isometric chase-camera RGB image of the ego car."""
        cid = self.client_id
        st = self.get_true_state()
        x, y, psi = st["x"], st["y"], st["psi"]

        # Place camera behind and above the ego vehicle looking slightly ahead
        cam_back = 7.6
        cam_height = 5.4
        cam_eye = [
            x - cam_back * math.cos(psi),
            y - cam_back * math.sin(psi),
            cam_height,
        ]
        cam_target = [
            x + 4.0 * math.cos(psi),
            y + 4.0 * math.sin(psi),
            0.35,
        ]
        view_mat = p.computeViewMatrix(cam_eye, cam_target, [0.0, 0.0, 1.0])
        proj_mat = p.computeProjectionMatrixFOV(
            fov=54.0,
            aspect=float(width) / float(height),
            nearVal=0.2,
            farVal=90.0,
        )
        _, _, rgba, _, _ = p.getCameraImage(
            width=width,
            height=height,
            viewMatrix=view_mat,
            projectionMatrix=proj_mat,
            renderer=p.ER_TINY_RENDERER,
            lightDirection=[0.35, -0.45, 0.90],
            lightColor=[1.0, 0.98, 0.95],
            lightAmbientCoeff=0.55,
            lightDiffuseCoeff=0.70,
            lightSpecularCoeff=0.25,
            physicsClientId=cid,
        )
        arr = np.reshape(rgba, (height, width, 4)).astype(np.uint8)
        return arr[:, :, :3]
