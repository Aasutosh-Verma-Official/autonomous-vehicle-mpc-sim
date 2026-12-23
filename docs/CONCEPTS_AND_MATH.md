# Concepts and Mathematical Derivations

This document explains the core kinematics, estimation theory, and optimal control equations implemented in `autonomous-vehicle-mpc-sim`. Each section states the main engineering idea, gives the exact equation used in code, explains why each term behaves the way it does, and links it directly to the benchmark results.

---

## 1. Ackermann Steering and the Bicycle Model

A four-wheel car cannot turn both front wheels by the same angle without scrubbing its tires. During a turn of radius $R$ about the instantaneous center of rotation (ICR), the inner wheel travels along a tighter arc than the outer wheel.

Given wheelbase $L = 1.60\text{ m}$, track width $T = 1.04\text{ m}$, and an equivalent single-track ("bicycle") steering angle $\delta$, the turn radius is $R = L / \tan(|\delta|)$. The inner and outer front wheel angles in `urdf/vehicle_urdf.py` are:

$$\delta_{\text{in}} = \arctan\!\left(\frac{L}{R - T/2}\right), \qquad \delta_{\text{out}} = \arctan\!\left(\frac{L}{R + T/2}\right)$$

Setting the steering knuckles to $(\delta_{\text{in}}, \delta_{\text{out}})$ keeps all four wheel axes intersecting near the same ICR, reducing front-tire slip in the 240 Hz PyBullet physics solver. Because PyBullet reports rigid-body pose at the center of mass ($+L/2$ ahead of the rear axle), `scene.py` shifts the reported position back by $L/2$ along the body $-x$ axis so the ground-truth state matches the rear-axle reference frame of the bicycle model.

---

## 2. Frenet Path Coordinates

Tracking a curved closed-loop circuit is much easier in path-aligned **Frenet coordinates** than in raw Cartesian $(x, y)$ coordinates.

For any vehicle pose $(x, y, \psi)$, `track.py` projects onto the periodic cubic-spline centerline to obtain:
- **$s$**: arc-length progress along the 109.91 m lap,
- **$d$** (also written $e_y$): signed lateral cross-track error ($+d$ left of centerline, $-d$ right),
- **$e_\psi = \operatorname{wrap}(\psi - \psi_{\text{path}}(s))$**: heading error relative to the track tangent,
- **$\kappa(s)$**: signed centerline curvature ($\kappa = (x'y'' - y'x'') / (x'^2 + y'^2)^{3/2}$).

Using Frenet coordinates turns a 2D closed-loop circuit into a 1D regulation problem: keep $e_y$ near the target lane offset $d_{\text{ref}}(s)$ and keep $e_\psi$ small while moving forward along $s$.

---

## 3. 5-State Nonlinear Extended Kalman Filter (EKF)

A single sensor cannot localize an autonomous vehicle reliably across changing road surfaces and tunnels. Wheel encoders drift whenever tires slip on wet asphalt, while GPS is noisy at 5 Hz and drops out completely under bridges or tunnels.

In `ekf.py`, the filter estimates the 5-dimensional state vector:

$$\mathbf{x}_k = \begin{bmatrix} p_x & p_y & \psi & v & r \end{bmatrix}^T$$

where $(p_x, p_y)$ is rear-axle position, $\psi$ is heading, $v$ is longitudinal speed, and $r$ is yaw rate.

### Prediction Step and Analytical Jacobian

Using a discrete Constant-Turn-Rate-and-Acceleration (CTRA) motion model driven by the 100 Hz IMU longitudinal acceleration $a_{\text{imu}}$ over step $\Delta t$:

$$f(\mathbf{x}_k, a_{\text{imu}}) = \begin{bmatrix} p_x + v\cos(\psi)\Delta t \\ p_y + v\sin(\psi)\Delta t \\ \operatorname{wrap}(\psi + r\Delta t) \\ \max(0, v + a_{\text{imu}}\Delta t) \\ r \end{bmatrix}$$

Because $v\cos\psi$ and $v\sin\psi$ are nonlinear, the EKF linearizes the motion model around the current state via the analytical 5×5 Jacobian $\mathbf{F}_k = \partial f / \partial \mathbf{x}$:

$$\mathbf{F}_k = \begin{bmatrix} 1 & 0 & -v\sin(\psi)\Delta t & \cos(\psi)\Delta t & 0 \\ 0 & 1 & v\cos(\psi)\Delta t & \sin(\psi)\Delta t & 0 \\ 0 & 0 & 1 & 0 & \Delta t \\ 0 & 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 0 & 1 \end{bmatrix}$$

The state covariance propagates as $\mathbf{P}_{k|k-1} = \mathbf{F}_k \mathbf{P}_{k-1|k-1} \mathbf{F}_k^T + \mathbf{Q}_k$, with $\mathbf{Q}_k$ inflated on the wet-road zone to reflect extra tire-slip uncertainty.

### Multi-Rate Measurement Updates and Joseph Form

Each sensor updates only the states it observes:
- **100 Hz IMU Gyroscope:** measures yaw rate $r$ with $H_{\text{imu}} = [0, 0, 0, 0, 1]$.
- **50 Hz Wheel Odometry:** measures speed $v$ with $H_{\text{odom}} = [0, 0, 0, 1, 0]$. On the wet-road patch, the filter inflates $R_{\text{odom}}$ by $25\times$ so wheel-slip bias does not corrupt velocity.
- **5 Hz GNSS (outside the tunnel):** measures position $[p_x, p_y]^T$ and Doppler course-over-ground heading $\psi$ when $v > 1.2\text{ m/s}$. Inside the 20 m tunnel, GNSS updates are skipped and the filter dead-reckons cleanly on IMU + wheel encoders.

Every update uses the **Joseph stabilized covariance form**:

$$\mathbf{P}_{k|k} = (\mathbf{I} - \mathbf{K}_k \mathbf{H})\mathbf{P}_{k|k-1}(\mathbf{I} - \mathbf{K}_k \mathbf{H})^T + \mathbf{K}_k \mathbf{R} \mathbf{K}_k^T$$

Unlike the textbook shortcut $(\mathbf{I} - \mathbf{K}\mathbf{H})\mathbf{P}$, the Joseph form is a sum of two symmetric positive semi-definite matrices, preventing floating-point round-off from producing negative eigenvalues.

### 95% Covariance Ellipse and NEES Consistency

To check whether the filter's uncertainty estimate is honest (neither overconfident nor overly pessimistic), we evaluate the 2D **Normalized Estimation Error Squared (NEES)** on position:

$$\text{NEES}_k = \mathbf{e}_{xy,k}^T \mathbf{P}_{xy,k}^{-1} \mathbf{e}_{xy,k}$$

For a well-calibrated 2D Gaussian error, $\text{NEES}_k$ follows a $\chi^2$ distribution with 2 degrees of freedom, whose 95th percentile is $5.991$. In the benchmark run, **96.7%** of samples stay within the 95% confidence ellipse, confirming consistent covariance tuning across both dry road and the 20 m tunnel dropout.

---

## 4. Baseline Controllers: Pure Pursuit and Stanley

### Pure Pursuit

Pure Pursuit picks a target point on the path at lookahead distance $L_d = L_{d0} + k_{ld} v$ and computes the exact circular arc steering angle to hit that point:

$$\delta = \arctan\!\left(\frac{2 L \sin(\alpha)}{L_d}\right)$$

where $\alpha$ is the angle between the vehicle heading and the lookahead vector. Pure Pursuit is simple and smooth on straights, but because it has no knowledge of upcoming curvature changes or reduced tire grip, it enters the wet S-chicane too fast and swings off-track (364.66 cm max error, 3 cone hits).

### Stanley Controller

The Stanley law projects the **front axle** onto the path and combines heading alignment with a nonlinear cross-track correction:

$$\delta = \operatorname{wrap}(\psi_{\text{path}} - \psi) + \arctan\!\left(\frac{-k_e \, e_{ct}}{v + k_s}\right)$$

Dividing by $v + k_s$ prevents overly aggressive steering at high speed while keeping the term well-behaved near zero speed. Stanley improves strongly over Pure Pursuit (51.17 cm vs. 98.09 cm CTE RMSE), but because it still reacts only to the current point on the track, it clips 1 cone exiting the tight wet chicane.

---

## 5. Receding-Horizon Linearized QP Model Predictive Control (MPC)

Model Predictive Control solves a finite-horizon optimal control problem at every 20 Hz control tick, applies only the first steering command, and re-solves on the next tick with fresh EKF feedback.

### Curvature-Feedforward Linearization

Over a horizon of $N = 14$ steps ($\Delta t = 0.10\text{ s}$, 1.4 s lookahead), the error state is $\mathbf{z}_k = [e_{y,k}, e_{\psi,k}]^T$. Rather than linearizing $\tan(\delta)$ around $\delta = 0$ (which loses accuracy in tight hairpins), `MPCController` linearizes around the exact geometric curvature feedforward $\delta_{\text{ff},k} = \arctan(L \kappa_k)$:

$$\tan(\delta_k) \approx \tan(\delta_{\text{ff},k}) + \sec^2(\delta_{\text{ff},k})(\delta_k - \delta_{\text{ff},k})$$

This produces the linear time-varying error dynamics:

$$\mathbf{z}_{k+1} = \mathbf{A}_k \mathbf{z}_k + \mathbf{B}_k \delta_k + \mathbf{c}_k$$

where:

$$\mathbf{A}_k = \begin{bmatrix} 1 & v_k \Delta t \\ 0 & 1 \end{bmatrix}, \qquad \mathbf{B}_k = \begin{bmatrix} 0 \\ \frac{v_k}{L} \eta_{\text{wet}} \sec^2(\delta_{\text{ff},k}) \Delta t \end{bmatrix}$$

and $\mathbf{c}_k$ holds the first-order Taylor residual and path curvature disturbance $-v_k \kappa_k \Delta t$.

### Dense Convex Quadratic Program (QP)

Stacking the horizon predictions into $\mathbf{Z} = \mathbf{\Phi}\mathbf{z}_0 + \mathbf{\Gamma}\mathbf{u} + \mathbf{C}$ over steering sequence $\mathbf{u} = [\delta_0, \dots, \delta_{N-1}]^T$, the MPC objective minimizes tracking error, steering effort, and steering rate:

$$J(\mathbf{u}) = (\mathbf{Z} - \mathbf{Z}_{\text{ref}})^T \bar{\mathbf{Q}} (\mathbf{Z} - \mathbf{Z}_{\text{ref}}) + w_u \|\mathbf{u}\|_2^2 + w_{\Delta u} \|\mathbf{D}\mathbf{u} - \mathbf{d}_0\|_2^2$$

subject to box constraints $|\delta_k| \le 0.52\text{ rad}$, followed by a hard steering-rate clamp $|\delta_0 - \delta_{\text{prev}}| \le 1.20\text{ rad/s} \cdot \Delta t_{\text{ctrl}}$.

Because $\mathbf{H} = 2(\mathbf{\Gamma}^T \bar{\mathbf{Q}} \mathbf{\Gamma} + w_u \mathbf{I} + w_{\Delta u}\mathbf{D}^T\mathbf{D})$ is strictly positive definite, the QP has a unique global minimum that `scipy.optimize.minimize(..., method="L-BFGS-B", jac=True)` solves in under a millisecond per tick using the exact analytical gradient $\nabla J(\mathbf{u}) = \mathbf{H}\mathbf{u} + \mathbf{g}$.

### Friction-Aware Speed Budgeting and Traffic Corridor

Before building the QP matrices, MPC previews curvature and road-surface state up to 6.5 m ahead along the horizon and caps target speed by the lateral acceleration budget:

$$v_{\text{target}}(s) = \min\!\left(v_{\max}, \sqrt{\frac{a_{\text{lat,max}}(s)}{|\kappa_{\text{ahead}}| + 10^{-4}}}\right)$$

where $a_{\text{lat,max}} = 4.60\text{ m/s}^2$ on dry asphalt and $1.55\text{ m/s}^2$ on the wet-road patch. Simultaneously, moving traffic vehicles are propagated forward by $k\Delta t$ along the circuit so the reference lateral offset $d_{\text{ref},k}$ smoothly shifts into the open passing lane before the ego car arrives. Together, these elements allow MPC + EKF to complete the full 109.91 m circuit with **36.09 cm** cross-track RMSE, **0 collisions**, and **0.00 s** off-track time.
