//! Quarter-car longitudinal vehicle plant, Burckhardt tire model,
//! actuator dynamics (hydraulic vs. bidirectional EV + hydraulic blend),
//! and deterministic Gaussian sensor noise.

/// Physical parameters for a quarter-car EV model.
#[derive(Debug, Clone, Copy)]
pub struct VehicleParams {
    /// Quarter-car mass [kg]
    pub mass: f64,
    /// Wheel rotational inertia [kg·m²]
    pub wheel_inertia: f64,
    /// Effective tire radius [m]
    pub wheel_radius: f64,
    /// Gravitational acceleration [m/s²]
    pub gravity: f64,
    /// Hydraulic actuator first-order lag [s] (40 ms)
    pub tau_hyd: f64,
    /// Electric motor actuator first-order lag [s] (2 ms)
    pub tau_mot: f64,
    /// Maximum hydraulic braking torque per wheel [N·m]
    pub max_hyd_torque: f64,
    /// Bidirectional electric motor torque limit per wheel [N·m] (+/-)
    pub max_mot_torque: f64,
}

impl Default for VehicleParams {
    fn default() -> Self {
        Self {
            mass: 450.0,
            wheel_inertia: 1.2,
            wheel_radius: 0.33,
            gravity: 9.81,
            tau_hyd: 0.040,
            tau_mot: 0.002,
            max_hyd_torque: 2200.0,
            max_mot_torque: 900.0,
        }
    }
}

impl VehicleParams {
    #[inline]
    pub fn normal_load(&self) -> f64 {
        self.mass * self.gravity
    }
}

/// Burckhardt tire friction model parameterized by peak road friction `mu`.
///
/// Uses the exact Burckhardt functional form:
///   mu_tire(lambda) = c1 * (1 - exp(-c2 * |lambda|)) - c3 * |lambda|
/// where `c2(mu)` shifts smoothly with surface friction so the peak slip ratio
/// `lambda*(mu)` is realistic across surfaces (~6.7% on black ice, ~14.1% on dry
/// asphalt) and the exact peak equals `mu`.
pub struct BurckhardtTire;

impl BurckhardtTire {
    /// Constant ratio gamma = c3 / c1 matching classic Burckhardt fits.
    const GAMMA: f64 = 0.40;

    /// Smooth surface-dependent Burckhardt stiffness parameter `c2(mu)`.
    /// Strictly yields monotonically increasing `mu * c2(mu)` for all `mu > 0`,
    /// preserving global EKF friction observability.
    #[inline]
    pub fn c2(mu: f64) -> f64 {
        let mu_c = mu.clamp(0.05, 1.25);
        let u = mu_c / 0.35;
        22.0 + 68.0 / (1.0 + u * u)
    }

    /// Derivative `dc2 / dmu`.
    #[inline]
    fn dc2_dmu(mu: f64) -> f64 {
        let mu_c = mu.clamp(0.05, 1.25);
        let u = mu_c / 0.35;
        let denom = 1.0 + u * u;
        -68.0 * (2.0 * u / 0.35) / (denom * denom)
    }

    /// Optimal peak slip ratio `lambda*(mu)` where `d(mu_tire)/d(lambda) = 0`.
    #[inline]
    pub fn optimal_slip(mu: f64) -> f64 {
        let c2 = Self::c2(mu);
        (c2 / Self::GAMMA).ln() / c2
    }

    /// Unnormalized Burckhardt peak height `f_max(c2)`.
    #[inline]
    fn f_max(c2: f64) -> f64 {
        1.0 - (Self::GAMMA / c2) * (1.0 + (c2 / Self::GAMMA).ln())
    }

    /// Effective utilized friction coefficient `mu_eff(lambda, mu)`.
    /// Odd function of `lambda`: positive for braking slip (`v > R*omega`),
    /// negative for traction slip (`v < R*omega`).
    #[inline]
    pub fn mu_eff(lambda: f64, mu: f64) -> f64 {
        let mu_c = mu.clamp(0.05, 1.25);
        let sign = if lambda >= 0.0 { 1.0 } else { -1.0 };
        let s = lambda.abs().min(1.0);
        let c2 = Self::c2(mu_c);
        let f_val = 1.0 - (-c2 * s).exp() - Self::GAMMA * s;
        let f_max = Self::f_max(c2);
        sign * mu_c * (f_val / f_max)
    }

    /// Tire longitudinal braking force `F_x(lambda, mu)` [N].
    #[inline]
    pub fn force(lambda: f64, mu: f64, fz: f64) -> f64 {
        fz * Self::mu_eff(lambda, mu)
    }

    /// Partial derivatives `(dFx/dlambda, dFx/dmu)` for EKF Jacobians and LQR linearization.
    #[inline]
    pub fn force_partials(lambda: f64, mu: f64, fz: f64) -> (f64, f64) {
        let mu_c = mu.clamp(0.05, 1.25);
        let sign = if lambda >= 0.0 { 1.0 } else { -1.0 };
        let s = lambda.abs().min(1.0);
        let c2 = Self::c2(mu_c);
        let exp_term = (-c2 * s).exp();
        let f_val = 1.0 - exp_term - Self::GAMMA * s;
        let f_max = Self::f_max(c2);

        // d(mu_eff)/d(lambda): even function of lambda
        let df_ds = c2 * exp_term - Self::GAMMA;
        let dmu_eff_dlambda = mu_c * df_ds / f_max;

        // d(mu_eff)/d(mu) via exact chain rule through c2(mu)
        let phi = f_val / f_max;
        let df_dc2 = s * exp_term;
        // d(f_max)/dc2 = gamma * ln(c2 / gamma) / c2^2
        let dfmax_dc2 = Self::GAMMA * (c2 / Self::GAMMA).ln() / (c2 * c2);
        let dphi_dc2 = (df_dc2 * f_max - f_val * dfmax_dc2) / (f_max * f_max);
        let dc2_dmu = Self::dc2_dmu(mu_c);
        let dmu_eff_dmu = sign * (phi + mu_c * dphi_dc2 * dc2_dmu);

        (fz * dmu_eff_dlambda, fz * dmu_eff_dmu)
    }
}

/// Compute longitudinal braking slip ratio `lambda = (v - R*omega) / max(v, v_min)`.
#[inline]
pub fn slip_ratio(v: f64, omega: f64, wheel_radius: f64) -> f64 {
    let v_eff = v.max(0.5);
    ((v - wheel_radius * omega) / v_eff).clamp(-1.0, 1.0)
}

/// Actuator configuration: classic hydraulic-only vs. EV motor + hydraulic blend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActuatorMode {
    HydraulicOnly,
    EvBlended,
}

/// Torque commands sent to the plant actuators [N·m].
#[derive(Debug, Clone, Copy, Default)]
pub struct ActuatorCommand {
    /// Electric motor torque command (+ braking / regen, - propulsive) [N·m]
    pub motor_torque_cmd: f64,
    /// Hydraulic caliper braking torque command (>= 0) [N·m]
    pub hydraulic_torque_cmd: f64,
}

/// Noisy sensor measurements provided to controllers and EKF.
#[derive(Debug, Clone, Copy)]
pub struct SensorReading {
    /// Measured wheel angular velocity [rad/s]
    pub wheel_omega_meas: f64,
    /// Measured longitudinal acceleration (negative during braking) [m/s²]
    pub accel_x_meas: f64,
}

/// Deterministic zero-allocation PRNG (xoshiro256**) with Box-Muller Gaussian sampling.
#[derive(Debug, Clone)]
pub struct GaussianRng {
    state: [u64; 4],
    spare: Option<f64>,
}

impl GaussianRng {
    pub fn from_seed(seed: u64) -> Self {
        // SplitMix64 seeding
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9e3779b97f4a7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            x ^ (x >> 31)
        };
        Self {
            state: [next(), next(), next(), next()],
            spare: None,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = (self.state[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Uniform float in `(0, 1)`.
    #[inline]
    fn next_uniform(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Standard normal `N(0, 1)` sample.
    #[inline]
    pub fn next_normal(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.next_uniform().max(1e-15);
        let u2 = self.next_uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }
}

/// Sensor noise standard deviations.
#[derive(Debug, Clone, Copy)]
pub struct SensorNoiseConfig {
    /// Wheel speed encoder noise std-dev [rad/s]
    pub sigma_omega: f64,
    /// Longitudinal IMU accelerometer noise std-dev [m/s²]
    pub sigma_accel: f64,
}

impl Default for SensorNoiseConfig {
    fn default() -> Self {
        Self {
            sigma_omega: 0.25,
            sigma_accel: 0.20,
        }
    }
}

/// Quarter-car plant state and RK4 integrator.
#[derive(Debug, Clone)]
pub struct QuarterCarPlant {
    pub params: VehicleParams,
    pub mode: ActuatorMode,
    /// Longitudinal vehicle velocity [m/s]
    pub v: f64,
    /// Wheel angular velocity [rad/s]
    pub omega: f64,
    /// Distance traveled [m]
    pub distance: f64,
    /// Actual hydraulic braking torque [N·m]
    pub torque_hyd: f64,
    /// Actual EV motor torque (+ braking, - propulsive) [N·m]
    pub torque_mot: f64,
    /// Last true longitudinal acceleration [m/s²]
    pub accel_x: f64,
    /// Sensor noise settings
    pub noise: SensorNoiseConfig,
    rng: GaussianRng,
}

impl QuarterCarPlant {
    pub fn new(
        params: VehicleParams,
        mode: ActuatorMode,
        initial_v: f64,
        noise: SensorNoiseConfig,
        seed: u64,
    ) -> Self {
        Self {
            params,
            mode,
            v: initial_v,
            omega: initial_v / params.wheel_radius,
            distance: 0.0,
            torque_hyd: 0.0,
            torque_mot: 0.0,
            accel_x: 0.0,
            noise,
            rng: GaussianRng::from_seed(seed),
        }
    }

    #[inline]
    pub fn true_slip(&self) -> f64 {
        slip_ratio(self.v, self.omega, self.params.wheel_radius)
    }

    #[inline]
    pub fn total_torque(&self) -> f64 {
        self.torque_mot + self.torque_hyd
    }

    /// Sample noisy wheel speed and IMU acceleration.
    #[inline]
    pub fn read_sensors(&mut self) -> SensorReading {
        let omega_meas = (self.omega + self.noise.sigma_omega * self.rng.next_normal()).max(0.0);
        let accel_meas = self.accel_x + self.noise.sigma_accel * self.rng.next_normal();
        SensorReading {
            wheel_omega_meas: omega_meas,
            accel_x_meas: accel_meas,
        }
    }

    /// Advance the quarter-car dynamics by `dt` [s] using 4th-order Runge-Kutta
    /// with 4 internal substeps for stiff low-speed wheel stability.
    pub fn step(&mut self, cmd: ActuatorCommand, mu_true: f64, dt: f64) {
        let hyd_cmd = cmd.hydraulic_torque_cmd.clamp(0.0, self.params.max_hyd_torque);
        let mot_cmd = match self.mode {
            ActuatorMode::HydraulicOnly => 0.0,
            ActuatorMode::EvBlended => cmd
                .motor_torque_cmd
                .clamp(-self.params.max_mot_torque, self.params.max_mot_torque),
        };

        let substeps = 4;
        let h = dt / (substeps as f64);
        let fz = self.params.normal_load();

        for _ in 0..substeps {
            if self.v <= 1e-4 {
                self.v = 0.0;
                self.omega = 0.0;
                self.accel_x = 0.0;
                return;
            }

            let y0 = [self.v, self.omega, self.torque_hyd, self.torque_mot];
            let k1 = self.deriv(y0, hyd_cmd, mot_cmd, mu_true, fz);
            let y1 = [
                (y0[0] + 0.5 * h * k1[0]).max(0.0),
                (y0[1] + 0.5 * h * k1[1]).max(0.0),
                (y0[2] + 0.5 * h * k1[2]).max(0.0),
                y0[3] + 0.5 * h * k1[3],
            ];
            let k2 = self.deriv(y1, hyd_cmd, mot_cmd, mu_true, fz);
            let y2 = [
                (y0[0] + 0.5 * h * k2[0]).max(0.0),
                (y0[1] + 0.5 * h * k2[1]).max(0.0),
                (y0[2] + 0.5 * h * k2[2]).max(0.0),
                y0[3] + 0.5 * h * k2[3],
            ];
            let k3 = self.deriv(y2, hyd_cmd, mot_cmd, mu_true, fz);
            let y3 = [
                (y0[0] + h * k3[0]).max(0.0),
                (y0[1] + h * k3[1]).max(0.0),
                (y0[2] + h * k3[2]).max(0.0),
                y0[3] + h * k3[3],
            ];
            let k4 = self.deriv(y3, hyd_cmd, mot_cmd, mu_true, fz);

            let v_prev = self.v;
            self.v = (y0[0] + (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])).max(0.0);
            self.omega =
                (y0[1] + (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])).max(0.0);
            self.torque_hyd = (y0[2]
                + (h / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]))
                .clamp(0.0, self.params.max_hyd_torque);
            self.torque_mot = match self.mode {
                ActuatorMode::HydraulicOnly => 0.0,
                ActuatorMode::EvBlended => (y0[3]
                    + (h / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]))
                    .clamp(-self.params.max_mot_torque, self.params.max_mot_torque),
            };
            self.distance += 0.5 * (v_prev + self.v) * h;

            // Update instantaneous longitudinal acceleration
            let lam = slip_ratio(self.v, self.omega, self.params.wheel_radius);
            let fx = BurckhardtTire::force(lam, mu_true, fz);
            self.accel_x = -fx / self.params.mass;
        }
    }

    #[inline]
    fn deriv(&self, y: [f64; 4], hyd_cmd: f64, mot_cmd: f64, mu_true: f64, fz: f64) -> [f64; 4] {
        let v = y[0];
        let omega = y[1];
        let t_hyd = y[2];
        let t_mot = y[3];

        let lam = slip_ratio(v, omega, self.params.wheel_radius);
        let fx = BurckhardtTire::force(lam, mu_true, fz);

        let dv = -fx / self.params.mass;
        // Static friction clamp when wheel is locked (omega == 0) under net braking torque
        let net_wheel_torque = self.params.wheel_radius * fx - (t_hyd + t_mot);
        let domega = if omega <= 1e-6 && net_wheel_torque < 0.0 {
            0.0
        } else {
            net_wheel_torque / self.params.wheel_inertia
        };
        let dt_hyd = (hyd_cmd - t_hyd) / self.params.tau_hyd;
        let dt_mot = match self.mode {
            ActuatorMode::HydraulicOnly => 0.0,
            ActuatorMode::EvBlended => (mot_cmd - t_mot) / self.params.tau_mot,
        };

        [dv, domega, dt_hyd, dt_mot]
    }
}
