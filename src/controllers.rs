//! Braking controllers:
//! 1. Classic reactive hydraulic bang-bang ABS (Apply / Hold / Release thresholds on slip & wheel decel).
//! 2. Continuous EKF + gain-scheduled LQG optimal slip controller with bidirectional EV motor
//!    torque and hydraulic blending when demand exceeds motor limits.

use crate::ekf::{EkfConfig, SlipEkf};
use crate::plant::{slip_ratio, ActuatorCommand, BurckhardtTire, SensorReading, VehicleParams};

/// Valve state for classic hydraulic bang-bang ABS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbsValveState {
    Apply,
    Hold,
    Release,
}

/// Classic Bosch-style reactive hydraulic bang-bang ABS controller.
///
/// Operates solely on noisy wheel speed and IMU acceleration with fixed slip and
/// wheel-deceleration thresholds, commanding hydraulic valve states (Apply / Hold / Release).
#[derive(Debug, Clone)]
pub struct ClassicBangBangAbs {
    params: VehicleParams,
    /// Pseudo-vehicle speed reference [m/s]
    v_ref: f64,
    /// Filtered wheel angular velocity [rad/s]
    omega_filt: f64,
    /// Filtered wheel angular acceleration [rad/s²]
    omega_dot_filt: f64,
    /// Filtered longitudinal acceleration [m/s²]
    accel_filt: f64,
    /// Modeled hydraulic pressure/torque state for Hold mode [N·m]
    hyd_torque_est: f64,
    /// Active valve state
    pub state: AbsValveState,
    /// Held torque setpoint in Hold state [N·m]
    hold_torque: f64,
}

impl ClassicBangBangAbs {
    /// Slip thresholds (classic fixed calibration, no online `mu` adaptation)
    const SLIP_HIGH: f64 = 0.16;
    const SLIP_LOW: f64 = 0.08;
    /// Excess wheel angular deceleration threshold [rad/s²]
    const DECEL_RELEASE: f64 = -16.0;
    /// Wheel re-acceleration threshold to enter Hold [rad/s²]
    const ACCEL_HOLD_HIGH: f64 = 6.0;

    pub fn new(params: VehicleParams, initial_v: f64) -> Self {
        let omega0 = initial_v / params.wheel_radius;
        Self {
            params,
            v_ref: initial_v,
            omega_filt: omega0,
            omega_dot_filt: 0.0,
            accel_filt: 0.0,
            hyd_torque_est: 0.0,
            state: AbsValveState::Apply,
            hold_torque: 0.0,
        }
    }

    #[inline]
    pub fn step(&mut self, meas: SensorReading, dt: f64) -> ActuatorCommand {
        let r = self.params.wheel_radius;

        // Lightweight 1st-order sensor filtering (zero allocation)
        let alpha_w = dt / (0.006 + dt);
        let omega_prev = self.omega_filt;
        self.omega_filt += alpha_w * (meas.wheel_omega_meas - self.omega_filt);

        let raw_omega_dot = (self.omega_filt - omega_prev) / dt;
        let alpha_dw = dt / (0.008 + dt);
        self.omega_dot_filt += alpha_dw * (raw_omega_dot - self.omega_dot_filt);

        let alpha_a = dt / (0.020 + dt);
        self.accel_filt += alpha_a * (meas.accel_x_meas - self.accel_filt);

        // Classic IMU-aided reference speed integration
        let a_ref = self.accel_filt.clamp(-11.5, 0.0);
        self.v_ref = (self.v_ref + a_ref * dt).max(0.0);
        let v_wheel = r * self.omega_filt;
        if v_wheel > self.v_ref {
            self.v_ref = v_wheel;
        }

        // Low-speed ABS cutout below 0.8 m/s to come to a clean full stop
        if self.v_ref < 0.8 {
            let cmd_t = self.params.max_hyd_torque;
            self.hyd_torque_est += (dt / self.params.tau_hyd) * (cmd_t - self.hyd_torque_est);
            self.state = AbsValveState::Apply;
            return ActuatorCommand {
                motor_torque_cmd: 0.0,
                hydraulic_torque_cmd: cmd_t,
            };
        }

        let slip_est = slip_ratio(self.v_ref, self.omega_filt, r);
        // Excess wheel deceleration relative to vehicle deceleration
        let wheel_decel_margin = self.omega_dot_filt - (a_ref / r);

        // 3-state reactive bang-bang logic (Release / Hold / Apply)
        let next_state = match self.state {
            AbsValveState::Apply => {
                if slip_est > Self::SLIP_HIGH || wheel_decel_margin < Self::DECEL_RELEASE {
                    AbsValveState::Release
                } else if slip_est > Self::SLIP_LOW && wheel_decel_margin < -8.0 {
                    AbsValveState::Hold
                } else {
                    AbsValveState::Apply
                }
            }
            AbsValveState::Release => {
                if self.omega_dot_filt > Self::ACCEL_HOLD_HIGH && slip_est < Self::SLIP_HIGH {
                    AbsValveState::Hold
                } else if slip_est < Self::SLIP_LOW && wheel_decel_margin > -4.0 {
                    AbsValveState::Apply
                } else {
                    AbsValveState::Release
                }
            }
            AbsValveState::Hold => {
                if slip_est > Self::SLIP_HIGH || wheel_decel_margin < Self::DECEL_RELEASE {
                    AbsValveState::Release
                } else if slip_est < Self::SLIP_LOW && wheel_decel_margin > -4.0 {
                    AbsValveState::Apply
                } else {
                    AbsValveState::Hold
                }
            }
        };

        if next_state == AbsValveState::Hold && self.state != AbsValveState::Hold {
            self.hold_torque = self.hyd_torque_est;
        }
        self.state = next_state;

        let hyd_cmd = match self.state {
            AbsValveState::Apply => self.params.max_hyd_torque,
            AbsValveState::Hold => self.hold_torque,
            AbsValveState::Release => 0.0,
        };

        self.hyd_torque_est += (dt / self.params.tau_hyd) * (hyd_cmd - self.hyd_torque_est);

        ActuatorCommand {
            motor_torque_cmd: 0.0,
            hydraulic_torque_cmd: hyd_cmd,
        }
    }
}

/// Tunable LQR weights for the gain-scheduled optimal slip controller.
#[derive(Debug, Clone, Copy)]
pub struct LqrConfig {
    /// State penalty on slip ratio error `e_lambda^2`
    pub q_slip: f64,
    /// State penalty on integrated slip error `z_I^2`
    pub q_int: f64,
    /// Reference control effort penalty `r_0` (scheduled with `b_lambda^2` across speed)
    pub r_effort_ref: f64,
    /// Reference input gain `b_ref` (evaluated near 20 m/s) for uniform closed-loop bandwidth
    pub b_ref: f64,
    /// Integrator anti-windup clamp [slip·s]
    pub int_clamp: f64,
    /// Target fraction of peak slip `lambda*` (e.g. 0.98 keeps operation right on the peak plateau
    /// with extra stability margin against sensor noise)
    pub peak_slip_fraction: f64,
}

impl Default for LqrConfig {
    fn default() -> Self {
        Self {
            q_slip: 1.8e7,
            q_int: 1.5e9,
            r_effort_ref: 1.0,
            b_ref: 0.01375, // R / (J * 20 m/s)
            int_clamp: 0.03,
            peak_slip_fraction: 0.99,
        }
    }
}

/// Telemetry snapshot from the EKF-LQG controller for logging.
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct LqgDiagnostics {
    pub v_est: f64,
    pub omega_est: f64,
    pub mu_est: f64,
    pub slip_est: f64,
    pub lambda_star_est: f64,
    pub k_slip: f64,
    pub k_int: f64,
}

/// Continuous EKF + Gain-Scheduled LQG Optimal Slip Controller.
///
/// 1. Runs the 3x3 discrete EKF to estimate `[v, omega, mu]`.
/// 2. Computes the optimal peak slip `lambda*(mu_hat)` and feedforward equilibrium torque.
/// 3. Linearizes the slip dynamics around `(v_hat, mu_hat, lambda*)` and solves the
///    2x2 augmented Continuous Algebraic Riccati Equation (CARE) analytically in closed form.
/// 4. Allocates total braking torque between the 2 ms bidirectional EV motor and the 40 ms
///    hydraulic brake (hydraulics blended only above motor limits; motor actively cancels
///    residual hydraulic decay during Dry->Ice drops).
#[derive(Debug, Clone)]
pub struct EkfLqgController {
    pub ekf: SlipEkf,
    params: VehicleParams,
    lqr: LqrConfig,
    /// Integral of slip error `z_I = \int (lambda_hat - lambda_ref) dt`
    slip_integral: f64,
    /// Causal internal actuator observers (driven solely by controller's own commands)
    t_hyd_est: f64,
    t_mot_est: f64,
    /// Last diagnostics for CSV logging
    pub last_diag: LqgDiagnostics,
}

impl EkfLqgController {
    pub fn new(
        params: VehicleParams,
        ekf_cfg: EkfConfig,
        lqr_cfg: LqrConfig,
        initial_v: f64,
        initial_mu_guess: f64,
    ) -> Self {
        let ekf = SlipEkf::new(params, ekf_cfg, initial_v, initial_mu_guess);
        let lam_star = BurckhardtTire::optimal_slip(initial_mu_guess);
        Self {
            ekf,
            params,
            lqr: lqr_cfg,
            slip_integral: 0.0,
            t_hyd_est: 0.0,
            t_mot_est: 0.0,
            last_diag: LqgDiagnostics {
                v_est: initial_v,
                omega_est: initial_v / params.wheel_radius,
                mu_est: initial_mu_guess,
                slip_est: 0.0,
                lambda_star_est: lam_star,
                k_slip: 0.0,
                k_int: 0.0,
            },
        }
    }

    #[inline]
    pub fn step(&mut self, meas: SensorReading, dt: f64) -> ActuatorCommand {
        // 1. EKF state update using causal actuator torque estimate from previous step
        let applied_torque_est = self.t_mot_est + self.t_hyd_est;
        self.ekf.update(applied_torque_est, meas, dt);

        let v_hat = self.ekf.v_est();
        let omega_hat = self.ekf.omega_est();
        let mu_hat = self.ekf.mu_est();
        let slip_hat = self.ekf.slip_est();
        let lam_star = BurckhardtTire::optimal_slip(mu_hat);
        let lam_ref = self.lqr.peak_slip_fraction * lam_star;

        let m = self.params.mass;
        let j = self.params.wheel_inertia;
        let r = self.params.wheel_radius;
        let fz = self.params.normal_load();

        // Low-speed clean-stop handoff below 0.8 m/s
        if v_hat < 0.8 {
            let stop_torque = (r * mu_hat * fz * 1.05).clamp(120.0, self.params.max_mot_torque);
            let cmd = self.allocate_torques(stop_torque);
            self.update_actuator_observers(cmd, dt);
            self.last_diag = LqgDiagnostics {
                v_est: v_hat,
                omega_est: omega_hat,
                mu_est: mu_hat,
                slip_est: slip_hat,
                lambda_star_est: lam_star,
                k_slip: 0.0,
                k_int: 0.0,
            };
            return cmd;
        }

        // 2. Linearize slip dynamics around (v_hat, mu_hat, lam_ref):
        //    d(lambda)/dt = -(1/v)*(R^2/J + (1-lambda)/m)*F_x(lambda, mu) + (R/(J*v))*T_b
        let v_sched = v_hat.max(2.0);
        let fx_ref = BurckhardtTire::force(lam_ref, mu_hat, fz);
        let (dfx_dlam_local, _) = BurckhardtTire::force_partials(slip_hat.max(lam_ref), mu_hat, fz);
        // Use worst-case (least stabilizing) slope between lam_ref and current slip_hat
        let slope = dfx_dlam_local.min(0.0);

        let a_lam = (1.0 / v_sched)
            * ((fx_ref / m) - (r * r / j + (1.0 - lam_ref) / m) * slope);
        let b_lam = r / (j * v_sched);

        // 3. Closed-form analytical 2x2 CARE solution for augmented [e_lambda, z_I]:
        //    Schedule R_u = r_effort_ref * (b_lam / b_ref)^2 so closed-loop slip bandwidth
        //    remains invariant across 27.8 -> 1.2 m/s and well inside the 2 ms motor pole.
        let ratio = b_lam / self.lqr.b_ref;
        let r_u = self.lqr.r_effort_ref * ratio * ratio;
        let beta = (b_lam * b_lam) / r_u; // == b_ref^2 / r_effort_ref

        let p12 = (self.lqr.q_int / beta).sqrt();
        let p11 = (a_lam + (a_lam * a_lam + beta * (self.lqr.q_slip + 2.0 * p12)).sqrt()) / beta;

        let k_slip = (b_lam / r_u) * p11;
        let k_int = (b_lam / r_u) * p12;

        // 4. Feedforward equilibrium torque + LQR state feedback
        let t_eq = (r + j * (1.0 - lam_ref) / (m * r)) * fx_ref;
        let e_slip = slip_hat - lam_ref;

        let u_unsat = t_eq - k_slip * e_slip - k_int * self.slip_integral;
        let u_min = -self.params.max_mot_torque;
        let u_max = self.params.max_mot_torque + self.params.max_hyd_torque;
        let u_cmd = u_unsat.clamp(u_min, u_max);

        // Conditional integration (anti-windup)
        let saturated_hi = u_unsat > u_max && e_slip < 0.0;
        let saturated_lo = u_unsat < u_min && e_slip > 0.0;
        if !saturated_hi && !saturated_lo {
            self.slip_integral =
                (self.slip_integral + e_slip * dt).clamp(-self.lqr.int_clamp, self.lqr.int_clamp);
        }

        // 5. Torque allocation: EV motor primary (2 ms, bidirectional), hydraulics blended only
        //    above motor torque limits, with active motor cancellation of hydraulic lag.
        let cmd = self.allocate_torques(u_cmd);
        self.update_actuator_observers(cmd, dt);

        self.last_diag = LqgDiagnostics {
            v_est: v_hat,
            omega_est: omega_hat,
            mu_est: mu_hat,
            slip_est: slip_hat,
            lambda_star_est: lam_star,
            k_slip,
            k_int,
        };

        cmd
    }

    #[inline]
    fn allocate_torques(&self, total_torque_cmd: f64) -> ActuatorCommand {
        // Hydraulics only cover steady demand exceeding electric motor braking capacity
        let hyd_cmd = (total_torque_cmd - self.params.max_mot_torque)
            .clamp(0.0, self.params.max_hyd_torque);
        // Bidirectional EV motor delivers the remainder AND actively cancels lagging hydraulic torque
        let mot_cmd = (total_torque_cmd - self.t_hyd_est)
            .clamp(-self.params.max_mot_torque, self.params.max_mot_torque);

        ActuatorCommand {
            motor_torque_cmd: mot_cmd,
            hydraulic_torque_cmd: hyd_cmd,
        }
    }

    #[inline]
    fn update_actuator_observers(&mut self, cmd: ActuatorCommand, dt: f64) {
        self.t_hyd_est += (dt / self.params.tau_hyd) * (cmd.hydraulic_torque_cmd - self.t_hyd_est);
        self.t_mot_est += (dt / self.params.tau_mot) * (cmd.motor_torque_cmd - self.t_mot_est);
    }
}
