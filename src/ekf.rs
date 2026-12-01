//! Zero-allocation discrete Extended Kalman Filter (EKF) in pure `f64` math.
//!
//! Estimates state `x = [v, omega, mu]^T` from noisy wheel speed and
//! longitudinal IMU acceleration, with innovation-adaptive friction covariance
//! scaling for rapid tracking across abrupt surface friction jumps (Dry -> Ice).

use crate::plant::{slip_ratio, BurckhardtTire, SensorReading, VehicleParams};

/// Tunable EKF noise parameters.
#[derive(Debug, Clone, Copy)]
pub struct EkfConfig {
    /// Process noise variance rates (continuous-equivalent diagonal scaled by dt)
    pub q_v: f64,
    pub q_omega: f64,
    pub q_mu_base: f64,
    /// Elevated `mu` process noise when acceleration innovation signals a surface jump
    pub q_mu_jump: f64,
    /// Measurement noise variances
    pub r_omega: f64,
    pub r_accel: f64,
    /// Innovation Mahalanobis threshold (squared) to trigger surface-jump adaptation
    pub jump_nis_threshold: f64,
}

impl Default for EkfConfig {
    fn default() -> Self {
        Self {
            q_v: 2e-5,
            q_omega: 0.5,
            q_mu_base: 0.015,
            q_mu_jump: 60.0,
            r_omega: 0.25 * 0.25,
            r_accel: 0.20 * 0.20,
            jump_nis_threshold: 6.5,
        }
    }
}

/// 3-state Extended Kalman Filter for `[v, omega, mu]`.
#[derive(Debug, Clone)]
pub struct SlipEkf {
    /// Estimated state `[v, omega, mu]`
    pub x: [f64; 3],
    /// State error covariance `P` (3x3, symmetric positive-definite)
    pub p: [[f64; 3]; 3],
    pub params: VehicleParams,
    pub config: EkfConfig,
    /// Exponentially smoothed squared acceleration innovation for jump detection
    nis_smooth: f64,
}

impl SlipEkf {
    pub fn new(params: VehicleParams, config: EkfConfig, initial_v: f64, initial_mu: f64) -> Self {
        let initial_omega = initial_v / params.wheel_radius;
        Self {
            x: [initial_v, initial_omega, initial_mu.clamp(0.05, 1.20)],
            p: [
                [1e-4, 0.0, 0.0],
                [0.0, 0.10, 0.0],
                [0.0, 0.0, 0.25],
            ],
            params,
            config,
            nis_smooth: 0.0,
        }
    }

    #[inline]
    pub fn v_est(&self) -> f64 {
        self.x[0]
    }

    #[inline]
    pub fn omega_est(&self) -> f64 {
        self.x[1]
    }

    #[inline]
    pub fn mu_est(&self) -> f64 {
        self.x[2]
    }

    #[inline]
    pub fn slip_est(&self) -> f64 {
        slip_ratio(self.x[0], self.x[1], self.params.wheel_radius)
    }

    /// Run one discrete EKF predict + Joseph-form update step (zero heap allocation).
    ///
    /// `applied_torque_est` is the controller's causal estimate of total wheel braking
    /// torque (`T_mot_est + T_hyd_est`).
    #[inline]
    pub fn update(&mut self, applied_torque_est: f64, meas: SensorReading, dt: f64) {
        let m = self.params.mass;
        let j = self.params.wheel_inertia;
        let r = self.params.wheel_radius;
        let fz = self.params.normal_load();

        let v = self.x[0].max(0.0);
        let omega = self.x[1].max(0.0);
        let mu = self.x[2].clamp(0.05, 1.20);

        // --- 1. Predict step ---
        let lam = slip_ratio(v, omega, r);
        let fx = BurckhardtTire::force(lam, mu, fz);
        let (dfx_dlam, dfx_dmu) = BurckhardtTire::force_partials(lam, mu, fz);

        let (dlam_dv, dlam_domega) = if v > 0.5 {
            (r * omega / (v * v), -r / v)
        } else {
            (1.0 / 0.5, -r / 0.5)
        };

        // Predicted state (Euler step at 1 kHz)
        let v_pred = (v - dt * (fx / m)).max(0.0);
        let omega_pred = (omega + dt * ((r * fx - applied_torque_est) / j)).max(0.0);
        let mu_pred = mu;

        // State transition Jacobian F = I + dt * df/dx
        let f_mat = [
            [
                1.0 - (dt / m) * dfx_dlam * dlam_dv,
                -(dt / m) * dfx_dlam * dlam_domega,
                -(dt / m) * dfx_dmu,
            ],
            [
                (dt * r / j) * dfx_dlam * dlam_dv,
                1.0 + (dt * r / j) * dfx_dlam * dlam_domega,
                (dt * r / j) * dfx_dmu,
            ],
            [0.0, 0.0, 1.0],
        ];

        // Evaluate innovation at predicted state to detect abrupt surface friction jumps
        let lam_p = slip_ratio(v_pred, omega_pred, r);
        let fx_p = BurckhardtTire::force(lam_p, mu_pred, fz);
        let accel_pred = -fx_p / m;
        let y_omega = meas.wheel_omega_meas - omega_pred;
        let y_accel = meas.accel_x_meas - accel_pred;

        let nis_accel = (y_accel * y_accel) / self.config.r_accel;
        self.nis_smooth = 0.65 * self.nis_smooth + 0.35 * nis_accel;

        let q_mu = if nis_accel > self.config.jump_nis_threshold
            || self.nis_smooth > self.config.jump_nis_threshold
        {
            self.config.q_mu_jump
        } else {
            self.config.q_mu_base
        };

        // P_pred = F * P * F^T + Q
        let fp = mat3_mul(&f_mat, &self.p);
        let mut p_pred = mat3_mul_transpose_b(&fp, &f_mat);
        p_pred[0][0] += self.config.q_v * dt;
        p_pred[1][1] += self.config.q_omega * dt;
        p_pred[2][2] += q_mu * dt;

        // --- 2. Measurement update ---
        let (dfx_dlam_p, dfx_dmu_p) = BurckhardtTire::force_partials(lam_p, mu_pred, fz);
        let (dlam_dv_p, dlam_domega_p) = if v_pred > 0.5 {
            (r * omega_pred / (v_pred * v_pred), -r / v_pred)
        } else {
            (1.0 / 0.5, -r / 0.5)
        };

        // Measurement Jacobian H (2x3) for z = [omega, a_x]
        let h_mat = [
            [0.0, 1.0, 0.0],
            [
                -(1.0 / m) * dfx_dlam_p * dlam_dv_p,
                -(1.0 / m) * dfx_dlam_p * dlam_domega_p,
                -(1.0 / m) * dfx_dmu_p,
            ],
        ];

        // PH^T (3x2)
        let mut pht = [[0.0; 2]; 3];
        for i in 0..3 {
            for k in 0..2 {
                pht[i][k] = p_pred[i][0] * h_mat[k][0]
                    + p_pred[i][1] * h_mat[k][1]
                    + p_pred[i][2] * h_mat[k][2];
            }
        }

        // Innovation covariance S = H * P * H^T + R (2x2)
        let s00 = h_mat[0][0] * pht[0][0]
            + h_mat[0][1] * pht[1][0]
            + h_mat[0][2] * pht[2][0]
            + self.config.r_omega;
        let s01 = h_mat[0][0] * pht[0][1] + h_mat[0][1] * pht[1][1] + h_mat[0][2] * pht[2][1];
        let s10 = h_mat[1][0] * pht[0][0] + h_mat[1][1] * pht[1][0] + h_mat[1][2] * pht[2][0];
        let s11 = h_mat[1][0] * pht[0][1]
            + h_mat[1][1] * pht[1][1]
            + h_mat[1][2] * pht[2][1]
            + self.config.r_accel;

        let det = s00 * s11 - s01 * s10;
        let inv_det = if det.abs() > 1e-12 { 1.0 / det } else { 0.0 };
        let s_inv = [
            [s11 * inv_det, -s01 * inv_det],
            [-s10 * inv_det, s00 * inv_det],
        ];

        // Kalman gain K = P * H^T * S^-1 (3x2)
        let mut k_gain = [[0.0; 2]; 3];
        for i in 0..3 {
            k_gain[i][0] = pht[i][0] * s_inv[0][0] + pht[i][1] * s_inv[1][0];
            k_gain[i][1] = pht[i][0] * s_inv[0][1] + pht[i][1] * s_inv[1][1];
        }

        // State update
        let mut v_new = v_pred + k_gain[0][0] * y_omega + k_gain[0][1] * y_accel;
        let omega_new = (omega_pred + k_gain[1][0] * y_omega + k_gain[1][1] * y_accel).max(0.0);
        let mu_new = (mu_pred + k_gain[2][0] * y_omega + k_gain[2][1] * y_accel).clamp(0.05, 1.20);

        // Velocity floor: during braking, wheel linear speed cannot stay far above vehicle speed
        let v_wheel = r * omega_new;
        if v_new < v_wheel - 0.5 {
            v_new = 0.7 * v_new + 0.3 * v_wheel;
        }
        v_new = v_new.max(0.0);

        self.x = [v_new, omega_new, mu_new];

        // Joseph stabilized covariance update: P = (I - KH) P_pred (I - KH)^T + K R K^T
        let mut ikh = [[0.0; 3]; 3];
        for i in 0..3 {
            for j_col in 0..3 {
                let id = if i == j_col { 1.0 } else { 0.0 };
                ikh[i][j_col] = id - (k_gain[i][0] * h_mat[0][j_col] + k_gain[i][1] * h_mat[1][j_col]);
            }
        }
        let tmp = mat3_mul(&ikh, &p_pred);
        let mut p_new = mat3_mul_transpose_b(&tmp, &ikh);
        for i in 0..3 {
            for j_col in 0..3 {
                p_new[i][j_col] += k_gain[i][0] * self.config.r_omega * k_gain[j_col][0]
                    + k_gain[i][1] * self.config.r_accel * k_gain[j_col][1];
            }
        }
        // Symmetrize & clamp tiny numerical noise
        for i in 0..3 {
            p_new[i][i] = p_new[i][i].max(1e-9);
            for j_col in (i + 1)..3 {
                let avg = 0.5 * (p_new[i][j_col] + p_new[j_col][i]);
                p_new[i][j_col] = avg;
                p_new[j_col][i] = avg;
            }
        }
        self.p = p_new;
    }
}

#[inline]
fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

#[inline]
fn mat3_mul_transpose_b(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[j][0] + a[i][1] * b[j][1] + a[i][2] * b[j][2];
        }
    }
    out
}
