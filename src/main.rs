//! Simulation runner and benchmark harness for `ev-optimal-slip-lqg`.
//!
//! Benchmarks classic hydraulic bang-bang ABS against the EKF + gain-scheduled LQG
//! optimal slip controller across two 100 km/h (27.8 m/s) -> 0 braking scenarios:
//!   1. Black Ice: constant mu = 0.15
//!   2. Dry-to-Ice Jump: mu = 0.90 dropping instantly to mu = 0.15 at t = 0.8 s

mod controllers;
mod ekf;
mod plant;

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::time::Instant;

use controllers::{ClassicBangBangAbs, EkfLqgController, LqrConfig};
use ekf::EkfConfig;
use plant::{
    ActuatorMode, BurckhardtTire, QuarterCarPlant, SensorNoiseConfig, VehicleParams,
};

const INITIAL_SPEED: f64 = 27.8; // 100 km/h
const DT: f64 = 0.001; // 1 kHz control loop
const MAX_SIM_TIME: f64 = 35.0; // safety cap [s]
const ACTIVE_SLIP_MIN_V: f64 = 1.5; // evaluate slip tracking while v >= 1.5 m/s
const LOG_DECIMATION: usize = 5; // log CSV every 5 ms (200 Hz) for crisp plots

#[derive(Debug, Clone, Copy)]
enum Scenario {
    BlackIce,
    DryToIceJump,
}

impl Scenario {
    fn slug(self) -> &'static str {
        match self {
            Scenario::BlackIce => "black_ice",
            Scenario::DryToIceJump => "dry_to_ice",
        }
    }

    fn display_name(self) -> &'static str {
        match self {
            Scenario::BlackIce => "Black Ice (mu=0.15)",
            Scenario::DryToIceJump => "Dry->Ice (0.90->0.15 @ 0.8s)",
        }
    }

    #[inline]
    fn mu_at(self, t: f64) -> f64 {
        match self {
            Scenario::BlackIce => 0.15,
            Scenario::DryToIceJump => {
                if t < 0.8 {
                    0.90
                } else {
                    0.15
                }
            }
        }
    }

    fn seed(self) -> u64 {
        match self {
            Scenario::BlackIce => 0x5EED_1CE0_0001,
            Scenario::DryToIceJump => 0x5EED_D21C_0002,
        }
    }
}

#[derive(Debug, Clone)]
struct RunMetrics {
    scenario: &'static str,
    controller: &'static str,
    stopping_distance_m: f64,
    stopping_time_s: f64,
    rms_slip_error: f64,
    max_slip: f64,
    wheel_lockup: bool,
    mean_latency_us: f64,
    p99_latency_us: f64,
}

fn run_classic_abs(scenario: Scenario, params: VehicleParams) -> RunMetrics {
    let mut plant = QuarterCarPlant::new(
        params,
        ActuatorMode::HydraulicOnly,
        INITIAL_SPEED,
        SensorNoiseConfig::default(),
        scenario.seed(),
    );
    let mut ctrl = ClassicBangBangAbs::new(params, INITIAL_SPEED);

    let csv_path = format!("data/{}_abs.csv", scenario.slug());
    let mut writer = BufWriter::new(File::create(&csv_path).expect("failed to create CSV"));
    writeln!(
        writer,
        "t,v,v_wheel,slip,lambda_star,mu_true,mu_est,torque_mot,torque_hyd,torque_total"
    )
    .unwrap();

    let mut latencies_ns: Vec<u64> = Vec::with_capacity((MAX_SIM_TIME / DT) as usize);
    let mut slip_sq_err_sum = 0.0_f64;
    let mut slip_samples = 0usize;
    let mut max_slip = 0.0_f64;
    let mut lockup_steps = 0usize;

    let mut step_idx = 0usize;
    let mut t = 0.0_f64;

    while plant.v > 0.01 && t < MAX_SIM_TIME {
        let mu_true = scenario.mu_at(t);
        let lam_star = BurckhardtTire::optimal_slip(mu_true);
        let meas = plant.read_sensors();

        let t0 = Instant::now();
        let cmd = ctrl.step(meas, DT);
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        latencies_ns.push(elapsed_ns);

        if step_idx % LOG_DECIMATION == 0 {
            writeln!(
                writer,
                "{:.4},{:.5},{:.5},{:.5},{:.5},{:.4},{:.4},{:.3},{:.3},{:.3}",
                t,
                plant.v,
                plant.omega * params.wheel_radius,
                plant.true_slip(),
                lam_star,
                mu_true,
                f64::NAN,
                plant.torque_mot,
                plant.torque_hyd,
                plant.total_torque(),
            )
            .unwrap();
        }

        if plant.v >= ACTIVE_SLIP_MIN_V {
            let slip = plant.true_slip();
            let err = slip - lam_star;
            slip_sq_err_sum += err * err;
            slip_samples += 1;
            if slip > max_slip {
                max_slip = slip;
            }
            if slip > 0.90 {
                lockup_steps += 1;
            }
        }

        plant.step(cmd, mu_true, DT);
        t += DT;
        step_idx += 1;
    }

    // Final point at stop
    let mu_end = scenario.mu_at(t);
    writeln!(
        writer,
        "{:.4},{:.5},{:.5},{:.5},{:.5},{:.4},{:.4},{:.3},{:.3},{:.3}",
        t,
        plant.v,
        plant.omega * params.wheel_radius,
        plant.true_slip(),
        BurckhardtTire::optimal_slip(mu_end),
        mu_end,
        f64::NAN,
        plant.torque_mot,
        plant.torque_hyd,
        plant.total_torque(),
    )
    .unwrap();
    writer.flush().unwrap();

    let (mean_us, p99_us) = compute_latency_stats(&mut latencies_ns);
    RunMetrics {
        scenario: scenario.display_name(),
        controller: "Classic Hydraulic ABS",
        stopping_distance_m: plant.distance,
        stopping_time_s: t,
        rms_slip_error: (slip_sq_err_sum / (slip_samples.max(1) as f64)).sqrt(),
        max_slip,
        wheel_lockup: lockup_steps > 20, // >20 ms locked
        mean_latency_us: mean_us,
        p99_latency_us: p99_us,
    }
}

fn run_ekf_lqg(scenario: Scenario, params: VehicleParams) -> RunMetrics {
    let mut plant = QuarterCarPlant::new(
        params,
        ActuatorMode::EvBlended,
        INITIAL_SPEED,
        SensorNoiseConfig::default(),
        scenario.seed(),
    );
    // Start with an agnostic mid-friction prior (mu_0 = 0.50) so the EKF must
    // genuinely identify both Black Ice (0.15) and Dry Asphalt (0.90) online!
    let mut ctrl = EkfLqgController::new(
        params,
        EkfConfig::default(),
        LqrConfig::default(),
        INITIAL_SPEED,
        0.50,
    );

    let csv_path = format!("data/{}_ekf_lqg.csv", scenario.slug());
    let mut writer = BufWriter::new(File::create(&csv_path).expect("failed to create CSV"));
    writeln!(
        writer,
        "t,v,v_wheel,slip,lambda_star,mu_true,mu_est,torque_mot,torque_hyd,torque_total"
    )
    .unwrap();

    let mut latencies_ns: Vec<u64> = Vec::with_capacity((MAX_SIM_TIME / DT) as usize);
    let mut slip_sq_err_sum = 0.0_f64;
    let mut slip_samples = 0usize;
    let mut max_slip = 0.0_f64;
    let mut lockup_steps = 0usize;

    let mut step_idx = 0usize;
    let mut t = 0.0_f64;

    while plant.v > 0.01 && t < MAX_SIM_TIME {
        let mu_true = scenario.mu_at(t);
        let lam_star = BurckhardtTire::optimal_slip(mu_true);
        let meas = plant.read_sensors();

        let t0 = Instant::now();
        let cmd = ctrl.step(meas, DT);
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        latencies_ns.push(elapsed_ns);

        if step_idx % LOG_DECIMATION == 0 {
            writeln!(
                writer,
                "{:.4},{:.5},{:.5},{:.5},{:.5},{:.4},{:.4},{:.3},{:.3},{:.3}",
                t,
                plant.v,
                plant.omega * params.wheel_radius,
                plant.true_slip(),
                lam_star,
                mu_true,
                ctrl.last_diag.mu_est,
                plant.torque_mot,
                plant.torque_hyd,
                plant.total_torque(),
            )
            .unwrap();
        }

        if plant.v >= ACTIVE_SLIP_MIN_V {
            let slip = plant.true_slip();
            let err = slip - lam_star;
            slip_sq_err_sum += err * err;
            slip_samples += 1;
            if slip > max_slip {
                max_slip = slip;
            }
            if slip > 0.90 {
                lockup_steps += 1;
            }
        }

        plant.step(cmd, mu_true, DT);
        t += DT;
        step_idx += 1;
    }

    let mu_end = scenario.mu_at(t);
    writeln!(
        writer,
        "{:.4},{:.5},{:.5},{:.5},{:.5},{:.4},{:.4},{:.3},{:.3},{:.3}",
        t,
        plant.v,
        plant.omega * params.wheel_radius,
        plant.true_slip(),
        BurckhardtTire::optimal_slip(mu_end),
        mu_end,
        ctrl.last_diag.mu_est,
        plant.torque_mot,
        plant.torque_hyd,
        plant.total_torque(),
    )
    .unwrap();
    writer.flush().unwrap();

    let (mean_us, p99_us) = compute_latency_stats(&mut latencies_ns);
    RunMetrics {
        scenario: scenario.display_name(),
        controller: "EV EKF-LQG Optimal",
        stopping_distance_m: plant.distance,
        stopping_time_s: t,
        rms_slip_error: (slip_sq_err_sum / (slip_samples.max(1) as f64)).sqrt(),
        max_slip,
        wheel_lockup: lockup_steps > 20,
        mean_latency_us: mean_us,
        p99_latency_us: p99_us,
    }
}

fn compute_latency_stats(samples_ns: &mut [u64]) -> (f64, f64) {
    if samples_ns.is_empty() {
        return (0.0, 0.0);
    }
    let sum: u128 = samples_ns.iter().map(|&x| x as u128).sum();
    let mean_us = (sum as f64) / (samples_ns.len() as f64) / 1000.0;
    samples_ns.sort_unstable();
    let p99_idx = ((samples_ns.len() as f64) * 0.99).ceil() as usize;
    let p99_us = (samples_ns[p99_idx.min(samples_ns.len() - 1)] as f64) / 1000.0;
    (mean_us, p99_us)
}

fn main() {
    fs::create_dir_all("data").expect("failed to create data/ directory");
    let params = VehicleParams::default();

    let scenarios = [Scenario::BlackIce, Scenario::DryToIceJump];
    let mut results = Vec::new();

    for &scenario in &scenarios {
        results.push(run_classic_abs(scenario, params));
        results.push(run_ekf_lqg(scenario, params));
    }

    println!();
    println!("EV Optimal Slip LQG vs. Classic Hydraulic Bang-Bang ABS (100 km/h -> 0)");
    println!("==================================================================================================================");
    println!(
        "{:<29} | {:<21} | {:>10} | {:>7} | {:>11} | {:>8} | {:>6} | {:>9} | {:>8}",
        "Scenario",
        "Controller",
        "Stop (m)",
        "Time(s)",
        "RMS SlipErr",
        "MaxSlip",
        "Lockup",
        "Mean (us)",
        "p99 (us)"
    );
    println!("------------------------------------------------------------------------------------------------------------------");

    for r in &results {
        println!(
            "{:<29} | {:<21} | {:>10.2} | {:>7.2} | {:>11.4} | {:>8.3} | {:>6} | {:>9.3} | {:>8.3}",
            r.scenario,
            r.controller,
            r.stopping_distance_m,
            r.stopping_time_s,
            r.rms_slip_error,
            r.max_slip,
            if r.wheel_lockup { "YES" } else { "NO" },
            r.mean_latency_us,
            r.p99_latency_us,
        );
    }
    println!("==================================================================================================================");

    // Print scenario deltas
    println!();
    for pair in results.chunks_exact(2) {
        let abs = &pair[0];
        let lqg = &pair[1];
        let dist_saved = abs.stopping_distance_m - lqg.stopping_distance_m;
        let dist_pct = 100.0 * dist_saved / abs.stopping_distance_m;
        let rms_reduction = 100.0 * (abs.rms_slip_error - lqg.rms_slip_error) / abs.rms_slip_error;
        println!(
            "[{}] EKF-LQG saves {:.2} m ({:+.1}%), cuts RMS slip error by {:.1}%",
            abs.scenario, dist_saved, -dist_pct, rms_reduction
        );
    }
    println!("\nTime-series CSV logs written to data/");
}
