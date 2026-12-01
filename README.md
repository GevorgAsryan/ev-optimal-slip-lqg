# `ev-optimal-slip-lqg`

**Zero-allocation Rust simulation benchmarking classic hydraulic bang-bang ABS against an EKF + gain-scheduled LQG optimal slip controller with high-bandwidth bidirectional EV motor torque.**

![EV EKF-LQG vs Classic Hydraulic ABS Benchmark](assets/comparison.png)

## Why EV Traction Motors Beat Hydraulic ABS

Hydraulic ABS is physically bottlenecked by two constraints: a **~40 ms caliper lag** and **braking-only actuation**. On low-friction surfaces or sudden dry-to-ice transitions, fixed-threshold Apply/Hold/Release cycling oscillates across the Burckhardt tire peak ($\lambda^*$), bleeding stopping distance and risking low-speed lockup.

Replacing reactive valve cycling with a **3-state EKF** (`[v, ω, μ]`) and a **closed-form gain-scheduled LQG controller** driving a **2 ms bidirectional EV motor** (with hydraulics blended only above the ±900 N·m motor limit) unlocks two capabilities:
1. **Continuous peak-slip tracking:** Tracks $\lambda^*(\hat{\mu})$ continuously across changing road friction (~6.7% on black ice, ~14.1% on dry asphalt) with >97% lower RMS slip error.
2. **Active hydraulic-lag cancellation:** During an instantaneous Dry $\to$ Ice jump ($\mu: 0.90 \to 0.15$ at $t = 0.8\text{ s}$), the EKF detects the friction cliff in ~10 ms and the EV motor fires a **−547 N·m propulsive pulse** to cancel sluggish residual hydraulic torque before the wheel can lock.

## Benchmark Results (`100 km/h → 0`, 1 kHz loop, noisy wheel encoder + IMU)

| Scenario | Controller | Stopping Distance | Stop Time | RMS Slip Error (`v ≥ 1.5 m/s`) | Max Slip | Wheel Lockup | Mean Loop Latency | p99 Loop Latency |
|---|---|---:|---:|---:|---:|:---:|---:|---:|
| **Black Ice** ($\mu = 0.15$) | Classic Hydraulic ABS | 278.26 m | 21.19 s | 0.3175 | 1.000 | YES | 0.033 µs | 0.084 µs |
| **Black Ice** ($\mu = 0.15$) | **EV EKF-LQG Optimal** | **262.88 m** (−5.5%) | **19.10 s** | **0.0090** (−97.2%) | **0.163** | **NO** | **0.241 µs** | **0.292 µs** |
| **Dry → Ice** ($0.90 \to 0.15$ @ $0.8\text{ s}$) | Classic Hydraulic ABS | 203.84 m | 18.25 s | 0.3514 | 1.000 | YES | 0.023 µs | 0.042 µs |
| **Dry → Ice** ($0.90 \to 0.15$ @ $0.8\text{ s}$) | **EV EKF-LQG Optimal** | **167.44 m** (−17.9%) | **15.15 s** | **0.0093** (−97.4%) | **0.169** | **NO** | **0.196 µs** | **0.250 µs** |

> On Black Ice, the theoretical point-mass friction floor is $v_0^2 / (2 \mu g) = 262.60\text{ m}$; EKF-LQG lands within **0.28 m (0.11%)** of the physical limit starting from an agnostic $\hat{\mu}_0 = 0.50$ prior, running in **<0.3 µs p99** with zero external crates and zero heap allocations in the control loop.

## Architecture & Quickstart

- [`src/plant.rs`](src/plant.rs) — Quarter-car RK4 dynamics (`v`, `ω`), normalized Burckhardt tire model, Gaussian sensor noise, 40 ms hydraulic vs. 2 ms bidirectional EV + hydraulic blend actuators.
- [`src/ekf.rs`](src/ekf.rs) — Pure-`f64` 3×3 Joseph-form discrete EKF estimating `[v, ω, μ]` with innovation-adaptive surface-jump covariance scaling.
- [`src/controllers.rs`](src/controllers.rs) — Reactive 3-state bang-bang hydraulic ABS baseline vs. analytical 2×2 CARE gain-scheduled LQG optimal slip controller.
- [`src/main.rs`](src/main.rs) / [`plot.py`](plot.py) — Benchmark runner, CSV telemetry logger (`data/*.csv`), and dark-mode comparison plotter (`assets/comparison.png`).

```bash
cargo run --release   # run both scenarios, log data/*.csv, print benchmark table
python3 plot.py       # render assets/comparison.png
```
