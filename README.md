# diffphys — Differentiable Mass–Spring Simulation in NVIDIA Warp/CUDA

[![tests](https://github.com/ynohtna9918/DIffphys-spring-euler/actions/workflows/test.yml/badge.svg)](https://github.com/ynohtna9918/DIffphys-spring-euler/actions/workflows/test.yml)

A 3D differentiable mass–spring simulator built in two verified layers: a float64 NumPy reference core validated against analytic mechanics, and an NVIDIA Warp/CUDA implementation with reverse-mode autodiff (`wp.Tape`) used for gradient-based system identification and GPU systems benchmarking.

![Project overview](figures/overview.png)

*Every panel is measured live from this repository via `python -m scripts.plot_overview` (RTX 5070 / WSL2 Ubuntu, Warp 1.18.0).*

| | Panel | Verified Result |
|---|---|---|
| **Physics** | a, b | 5-mass chain under gravity. Semi-implicit Euler keeps energy within ±0.5% while explicit Euler gains +22.1% in 2 s |
| **Warp / CUDA port** | c | Matches NumPy reference after 2,000 steps on `cuda:0` (`max \|Δx\| = 4.4e-16 m`, `max \|Δv\| = 3.4e-15 m/s`; CPU `max \|Δv\| = 4.4e-16 m/s`) |
| **Gradients** | d | `wp.Tape` autodiff vs central finite differences across 6 parameter groups on `cuda:0`: worst relative error 1.1e-8 (target < 1e-5) |
| **GPU Speed** | e | RTX 5070 (`cuda:0`, float64): **282–289×** faster than NumPy at 100k particles (`~62 µs/step`), **313–321×** faster at 1M particles (`~0.61 ms/step`) |
| **System ID** | f | 4 unknown spring stiffnesses recovered from 2 mm-noise trajectories via Adam: worst error 0.31% (seed 0), 0.81% over 8 random starts |

---

## Status (`v1.0` Complete)

- **95 tests passing** across CPU and `cuda:0` (`NVIDIA GeForce RTX 5070`, `sm_120`, Warp `1.18.0`) via `python -m pytest -q`.
- **Analytic acceptance suite (`A, A2, B, C`)**: ALL PASS on NumPy, Warp CPU, and Warp `cuda:0`.
- **Technical note**: [`docs/v1_note.md`](docs/v1_note.md).

## RTX 5070 Baseline Benchmark (`float64`, `scripts/bench_warp.py`)

Measured on NVIDIA GeForce RTX 5070 (12 GiB, Blackwell `sm_120`, Warp `1.18.0`, WSL2 Ubuntu):

| Particles | NumPy (CPU) | Warp (CPU) | Warp (`cuda:0`, RTX 5070) | GPU vs. NumPy |
|---:|---:|---:|---:|---:|
| 10 | 20.4 µs | 19.6 µs | 50.6 µs | 0.40× *(launch-bound)* |
| 1,000 | 149.2 µs | 32.9 µs | 32.0 µs | 4.7× *(launch-bound)* |
| 100,000 | 17,652.1 µs | 1,512.6 µs | **62.5 µs** | **282×** |
| 1,000,000 | 191,814.0 µs | 18,023.8 µs | **613.5 µs** | **313×** |

**Key GPU Systems Observations (motivating v2):**
1. **CPU Kernel-Launch Bound (`N ≤ 1,000`)**: Step latency stays in the `32–51 µs` floor because every step launches 3 separate kernels (`external_forces`, `spring_forces`, `integrate_semi_implicit`). Eliminating launch overhead for small-system rollouts requires **CUDA Graph capture (`wp.ScopedCapture`)** and **kernel fusion**.
2. **Bandwidth & FP64 Throughput Ceiling (`N ≥ 100k`)**: Once GPU occupancy saturates (`100k → 1M` scales 9.8× in step time: `62.5 µs → 613.5 µs`), performance is bounded by global memory traffic (24-byte `wp.vec3d` loads/stores + force buffer round-trips), consumer-GPU FP64 throughput (1:64 vs. FP32 on RTX 5070), and `wp.atomic_add` contention in `spring_forces`.

---

## Roadmap (`v2` — GPU Systems & MLSys Refactor)

Keeping the 95-test numerical suite as a strict regression guardrail, v2 focuses on GPU execution efficiency and PyTorch interoperability on RTX 5070 (profiled with `nsys` and `ncu`):

- [ ] **Zero-Allocation Rollouts & CUDA Graphs**: Pre-allocated contiguous state buffers (eliminating per-step `wp.zeros` allocator churn) + `wp.ScopedCapture` forward/backward capture.
- [ ] **Batched Multi-Env & Memory Layout Study**: `B = 1 → 4096` parallel rollouts comparing `[B, N]` vs. `[N, B]`, AoS vs. SoA coalescing, and FP32 vs. FP64 throughput/accuracy roofline.
- [ ] **Scatter (`atomic_add`) vs. Fused CSR-Gather Kernel**: Collapsing 3 per-step launches into a single zero-atomic particle-centric kernel without global force buffer round-trips.
- [ ] **Zero-Copy PyTorch Autograd (`DLPack`)**: Custom `torch.autograd.Function` via `wp.from_torch` / `wp.to_torch` to remove `.numpy()` host-device syncs and run native `torch.optim` + `torch.profiler`.
- [ ] **Segmented Gradient Checkpointing**: Bounding peak VRAM for long rollouts (`T = 500 / 2000 / 5000`).

---

## Quick Start

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt

python -m pytest -q                              # 95 tests on CUDA machines (77 on CPU-only)
python -m scripts.check_cases                    # NumPy acceptance cases A, A2, B, C
python -m scripts.check_cases --warp --device cuda:0
python -m scripts.gradcheck                      # autodiff vs central finite differences
python -m scripts.system_id                      # writes figures/system_id.png
python -m scripts.bench_warp                     # NumPy vs Warp CPU vs Warp CUDA
python -m scripts.plot_overview                  # regenerates figures/overview.png
```

## Physics Model

- **State**: positions `x` `(N, 3)`, velocities `v` `(N, 3)`, inverse masses (`0` = pinned); `+y` is up.
- **Spring `(i, j)`**: `d = x_j - x_i`, `L = |d|`, `n = d / L`, `f = [k_s (L - L0) + k_d (v_j - v_i)·n] n` (applied `+f` to `i`, `-f` to `j`).
- **External forces**: gravity `m g` on free particles and global linear drag `-c v`.
- **Integrators**: explicit Euler, semi-implicit (symplectic) Euler (default), and midpoint.

## Validation Summary

| Check | Analytic / Target | Measured |
|---|---|---|
| Oscillator period | 2π√(m/k) = 0.6283 s | 0.6283 s |
| Energy, semi-implicit, 4 s | bounded | max deviation 0.50 % |
| Energy after 2 s (explicit / semi-implicit / midpoint) | grows / bounded / ≈ flat | +22.1 % / −0.4 % / +0.0 % |
| Hanging mass equilibrium length | L0 + mg/k = 1.0981 m | 1.0981 m |
| Chain of 5 settled spring lengths | 0.6924 / 0.5943 / 0.4962 / 0.3981 m | exact to 4 decimals (CPU & `cuda:0`) |
| Momentum conservation (free pair) | conserved | change < 1e-10 |
| Damped peaks | 0.1·e^(−0.5 t) | within 0.1 % |
| Two free masses, period | 2π√(μ/k) = 0.4443 s | error 8e-6 |
| Warp vs NumPy (chain of 5, 2,000 steps) | identical | CPU `max \|Δv\| = 4.4e-16`; `cuda:0` `max \|Δv\| = 3.4e-15` |
| Autodiff gradients vs central finite differences | < 1e-5 | worst relative error 1.1e-8 (`cuda:0`) |
| System ID (4 stiffnesses, 2 mm noise, 8 seeds) | 150 / 100 / 80 / 120 N/m (< 5%) | worst error 0.81 % |

![Energy of the three integrators](figures/energy_comparison.png)

![System identification](figures/system_id.png)

## Repository Layout

- `src/mass_spring.py` — `SpringSystem`, vectorized + loop force references, three integrators, system factories
- `src/warp_sim.py` — NVIDIA Warp forward/adjoint kernels, `WarpModel`, `simulate_warp`, differentiable `rollout`, `loss_and_grad`
- `src/gradcheck.py` — finite-difference vs. autodiff gradient verification
- `src/system_id.py` — Adam stiffness recovery from noisy trajectories
- `tests/` — physics conservation laws, vectorized-vs-loop, Warp CPU/CUDA parity, gradients, system ID (95 tests with CUDA)
- `scripts/` — acceptance checks, benchmarks, gradient checks, figure generation
- `docs/v1_note.md` — concise v1 technical write-up
- `figures/` — live-generated validation and benchmark plots

## Notes on Development

Core physics modeling, NumPy reference integrators, and validation test design were developed independently, with AI coding tools used as an engineering assistant on parts of the v1 Warp port, visualization scripts, and CI boilerplate. All benchmarks and numerical results are measured directly from code in this repository and enforced by automated tests.
