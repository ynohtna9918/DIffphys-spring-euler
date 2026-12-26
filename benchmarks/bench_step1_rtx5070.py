"""Head-to-head A/B benchmark: v1.0 dynamic allocations vs. Step-1 static RolloutBuffers.

Run on Windows RTX 5070:
    python -m benchmarks.bench_step1_rtx5070 --device cuda:0
"""
import argparse
import time

import numpy as np
import warp as wp

from src.gradcheck import scenario
from src.mass_spring import make_chain
from src.warp_engine.kernels import squared_error
from src.warp_sim import WarpModel, loss_and_grad, step_semi_implicit_warp


def v1_loss_and_grad_baseline(model: WarpModel, x0_np, v0_np, dt: float, steps: int, targets_np):
    """Exact v1.0 implementation: 3x wp.zeros per step + (steps+1) H2D target uploads & 1D launches."""
    dev = model.device
    x0 = wp.array(x0_np, dtype=wp.vec3d, device=dev, requires_grad=True)
    v0 = wp.array(v0_np, dtype=wp.vec3d, device=dev, requires_grad=True)
    loss = wp.zeros(1, dtype=wp.float64, device=dev, requires_grad=True)
    for p in model.params().values():
        p.grad.zero_()

    tape = wp.Tape()
    with tape:
        xs, vs = [x0], [v0]
        for t in range(steps):
            F = wp.zeros(model.N, dtype=wp.vec3d, device=dev, requires_grad=True)
            x = wp.zeros(model.N, dtype=wp.vec3d, device=dev, requires_grad=True)
            v = wp.zeros(model.N, dtype=wp.vec3d, device=dev, requires_grad=True)
            step_semi_implicit_warp(model, xs[t], vs[t], F, dt, x, v)
            xs.append(x)
            vs.append(v)

        T = steps + 1
        scale = 1.0 / (T * model.N)
        for x_t, target_t in zip(xs, targets_np):
            t_wp = wp.array(target_t, dtype=wp.vec3d, device=dev)
            wp.launch(squared_error, dim=model.N, inputs=[x_t, t_wp, scale], outputs=[loss], device=dev)

    tape.backward(loss=loss)
    grads = {name: p.grad.numpy().copy() for name, p in model.params().items()}
    grads["x0"] = x0.grad.numpy().copy()
    grads["v0"] = v0.grad.numpy().copy()
    tape.zero()
    return float(loss.numpy()[0]), grads


def bench_fn(fn, device, warmup: int = 5, repeats: int = 20):
    for _ in range(warmup):
        fn()
    wp.synchronize_device(device)

    times_ms = []
    for _ in range(repeats):
        wp.synchronize_device(device)
        t0 = time.perf_counter()
        fn()
        wp.synchronize_device(device)
        times_ms.append((time.perf_counter() - t0) * 1e3)
    arr = np.asarray(times_ms)
    return float(np.median(arr)), float(np.percentile(arr, 99))


def make_chain_case(n_particles: int, steps: int, device):
    rng = np.random.default_rng(0)
    sys = make_chain(n_particles, k_d=2.0, drag=0.3, gravity=[0.0, -9.81, 0.0])
    x0 = sys.x + 0.02 * rng.normal(size=sys.x.shape)
    x0[0] = sys.x[0]
    v0 = 0.1 * rng.normal(size=sys.v.shape)
    v0[0] = 0.0
    targets = np.broadcast_to(sys.x, (steps + 1, n_particles, 3)).copy()
    model_v1 = WarpModel(sys, device=device, requires_grad=True)
    model_v2 = WarpModel(sys, device=device, requires_grad=True)
    return model_v1, model_v2, x0, v0, 1e-3, steps, targets


def main():
    wp.config.quiet = True
    wp.init()

    parser = argparse.ArgumentParser()
    default_dev = "cuda:0" if wp.get_cuda_device_count() > 0 else "cpu"
    parser.add_argument("--device", default=default_dev)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()

    dev = wp.get_device(args.device)
    print(f"Device: {dev} (arch/CUDA={dev.is_cuda})\n")

    # 1. Numerical & pointer-stability sanity check
    m2, x0, v0, dt, steps_chk, targets = scenario(device=dev, steps=200)
    m1 = WarpModel(
        make_chain(5, k_d=2.0, drag=0.3, gravity=[0, -9.81, 0]),
        device=dev,
        requires_grad=True,
    )
    m1.k_s.assign(m2.k_s.numpy())
    l1, g1 = v1_loss_and_grad_baseline(m1, x0, v0, dt, steps_chk, targets)
    buf = m2.get_buffers(steps_chk, requires_grad=True)
    buf.load_targets(targets)
    l2, g2 = loss_and_grad(m2, x0, v0, dt, steps_chk, buf.targets)
    ptrs_before = (buf.xs.ptr, buf.forces.ptr, buf.targets.ptr, buf.loss.ptr)
    for _ in range(5):
        loss_and_grad(m2, x0, v0, dt, steps_chk, buf.targets)
    buf_after = m2.get_buffers(steps_chk, requires_grad=True)
    ptrs_after = (buf_after.xs.ptr, buf_after.forces.ptr, buf_after.targets.ptr, buf_after.loss.ptr)

    max_grad_diff = max(np.abs(g1[k] - g2[k]).max() for k in g1)
    print(f"Parity check: |loss_v1 - loss_v2| = {abs(l1 - l2):.2e}, max |grad diff| = {max_grad_diff:.2e}")
    print(f"Static .ptr stability across 5 iters: {'PASS' if ptrs_before == ptrs_after else 'FAIL'}\n")

    # Brief GPU clock warm-up before timing matrix to avoid cold P-state skew on the first case
    if dev.is_cuda:
        _, mw, x0_w, v0_w, dt_w, _, targ_w = make_chain_case(1000, 200, dev)
        buf_w = mw.get_buffers(steps=200, requires_grad=True)
        buf_w.load_targets(targ_w)
        for _ in range(5):
            loss_and_grad(mw, x0_w, v0_w, dt_w, 200, buf_w.targets)
        wp.synchronize_device(dev)

    # 2. Timing matrix (Markdown table ready for GitHub README / PR)
    cases = [(5, 500), (5, 2000), (1000, 500)]
    print(
        "| Workload (`N`, `steps`) | v1.0 Allocs/Iter | v2 Allocs/Iter | "
        "v1.0 Median (P99) | v2 Static + H2D (P99) | v2 Static GPU-Resident (P99) | Speedup (GPU-Res) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for n_p, T in cases:
        mv1, mv2, x0_c, v0_c, dt_c, _, targ_c = make_chain_case(n_p, T, dev)
        v1_allocs = 3 * T + (T + 1) + 3
        v1_med, v1_p99 = bench_fn(
            lambda: v1_loss_and_grad_baseline(mv1, x0_c, v0_c, dt_c, T, targ_c),
            dev, repeats=args.repeats,
        )
        # End-to-end API (NumPy targets uploaded via PCIe H2D each iter)
        v2_h2d_med, v2_h2d_p99 = bench_fn(
            lambda: loss_and_grad(mv2, x0_c, v0_c, dt_c, T, targ_c),
            dev, repeats=args.repeats,
        )
        # Steady-state training hot path (targets pinned on GPU once; hits ptr fast path = 0 H2D bytes)
        buf_v2 = mv2.get_buffers(steps=T, requires_grad=True)
        buf_v2.load_targets(targ_c)
        v2_gpu_med, v2_gpu_p99 = bench_fn(
            lambda: loss_and_grad(mv2, x0_c, v0_c, dt_c, T, buf_v2.targets),
            dev, repeats=args.repeats,
        )
        speedup = v1_med / v2_gpu_med
        print(
            f"| `N={n_p:,}, T={T:,}` | {v1_allocs:,} | **0** | "
            f"{v1_med:.2f} ms ({v1_p99:.2f}) | {v2_h2d_med:.2f} ms ({v2_h2d_p99:.2f}) | "
            f"**{v2_gpu_med:.2f} ms** ({v2_gpu_p99:.2f}) | **{speedup:.2f}x** |"
        )

    if dev.is_cuda and getattr(dev, "is_mempool_enabled", False):
        peak_mb = wp.get_mempool_used_mem_high(dev) / (1024 ** 2)
        print(f"\nPeak Warp CUDA mempool usage: {peak_mb:.2f} MiB")


if __name__ == "__main__":
    main()
