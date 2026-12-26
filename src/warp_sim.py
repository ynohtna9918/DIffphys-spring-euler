"""Warp port of the mass-spring core (semi-implicit Euler, float64, 3-D), forward and backward."""
import dataclasses

import numpy as np
import warp as wp

from .mass_spring import SpringSystem, total_energy
from .warp_engine.state import RolloutBuffers

from .warp_engine.kernels import (
    external_forces,
    integrate_semi_implicit,
    spring_forces,
    squared_error,
    trajectory_mse_2d,
)

class WarpModel:
    """The parts of a SpringSystem that stay fixed during a rollout, copied to one device.

    k_s, k_d and rest are per-spring arrays and drag is a 1-element array, so that
    with requires_grad=True the tape collects d(loss)/d(each of them).
    """

    def __init__(self, sys: SpringSystem, device=None, requires_grad=False):
        if sys.x.shape[1] != 3:
            raise ValueError(f"the Warp backend is 3-D only, got dim = {sys.x.shape[1]}")
        self.device = wp.get_device(device)
        self.N = sys.x.shape[0]
        self.M = sys.springs.shape[0]
        self.inv_m = wp.array(sys.inv_masses, dtype=wp.float64, device=self.device)
        self.springs = wp.array(sys.springs.astype(np.int32).reshape(self.M, 2),
                                dtype=wp.int32, device=self.device)
        self.gravity = wp.vec3d(*sys.gravity)

        def param(values):
            return wp.array(np.asarray(values, dtype=np.float64), dtype=wp.float64,
                            device=self.device, requires_grad=requires_grad)
        
        self.k_s = param(np.full(self.M, sys.k_s))
        self.k_d = param(np.full(self.M, sys.k_d))
        self.rest = param(sys.rest_lengths)
        self.drag = param([sys.drag])
        self.cache = {}

    def params(self):
        """The differentiable parameters, by name."""
        return {"k_s": self.k_s, "k_d": self.k_d, "rest": self.rest, "drag": self.drag}

    def get_buffers(self, steps: int, requires_grad: bool, allocate_forces: bool = True) -> RolloutBuffers:
        key = (int(steps), bool(requires_grad), bool(allocate_forces))
        if key not in self.cache:
            self.cache[key] = RolloutBuffers(int(steps),
                                             self.N,
                                             self.device, 
                                             requires_grad, 
                                             allocate_forces)
        return self.cache.get(key)         

def compute_forces_warp(model: WarpModel, x, v, F):
    wp.launch(external_forces, dim=model.N,
              inputs=[v, model.inv_m, model.gravity, model.drag], outputs=[F],
              device=model.device)
    wp.launch(spring_forces, dim=model.M,
              inputs=[x, v, model.springs, model.rest, model.k_s, model.k_d], outputs=[F],
              device=model.device)


def step_semi_implicit_warp(model: WarpModel, x, v, F, dt, x_out, v_out):
    compute_forces_warp(model, x, v, F)
    wp.launch(integrate_semi_implicit, dim=model.N,
              inputs=[x, v, F, model.inv_m, dt], outputs=[x_out, v_out],
              device=model.device)


# def simulate_warp(sys: SpringSystem, dt: float, steps: int, device=None):
#     """Same contract as simulate(..., step_semi_implicit_euler); sys is not modified."""
#     model = WarpModel(sys, device)
#     xs0 = np.zeros((steps + 1, model.N, 3))
#     vs0 = np.zeros((steps + 1, model.N, 3))
#     xs0[0], vs0[0] = sys.x, sys.v
#     xs = wp.array(xs0, dtype=wp.vec3d, device=model.device)      # shape (steps+1, N)
#     vs = wp.array(vs0, dtype=wp.vec3d, device=model.device)
#     F = wp.zeros(model.N, dtype=wp.vec3d, device=model.device)

#     for t in range(steps):
#         step_semi_implicit_warp(model, xs[t], vs[t], F, dt, xs[t + 1], vs[t + 1])

#     xs_np, vs_np = xs.numpy(), vs.numpy()                         # (steps+1, N, 3)
#     energies = np.array([total_energy(dataclasses.replace(sys, x=xs_np[t], v=vs_np[t]))
#                          for t in range(steps + 1)])
#     return xs_np, vs_np, energies


def rollout_2d(model: WarpModel, x0, v0, dt: float, steps: int, requires_grad: bool | None = None):
    """Differentiable rollout: lists of steps+1 position and velocity arrays.

    Initially, I intialized the wp.zeros three times per iteration, which causes
    millions of allocations. Now I made only 3 times of allocations.
    """
    grad = bool(x0.requires_grad or v0.requires_grad or model.k_s.requires_grad) if requires_grad is None else bool(requires_grad)
    buf = model.get_buffers(steps=steps, requires_grad=grad)

    # if grad:
    #     #we don't use zero grads because we may need buf.loss
    #     # buf.zero_grads()
    #     buf.xs.grad.zero_()
    #     buf.vs.grad.zero_()
    #     if buf.forces is not None:
    #         buf.forces.grad.zero_()

    wp.copy(buf.x_views[0], x0) 
    wp.copy(buf.v_views[0], v0)

    for t in range(steps):
        step_semi_implicit_warp(model, 
                                buf.x_views[t], 
                                buf.v_views[t],
                                buf.f_views[t],
                                dt,
                                buf.x_views[t + 1],
                                buf.v_views[t + 1])
    return (buf.xs, buf.vs)

def rollout(model: WarpModel, x0, v0, dt: float, steps: int):
    xs, vs = rollout_2d(model, x0, v0, dt, steps)
    grad = bool(x0.requires_grad or v0.requires_grad or model.k_s.requires_grad)
    buf = model.get_buffers(steps, 
                            requires_grad= grad)
    return (buf.x_views, buf.v_views)

def trajectory_loss(xs, targets, loss):
    """Add mean over steps and particles of |x - target|^2 into loss[0].

    targets: (len(xs), N, 3) numpy array or a list of wp arrays of the same length.
    """
    if (isinstance(xs, wp.array) and 
        xs.ndim == 2 and 
        (isinstance(targets, np.ndarray)
          or (isinstance(targets, wp.array) 
              and targets.ndim == 2))):
        T, N = len(xs), xs[0].shape[0]
        scale = 1.0 / (T * N)
        if not isinstance(targets, wp.array):
            targets = wp.array(targets, dtype=wp.vec3d, device=xs.device)

        wp.launch(trajectory_mse_2d, dim=(T, N), inputs=[xs, targets, scale], 
                outputs=[loss], device=xs.device)
    else:
        T, N = len(xs), xs[0].shape[0]
        scale = 1.0 / (T * N)
        for t in range(T):
            x, target = xs[t], targets[t]
            if not isinstance(target, wp.array):
                target = wp.array(target, dtype=wp.vec3d, device=x.device)
            wp.launch(squared_error, dim=N, inputs=[x, target, scale], outputs=[loss], 
                      device=x.device)

def loss_and_grad(model: WarpModel, x0_np, v0_np, dt, steps, targets):
    """One forward + backward pass. Returns (loss, {name: gradient as numpy})."""

    buf = model.get_buffers(steps=steps, requires_grad=True)

    buf.load_initial_state(x0_np, v0_np)
    buf.load_targets(targets)

    buf.zero_grads()

    for p in model.params().values():
        p.grad.zero_()

    tape = wp.Tape()
    with tape:
        xs, _ = rollout_2d(model, buf.x0, buf.v0, dt, steps)
        trajectory_loss(xs, buf.targets, buf.loss)
    tape.backward(loss=buf.loss)

    grads = {name: p.grad.numpy().copy() for name, p in model.params().items()}
    grads["x0"] = buf.x0.grad.numpy().copy()
    grads["v0"] = buf.v0.grad.numpy().copy()
    tape.zero()
    return float(buf.loss.numpy()[0]), grads


def loss_only(model: WarpModel, x0_np, v0_np, dt, steps, targets):
    """Forward pass only (no tape): the same loss as loss_and_grad."""

    buf = model.get_buffers(steps=steps, requires_grad=False)

    buf.load_initial_state(x0_np, v0_np)
    buf.load_targets(targets)
    buf.loss.zero_()

    xs, _ = rollout_2d(model, buf.x0, buf.v0, dt, steps)

    trajectory_loss(xs, buf.targets, buf.loss)
    return float(buf.loss.numpy()[0])

def simulate_warp(sys: SpringSystem, dt: float, steps: int, device=None):
    model = WarpModel(sys, device, requires_grad=False)
    buf = model.get_buffers(steps=steps, requires_grad=False)
    buf.load_initial_state(sys.x, sys.v)
    rollout_2d(model, buf.x0, buf.v0, dt, steps, requires_grad=False)
    xs_np = buf.xs.numpy()
    vs_np = buf.vs.numpy()

    energies = np.array([total_energy(dataclasses.replace(sys, x=xs_np[t], v=vs_np[t]))
                         for t in range(steps + 1)])
    
    return (xs_np, vs_np, energies)

