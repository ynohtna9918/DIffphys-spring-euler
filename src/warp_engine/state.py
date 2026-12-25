import warp as wp
import numpy as np

class RolloutBuffers: 
    def __init__(self, steps: int, 
            N: int, device, 
            requires_grad: bool = True, 
            allocate_forces: bool = True):
        self.steps = int(steps)
        self.N = int(N) 
        self.device = wp.get_device(device)
        self.requires_grad = bool(requires_grad)
        self.allocate_forces = bool(allocate_forces)

        '''preallocate arrays.
        '''
        self.x0 = wp.zeros(self.N, dtype=wp.vec3d, device=self.device, requires_grad=self.requires_grad)
        self.v0 = wp.zeros(self.N, dtype=wp.vec3d, device=self.device, requires_grad=self.requires_grad)
        self.xs = wp.zeros((self.steps + 1, self.N), dtype=wp.vec3d, device=self.device, requires_grad=self.requires_grad)
        self.vs = wp.zeros((self.steps + 1, self.N), dtype=wp.vec3d, device=self.device, requires_grad=self.requires_grad)

        if self.allocate_forces:
            force_rows = max(self.steps, 1) if self.requires_grad else 1
            self.forces = wp.zeros((force_rows, self.N), 
                                   dtype=wp.vec3d, 
                                   device=self.device, 
                                   requires_grad=self.requires_grad)
        else: 
            self.forces = None

        self.targets = wp.zeros((self.steps + 1, self.N), 
                                dtype=wp.vec3d, 
                                device=self.device)
        self.loss = wp.zeros(1, dtype=wp.float64,
                             device=self.device,
                             requires_grad=self.requires_grad)

        self.x_views = [self.xs[t] for t in range(self.steps + 1)]
        self.v_views = [self.vs[t] for t in range(self.steps + 1)]

        if self.forces is not None:
            self.f_views = [self.forces[t] for t in range(self.steps)] if self.requires_grad else [self.forces[0] for _ in range(self.steps)]
        else:
            self.f_views = None


    def load_initial_state(self, x0_np, v0_np):
        self.x0.assign(np.asarray(x0_np, dtype=np.float64))
        self.v0.assign(np.asarray(v0_np, dtype=np.float64))

    def load_targets(self, targets):
        if isinstance(targets, wp.array) and targets.ndim == 2:
            if targets.ptr != self.targets.ptr:
                wp.copy(self.targets,targets)
        else:
            arr = np.asarray(targets, dtype=np.float64)
            if arr.shape != (self.steps + 1, self.N, 3):
                raise ValueError("targets should have shape" +
                                 f"(self.steps + 1, self.N, 3): {arr.shape}")
            self.targets.assign(arr)

    def zero_grads(self):
        self.loss.zero_()
        if self.requires_grad:
            self.loss.grad.zero_()
            self.x0.grad.zero_()
            self.v0.grad.zero_()
            self.xs.grad.zero_()
            self.vs.grad.zero_()
            if self.allocate_forces:
                self.forces.grad.zero_()

    

