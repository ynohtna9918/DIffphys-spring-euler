import warp as wp

@wp.kernel
def external_forces(v: wp.array(dtype=wp.vec3d), inv_m: wp.array(dtype=wp.float64),
                    gravity: wp.vec3d, drag: wp.array(dtype=wp.float64),
                    F: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    m = wp.float64(0.0)
    if inv_m[i] > wp.float64(0.0):
        m = wp.float64(1.0) / inv_m[i]
    F[i] = m * gravity - drag[0] * v[i]       # "=" not "+=": this also resets F

@wp.kernel
def spring_forces(x: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3d),
                  springs: wp.array2d(dtype=wp.int32), rest: wp.array(dtype=wp.float64),
                  k_s: wp.array(dtype=wp.float64), k_d: wp.array(dtype=wp.float64),
                  F: wp.array(dtype=wp.vec3d)):
    s = wp.tid()
    i = springs[s, 0]
    j = springs[s, 1]
    d = x[j] - x[i]
    L = wp.length(d)
    if L < wp.float64(1.0e-12):
        return
    n = d / L
    rel_v = wp.dot(v[j] - v[i], n)
    f = (k_s[s] * (L - rest[s]) + k_d[s] * rel_v) * n
    wp.atomic_add(F, i, f)
    wp.atomic_sub(F, j, f)

@wp.kernel
def integrate_semi_implicit(x: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3d),
                            F: wp.array(dtype=wp.vec3d), inv_m: wp.array(dtype=wp.float64),
                            dt: wp.float64,
                            x_out: wp.array(dtype=wp.vec3d), v_out: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    v_new = v[i] + F[i] * inv_m[i] * dt
    v_out[i] = v_new
    x_out[i] = x[i] + v_new * dt
    
@wp.kernel
def squared_error(x: wp.array(dtype=wp.vec3d), target: wp.array(dtype=wp.vec3d),
                  scale: wp.float64, loss: wp.array(dtype=wp.float64)):
    i = wp.tid()
    d = x[i] - target[i]
    wp.atomic_add(loss, 0, scale * wp.dot(d, d))

@wp.kernel
def trajectory_mse_2d(x: wp.array2d(dtype=wp.vec3d), target: wp.array2d(dtype=wp.vec3d),
                  scale: wp.float64, loss: wp.array(dtype=wp.float64)):
    t, i = wp.tid()
    diff = x[t, i] - target[t, i]
    wp.atomic_add(loss, 0, scale * wp.dot(diff, diff))
