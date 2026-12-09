from matplotlib import animation
import matplotlib.pyplot as plt
import matplotlib.style as mplstyle
from numba import njit
import numpy as np

# Constants
G = 6.67430e-11

# Masses
b1_mass = 1e20
b2_mass = 1e20
b3_mass = 1e20

# Body 1 initial position & velocity
b1_x_0 = -1.5e5
b1_y_0 = -5e4
b1_x_v_initial = 20.0
b1_y_v_initial = -65.0

# Body 2 initial position & velocity
b2_x_0 = 1.5e5
b2_y_0 = 5e4
b2_x_v_initial = -20.0
b2_y_v_initial = 65.0

# Body 3 initial position & velocity
b3_x_0 = 0.0
b3_y_0 = -1e5
b3_x_v_initial = 0.0
b3_y_v_initial = 0.0

# Integration step size and measurements
dt = 0.001
measurements = 50000000


@njit(fastmath=True)
def derivatives_3body(state, G, m1, m2, m3):
    b1x, b1y, b1vx, b1vy, b2x, b2y, b2vx, b2vy, b3x, b3y, b3vx, b3vy = state

    dx = b2x - b1x
    dy = b2y - b1y
    dx1 = b3x - b1x
    dy1 = b3y - b1y
    dx2 = b3x - b2x
    dy2 = b3y - b2y

    r = np.sqrt(dx ** 2 + dy ** 2)
    r1 = np.sqrt(dx1 ** 2 + dy1 ** 2)
    r2 = np.sqrt(dx2 ** 2 + dy2 ** 2)

    r3 = r ** 3
    r1_3 = r1 ** 3
    r2_3 = r2 ** 3

    b1ax = G * m2 * dx / r3 + G * m3 * dx1 / r1_3
    b1ay = G * m2 * dy / r3 + G * m3 * dy1 / r1_3
    b2ax = -G * m1 * dx / r3 + G * m3 * dx2 / r2_3
    b2ay = -G * m1 * dy / r3 + G * m3 * dy2 / r2_3
    b3ax = -G * m1 * dx1 / r1_3 - G * m2 * dx2 / r2_3
    b3ay = -G * m1 * dy1 / r1_3 - G * m2 * dy2 / r2_3

    out = np.empty(12, dtype=np.float64)
    out[0] = b1vx
    out[1] = b1vy
    out[2] = b1ax
    out[3] = b1ay
    out[4] = b2vx
    out[5] = b2vy
    out[6] = b2ax
    out[7] = b2ay
    out[8] = b3vx
    out[9] = b3vy
    out[10] = b3ax
    out[11] = b3ay
    return out


@njit(fastmath=True)
def compute_total_energy(b1x, b1y, b1vx, b1vy, b2x, b2y, b2vx, b2vy, b3x, b3y, b3vx, b3vy, G, m1, m2, m3):
    r12 = np.sqrt((b2x - b1x) ** 2 + (b2y - b1y) ** 2)
    r23 = np.sqrt((b3x - b2x) ** 2 + (b3y - b2y) ** 2)
    r31 = np.sqrt((b1x - b3x) ** 2 + (b1y - b3y) ** 2)

    kinetic = (
        0.5 * m1 * (b1vx ** 2 + b1vy ** 2)
        + 0.5 * m2 * (b2vx ** 2 + b2vy ** 2)
        + 0.5 * m3 * (b3vx ** 2 + b3vy ** 2)
    )
    potential = -G * (
        (m1 * m2 / r12)
        + (m2 * m3 / r23)
        + (m3 * m1 / r31)
    )
    return kinetic + potential


@njit(fastmath=True)
def run_rk4_3body(
    measurements,
    dt,
    G,
    m1,
    m2,
    m3,
    b1x_0,
    b1y_0,
    b1vx_0,
    b1vy_0,
    b2x_0,
    b2y_0,
    b2vx_0,
    b2vy_0,
    b3x_0,
    b3y_0,
    b3vx_0,
    b3vy_0,
):
    b1_x_pos = np.empty(measurements, dtype=np.float64)
    b1_y_pos = np.empty(measurements, dtype=np.float64)
    b1_x_vel = np.empty(measurements, dtype=np.float64)
    b1_y_vel = np.empty(measurements, dtype=np.float64)

    b2_x_pos = np.empty(measurements, dtype=np.float64)
    b2_y_pos = np.empty(measurements, dtype=np.float64)
    b2_x_vel = np.empty(measurements, dtype=np.float64)
    b2_y_vel = np.empty(measurements, dtype=np.float64)

    b3_x_pos = np.empty(measurements, dtype=np.float64)
    b3_y_pos = np.empty(measurements, dtype=np.float64)
    b3_x_vel = np.empty(measurements, dtype=np.float64)
    b3_y_vel = np.empty(measurements, dtype=np.float64)

    energy_errors = np.empty(measurements, dtype=np.float64)

    state = np.array(
        (
            b1x_0, b1y_0, b1vx_0, b1vy_0,
            b2x_0, b2y_0, b2vx_0, b2vy_0,
            b3x_0, b3y_0, b3vx_0, b3vy_0,
        ),
        dtype=np.float64,
    )

    b1_x_pos[0] = state[0]
    b1_y_pos[0] = state[1]
    b1_x_vel[0] = state[2]
    b1_y_vel[0] = state[3]

    b2_x_pos[0] = state[4]
    b2_y_pos[0] = state[5]
    b2_x_vel[0] = state[6]
    b2_y_vel[0] = state[7]

    b3_x_pos[0] = state[8]
    b3_y_pos[0] = state[9]
    b3_x_vel[0] = state[10]
    b3_y_vel[0] = state[11]

    initial_energy = compute_total_energy(
        state[0], state[1], state[2], state[3],
        state[4], state[5], state[6], state[7],
        state[8], state[9], state[10], state[11],
        G, m1, m2, m3,
    )
    energy_errors[0] = 0.0

    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0

    for i in range(measurements - 1):
        k1 = derivatives_3body(state, G, m1, m2, m3)
        k2 = derivatives_3body(state + half_dt * k1, G, m1, m2, m3)
        k3 = derivatives_3body(state + half_dt * k2, G, m1, m2, m3)
        k4 = derivatives_3body(state + dt * k3, G, m1, m2, m3)
        state = state + sixth_dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        idx = i + 1
        b1_x_pos[idx] = state[0]
        b1_y_pos[idx] = state[1]
        b1_x_vel[idx] = state[2]
        b1_y_vel[idx] = state[3]

        b2_x_pos[idx] = state[4]
        b2_y_pos[idx] = state[5]
        b2_x_vel[idx] = state[6]
        b2_y_vel[idx] = state[7]

        b3_x_pos[idx] = state[8]
        b3_y_pos[idx] = state[9]
        b3_x_vel[idx] = state[10]
        b3_y_vel[idx] = state[11]

        cur_energy = compute_total_energy(
            state[0], state[1], state[2], state[3],
            state[4], state[5], state[6], state[7],
            state[8], state[9], state[10], state[11],
            G, m1, m2, m3,
        )
        energy_errors[idx] = np.abs((cur_energy - initial_energy) / initial_energy) * 100.0

    return (
        b1_x_pos,
        b1_y_pos,
        b1_x_vel,
        b1_y_vel,
        b2_x_pos,
        b2_y_pos,
        b2_x_vel,
        b2_y_vel,
        b3_x_pos,
        b3_y_pos,
        b3_x_vel,
        b3_y_vel,
        energy_errors,
    )


@njit(fastmath=True)
def compute_max_position_error(
    dt,
    b1_x_pos,
    b1_y_pos,
    b2_x_pos,
    b2_y_pos,
    b3_x_pos,
    b3_y_pos,
    ref_b1_x,
    ref_b1_y,
    ref_b2_x,
    ref_b2_y,
    ref_b3_x,
    ref_b3_y,
    ref_len,
):
    max_pos_error = 0.0
    n = len(b1_x_pos)
    for idx in range(n):
        t = idx * dt
        ref_idx = int(np.rint(t / 0.01))
        if ref_idx < ref_len:
            err_b1 = np.sqrt(
                (b1_x_pos[idx] - ref_b1_x[ref_idx]) ** 2
                + (b1_y_pos[idx] - ref_b1_y[ref_idx]) ** 2
            )
            err_b2 = np.sqrt(
                (b2_x_pos[idx] - ref_b2_x[ref_idx]) ** 2
                + (b2_y_pos[idx] - ref_b2_y[ref_idx]) ** 2
            )
            err_b3 = np.sqrt(
                (b3_x_pos[idx] - ref_b3_x[ref_idx]) ** 2
                + (b3_y_pos[idx] - ref_b3_y[ref_idx]) ** 2
            )
            step_max = max(err_b1, max(err_b2, err_b3))
            if step_max > max_pos_error:
                max_pos_error = step_max
    return max_pos_error


print("Running RK4 3-body simulation with energy tracking (Numba fastmath)...")

(
    b1_x_positions,
    b1_y_positions,
    b1_x_velocities,
    b1_y_velocities,
    b2_x_positions,
    b2_y_positions,
    b2_x_velocities,
    b2_y_velocities,
    b3_x_positions,
    b3_y_positions,
    b3_x_velocities,
    b3_y_velocities,
    energy_errors,
) = run_rk4_3body(
    measurements,
    dt,
    G,
    b1_mass,
    b2_mass,
    b3_mass,
    b1_x_0,
    b1_y_0,
    b1_x_v_initial,
    b1_y_v_initial,
    b2_x_0,
    b2_y_0,
    b2_x_v_initial,
    b2_y_v_initial,
    b3_x_0,
    b3_y_0,
    b3_x_v_initial,
    b3_y_v_initial,
)

print("Simulation complete. Loading reference arrays for position error comparison...")

# ==========================================
# REFERENCE INTERPOLATION & POSITION ERROR
# ==========================================
try:
    ref_b1_x = np.load("ref_3body_b1_x.npy")
    ref_b1_y = np.load("ref_3body_b1_y.npy")
    ref_b2_x = np.load("ref_3body_b2_x.npy")
    ref_b2_y = np.load("ref_3body_b2_y.npy")
    ref_b3_x = np.load("ref_3body_b3_x.npy")
    ref_b3_y = np.load("ref_3body_b3_y.npy")
    ref_time = np.load("ref_3body_time.npy")

    max_pos_error = compute_max_position_error(
        dt,
        b1_x_positions,
        b1_y_positions,
        b2_x_positions,
        b2_y_positions,
        b3_x_positions,
        b3_y_positions,
        ref_b1_x,
        ref_b1_y,
        ref_b2_x,
        ref_b2_y,
        ref_b3_x,
        ref_b3_y,
        len(ref_time),
    )
    print(f"Maximum Position Error vs RK4 Reference: {max_pos_error:.6f} meters")
except FileNotFoundError:
    print(
        "Reference .npy files not found. Run the RK4 reference script first to enable position error comparison."
    )

print(f"Maximum Energy Error recorded: {np.max(energy_errors):.6f}%")
print(f"Final Energy Error: {energy_errors[-1]:.6f}%")

# ==========================================
# ANIMATION & PLOTTING
# ==========================================
mplstyle.use(["dark_background", "fast"])
fig, ax = plt.subplots()
ax.set_facecolor("black")
fig.patch.set_facecolor("black")

body, = ax.plot([], [], "o", markersize=4, color="cyan")
body2, = ax.plot([], [], "o", markersize=4, color="magenta")
body3, = ax.plot([], [], "o", markersize=4, color="yellow")

trail_b1, = ax.plot([], [], linewidth=0.5, color="cyan", alpha=0.6)
trail_b2, = ax.plot([], [], linewidth=0.5, color="magenta", alpha=0.6)
trail_b3, = ax.plot([], [], linewidth=0.5, color="yellow", alpha=0.6)

limit = (
    max(
        np.max(np.abs(b1_x_positions)),
        np.max(np.abs(b1_y_positions)),
        np.max(np.abs(b2_x_positions)),
        np.max(np.abs(b2_y_positions)),
        np.max(np.abs(b3_x_positions)),
        np.max(np.abs(b3_y_positions)),
    )
    * 1.1
)

ax.set_xlim(-limit, limit)
ax.set_ylim(-limit, limit)
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_title("Orbit - 3 Body System - RK4")
ax.set_aspect("equal")

frame_step = max(1, measurements // 1000)
trail_step = 100


def update(frame):
    i = frame * frame_step
    body.set_data([b1_x_positions[i]], [b1_y_positions[i]])
    trail_b1.set_data(b1_x_positions[:i:trail_step], b1_y_positions[:i:trail_step])

    body2.set_data([b2_x_positions[i]], [b2_y_positions[i]])
    trail_b2.set_data(b2_x_positions[:i:trail_step], b2_y_positions[:i:trail_step])

    body3.set_data([b3_x_positions[i]], [b3_y_positions[i]])
    trail_b3.set_data(b3_x_positions[:i:trail_step], b3_y_positions[:i:trail_step])

    return body, body2, body3, trail_b1, trail_b2, trail_b3


frames = measurements // frame_step
ani = animation.FuncAnimation(
    fig,
    update,
    frames=frames,
    interval=1,
    blit=False,
)

plt.tight_layout()
plt.show()

print(
    "Absolute percentage difference in mechanical energy between the first and last measurements: ",
    energy_errors[-1],
    "%",
)