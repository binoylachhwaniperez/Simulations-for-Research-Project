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
b1_x_0 = 9.7000436e5
b1_y_0 = -2.4308753e5
b1_x_v_initial = 38.074887
b1_y_v_initial = 35.311339

# Body 2 initial position & velocity
b2_x_0 = -9.7000436e5
b2_y_0 = 2.4308753e5
b2_x_v_initial = 38.074887
b2_y_v_initial = 35.311339

# Body 3 initial position & velocity
b3_x_0 = 0.0
b3_y_0 = 0.0
b3_x_v_initial = -76.149773
b3_y_v_initial = -70.622678

# Integration step size and measurements (50,000 s duration)
dt = 0.001
measurements = 50000000


@njit(fastmath=True)
def compute_total_energy_3body(
    b1x, b1y, b1vx, b1vy,
    b2x, b2y, b2vx, b2vy,
    b3x, b3y, b3vx, b3vy,
    G, m1, m2, m3,
):
    r12 = np.sqrt((b2x - b1x) ** 2 + (b2y - b1y) ** 2)
    r13 = np.sqrt((b3x - b1x) ** 2 + (b3y - b1y) ** 2)
    r23 = np.sqrt((b3x - b2x) ** 2 + (b3y - b2y) ** 2)

    kinetic = (
        0.5 * m1 * (b1vx ** 2 + b1vy ** 2)
        + 0.5 * m2 * (b2vx ** 2 + b2vy ** 2)
        + 0.5 * m3 * (b3vx ** 2 + b3vy ** 2)
    )
    potential = -G * (
        (m1 * m2 / r12)
        + (m1 * m3 / r13)
        + (m2 * m3 / r23)
    )
    return kinetic + potential


@njit(fastmath=True)
def compute_accelerations_3body(
    b1x, b1y,
    b2x, b2y,
    b3x, b3y,
    G, m1, m2, m3,
):
    dx12 = b2x - b1x
    dy12 = b2y - b1y

    dx13 = b3x - b1x
    dy13 = b3y - b1y

    dx23 = b3x - b2x
    dy23 = b3y - b2y

    r12_3 = np.sqrt(dx12 ** 2 + dy12 ** 2) ** 3
    r13_3 = np.sqrt(dx13 ** 2 + dy13 ** 2) ** 3
    r23_3 = np.sqrt(dx23 ** 2 + dy23 ** 2) ** 3

    b1ax = G * (m2 * dx12 / r12_3 + m3 * dx13 / r13_3)
    b1ay = G * (m2 * dy12 / r12_3 + m3 * dy13 / r13_3)

    b2ax = G * (-m1 * dx12 / r12_3 + m3 * dx23 / r23_3)
    b2ay = G * (-m1 * dy12 / r12_3 + m3 * dy23 / r23_3)

    b3ax = G * (-m1 * dx13 / r13_3 - m2 * dx23 / r23_3)
    b3ay = G * (-m1 * dy13 / r13_3 - m2 * dy23 / r23_3)

    return b1ax, b1ay, b2ax, b2ay, b3ax, b3ay


@njit(fastmath=True)
def run_leapfrog_3body(
    measurements,
    dt,
    G,
    m1, m2, m3,
    b1x, b1y, b1vx, b1vy,
    b2x, b2y, b2vx, b2vy,
    b3x, b3y, b3vx, b3vy,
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

    b1_x_pos[0] = b1x
    b1_y_pos[0] = b1y
    b1_x_vel[0] = b1vx
    b1_y_vel[0] = b1vy

    b2_x_pos[0] = b2x
    b2_y_pos[0] = b2y
    b2_x_vel[0] = b2vx
    b2_y_vel[0] = b2vy

    b3_x_pos[0] = b3x
    b3_y_pos[0] = b3y
    b3_x_vel[0] = b3vx
    b3_y_vel[0] = b3vy

    initial_energy = compute_total_energy_3body(
        b1x, b1y, b1vx, b1vy,
        b2x, b2y, b2vx, b2vy,
        b3x, b3y, b3vx, b3vy,
        G, m1, m2, m3,
    )
    energy_errors[0] = 0.0

    b1ax, b1ay, b2ax, b2ay, b3ax, b3ay = compute_accelerations_3body(
        b1x, b1y,
        b2x, b2y,
        b3x, b3y,
        G, m1, m2, m3,
    )

    half_dt = 0.5 * dt
    b1vx_half = b1vx + b1ax * half_dt
    b1vy_half = b1vy + b1ay * half_dt
    b2vx_half = b2vx + b2ax * half_dt
    b2vy_half = b2vy + b2ay * half_dt
    b3vx_half = b3vx + b3ax * half_dt
    b3vy_half = b3vy + b3ay * half_dt

    for i in range(measurements - 1):
        b1x += b1vx_half * dt
        b1y += b1vy_half * dt
        b2x += b2vx_half * dt
        b2y += b2vy_half * dt
        b3x += b3vx_half * dt
        b3y += b3vy_half * dt

        b1ax, b1ay, b2ax, b2ay, b3ax, b3ay = compute_accelerations_3body(
            b1x, b1y,
            b2x, b2y,
            b3x, b3y,
            G, m1, m2, m3,
        )

        b1vx = b1vx_half + b1ax * half_dt
        b1vy = b1vy_half + b1ay * half_dt
        b2vx = b2vx_half + b2ax * half_dt
        b2vy = b2vy_half + b2ay * half_dt
        b3vx = b3vx_half + b3ax * half_dt
        b3vy = b3vy_half + b3ay * half_dt

        b1vx_half = b1vx + b1ax * half_dt
        b1vy_half = b1vy + b1ay * half_dt
        b2vx_half = b2vx + b2ax * half_dt
        b2vy_half = b2vy + b2ay * half_dt
        b3vx_half = b3vx + b3ax * half_dt
        b3vy_half = b3vy + b3ay * half_dt

        idx = i + 1
        b1_x_pos[idx] = b1x
        b1_y_pos[idx] = b1y
        b1_x_vel[idx] = b1vx
        b1_y_vel[idx] = b1vy

        b2_x_pos[idx] = b2x
        b2_y_pos[idx] = b2y
        b2_x_vel[idx] = b2vx
        b2_y_vel[idx] = b2vy

        b3_x_pos[idx] = b3x
        b3_y_pos[idx] = b3y
        b3_x_vel[idx] = b3vx
        b3_y_vel[idx] = b3vy

        cur_energy = compute_total_energy_3body(
            b1x, b1y, b1vx, b1vy,
            b2x, b2y, b2vx, b2vy,
            b3x, b3y, b3vx, b3vy,
            G, m1, m2, m3,
        )
        energy_errors[idx] = np.abs((cur_energy - initial_energy) / initial_energy) * 100.0

    return (
        b1_x_pos, b1_y_pos, b1_x_vel, b1_y_vel,
        b2_x_pos, b2_y_pos, b2_x_vel, b2_y_vel,
        b3_x_pos, b3_y_pos, b3_x_vel, b3_y_vel,
        energy_errors,
    )


@njit(fastmath=True)
def compute_max_position_error_3body(
    dt,
    b1_x_pos, b1_y_pos,
    b2_x_pos, b2_y_pos,
    b3_x_pos, b3_y_pos,
    ref_b1_x, ref_b1_y,
    ref_b2_x, ref_b2_y,
    ref_b3_x, ref_b3_y,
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
            step_max = max(max(err_b1, err_b2), err_b3)
            if step_max > max_pos_error:
                max_pos_error = step_max
    return max_pos_error


print("Running Leapfrog 3-body simulation with energy tracking (Numba fastmath)...")

(
    b1_x_positions, b1_y_positions, b1_x_velocities, b1_y_velocities,
    b2_x_positions, b2_y_positions, b2_x_velocities, b2_y_velocities,
    b3_x_positions, b3_y_positions, b3_x_velocities, b3_y_velocities,
    energy_errors,
) = run_leapfrog_3body(
    measurements,
    dt,
    G,
    b1_mass, b2_mass, b3_mass,
    b1_x_0, b1_y_0, b1_x_v_initial, b1_y_v_initial,
    b2_x_0, b2_y_0, b2_x_v_initial, b2_y_v_initial,
    b3_x_0, b3_y_0, b3_x_v_initial, b3_y_v_initial,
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

    max_pos_error = compute_max_position_error_3body(
        dt,
        b1_x_positions, b1_y_positions,
        b2_x_positions, b2_y_positions,
        b3_x_positions, b3_y_positions,
        ref_b1_x, ref_b1_y,
        ref_b2_x, ref_b2_y,
        ref_b3_x, ref_b3_y,
        len(ref_time),
    )
    print(f"Maximum Position Error vs RK4 Reference: {max_pos_error:.6f} meters")
except FileNotFoundError:
    print(
        "Reference .npy files not found. Run the 3-body RK4 reference script first to enable position error comparison."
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
ax.set_title("Orbit - 3 Body System - Leapfrog")
ax.set_aspect("equal")

frame_step = max(1, measurements // 2000)
trail_step = 500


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
