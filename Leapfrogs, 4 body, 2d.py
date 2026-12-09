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
b4_mass = 1e20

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

# Body 4 initial position & velocity
b4_x_0 = 0.0
b4_y_0 = 1e5
b4_x_v_initial = 0.0
b4_y_v_initial = 0.0

# Integration step size and measurements
dt = 0.001
measurements = 50000000


@njit(fastmath=True)
def compute_total_energy_4body(
    b1x, b1y, b1vx, b1vy,
    b2x, b2y, b2vx, b2vy,
    b3x, b3y, b3vx, b3vy,
    b4x, b4y, b4vx, b4vy,
    G, m1, m2, m3, m4,
):
    r12 = np.sqrt((b2x - b1x) ** 2 + (b2y - b1y) ** 2)
    r13 = np.sqrt((b3x - b1x) ** 2 + (b3y - b1y) ** 2)
    r14 = np.sqrt((b4x - b1x) ** 2 + (b4y - b1y) ** 2)
    r23 = np.sqrt((b3x - b2x) ** 2 + (b3y - b2y) ** 2)
    r24 = np.sqrt((b4x - b2x) ** 2 + (b4y - b2y) ** 2)
    r34 = np.sqrt((b4x - b3x) ** 2 + (b4y - b3y) ** 2)

    kinetic = (
        0.5 * m1 * (b1vx ** 2 + b1vy ** 2)
        + 0.5 * m2 * (b2vx ** 2 + b2vy ** 2)
        + 0.5 * m3 * (b3vx ** 2 + b3vy ** 2)
        + 0.5 * m4 * (b4vx ** 2 + b4vy ** 2)
    )
    potential = -G * (
        (m1 * m2 / r12)
        + (m1 * m3 / r13)
        + (m1 * m4 / r14)
        + (m2 * m3 / r23)
        + (m2 * m4 / r24)
        + (m3 * m4 / r34)
    )
    return kinetic + potential


@njit(fastmath=True)
def compute_accelerations_4body(
    b1x, b1y,
    b2x, b2y,
    b3x, b3y,
    b4x, b4y,
    G, m1, m2, m3, m4,
):
    dx12 = b2x - b1x
    dy12 = b2y - b1y

    dx13 = b3x - b1x
    dy13 = b3y - b1y

    dx14 = b4x - b1x
    dy14 = b4y - b1y

    dx23 = b3x - b2x
    dy23 = b3y - b2y

    dx24 = b4x - b2x
    dy24 = b4y - b2y

    dx34 = b4x - b3x
    dy34 = b4y - b3y

    r12_3 = np.sqrt(dx12 ** 2 + dy12 ** 2) ** 3
    r13_3 = np.sqrt(dx13 ** 2 + dy13 ** 2) ** 3
    r14_3 = np.sqrt(dx14 ** 2 + dy14 ** 2) ** 3
    r23_3 = np.sqrt(dx23 ** 2 + dy23 ** 2) ** 3
    r24_3 = np.sqrt(dx24 ** 2 + dy24 ** 2) ** 3
    r34_3 = np.sqrt(dx34 ** 2 + dy34 ** 2) ** 3

    b1ax = G * (m2 * dx12 / r12_3 + m3 * dx13 / r13_3 + m4 * dx14 / r14_3)
    b1ay = G * (m2 * dy12 / r12_3 + m3 * dy13 / r13_3 + m4 * dy14 / r14_3)

    b2ax = G * (-m1 * dx12 / r12_3 + m3 * dx23 / r23_3 + m4 * dx24 / r24_3)
    b2ay = G * (-m1 * dy12 / r12_3 + m3 * dy23 / r23_3 + m4 * dy24 / r24_3)

    b3ax = G * (-m1 * dx13 / r13_3 - m2 * dx23 / r23_3 + m4 * dx34 / r34_3)
    b3ay = G * (-m1 * dy13 / r13_3 - m2 * dy23 / r23_3 + m4 * dy34 / r34_3)

    b4ax = G * (-m1 * dx14 / r14_3 - m2 * dx24 / r24_3 - m3 * dx34 / r34_3)
    b4ay = G * (-m1 * dy14 / r14_3 - m2 * dy24 / r24_3 - m3 * dy34 / r34_3)

    return b1ax, b1ay, b2ax, b2ay, b3ax, b3ay, b4ax, b4ay


@njit(fastmath=True)
def run_leapfrog_4body(
    measurements,
    dt,
    G,
    m1, m2, m3, m4,
    b1x, b1y, b1vx, b1vy,
    b2x, b2y, b2vx, b2vy,
    b3x, b3y, b3vx, b3vy,
    b4x, b4y, b4vx, b4vy,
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

    b4_x_pos = np.empty(measurements, dtype=np.float64)
    b4_y_pos = np.empty(measurements, dtype=np.float64)
    b4_x_vel = np.empty(measurements, dtype=np.float64)
    b4_y_vel = np.empty(measurements, dtype=np.float64)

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

    b4_x_pos[0] = b4x
    b4_y_pos[0] = b4y
    b4_x_vel[0] = b4vx
    b4_y_vel[0] = b4vy

    initial_energy = compute_total_energy_4body(
        b1x, b1y, b1vx, b1vy,
        b2x, b2y, b2vx, b2vy,
        b3x, b3y, b3vx, b3vy,
        b4x, b4y, b4vx, b4vy,
        G, m1, m2, m3, m4,
    )
    energy_errors[0] = 0.0

    half_dt = 0.5 * dt

    # Kick-Drift-Kick leapfrog: half-step velocity before first position drift
    b1ax, b1ay, b2ax, b2ay, b3ax, b3ay, b4ax, b4ay = compute_accelerations_4body(
        b1x, b1y, b2x, b2y, b3x, b3y, b4x, b4y, G, m1, m2, m3, m4
    )
    b1vx_half = b1vx + half_dt * b1ax
    b1vy_half = b1vy + half_dt * b1ay
    b2vx_half = b2vx + half_dt * b2ax
    b2vy_half = b2vy + half_dt * b2ay
    b3vx_half = b3vx + half_dt * b3ax
    b3vy_half = b3vy + half_dt * b3ay
    b4vx_half = b4vx + half_dt * b4ax
    b4vy_half = b4vy + half_dt * b4ay

    for i in range(measurements - 1):
        # Drift positions across full dt using half-step velocities
        b1x += b1vx_half * dt
        b1y += b1vy_half * dt
        b2x += b2vx_half * dt
        b2y += b2vy_half * dt
        b3x += b3vx_half * dt
        b3y += b3vy_half * dt
        b4x += b4vx_half * dt
        b4y += b4vy_half * dt

        # Accelerations at new positions
        b1ax, b1ay, b2ax, b2ay, b3ax, b3ay, b4ax, b4ay = compute_accelerations_4body(
            b1x, b1y, b2x, b2y, b3x, b3y, b4x, b4y, G, m1, m2, m3, m4
        )

        # Synchronize integer-step velocities for energy tracking and output
        b1vx = b1vx_half + half_dt * b1ax
        b1vy = b1vy_half + half_dt * b1ay
        b2vx = b2vx_half + half_dt * b2ax
        b2vy = b2vy_half + half_dt * b2ay
        b3vx = b3vx_half + half_dt * b3ax
        b3vy = b3vy_half + half_dt * b3ay
        b4vx = b4vx_half + half_dt * b4ax
        b4vy = b4vy_half + half_dt * b4ay

        # Advance half-step velocities to next half-step
        b1vx_half = b1vx + half_dt * b1ax
        b1vy_half = b1vy + half_dt * b1ay
        b2vx_half = b2vx + half_dt * b2ax
        b2vy_half = b2vy + half_dt * b2ay
        b3vx_half = b3vx + half_dt * b3ax
        b3vy_half = b3vy + half_dt * b3ay
        b4vx_half = b4vx + half_dt * b4ax
        b4vy_half = b4vy + half_dt * b4ay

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

        b4_x_pos[idx] = b4x
        b4_y_pos[idx] = b4y
        b4_x_vel[idx] = b4vx
        b4_y_vel[idx] = b4vy

        cur_energy = compute_total_energy_4body(
            b1x, b1y, b1vx, b1vy,
            b2x, b2y, b2vx, b2vy,
            b3x, b3y, b3vx, b3vy,
            b4x, b4y, b4vx, b4vy,
            G, m1, m2, m3, m4,
        )
        energy_errors[idx] = np.abs((cur_energy - initial_energy) / initial_energy) * 100.0

    return (
        b1_x_pos, b1_y_pos, b1_x_vel, b1_y_vel,
        b2_x_pos, b2_y_pos, b2_x_vel, b2_y_vel,
        b3_x_pos, b3_y_pos, b3_x_vel, b3_y_vel,
        b4_x_pos, b4_y_pos, b4_x_vel, b4_y_vel,
        energy_errors,
    )


@njit(fastmath=True)
def compute_max_position_error_4body(
    dt,
    b1_x_pos, b1_y_pos,
    b2_x_pos, b2_y_pos,
    b3_x_pos, b3_y_pos,
    b4_x_pos, b4_y_pos,
    ref_b1_x, ref_b1_y,
    ref_b2_x, ref_b2_y,
    ref_b3_x, ref_b3_y,
    ref_b4_x, ref_b4_y,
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
            err_b4 = np.sqrt(
                (b4_x_pos[idx] - ref_b4_x[ref_idx]) ** 2
                + (b4_y_pos[idx] - ref_b4_y[ref_idx]) ** 2
            )
            step_max = max(max(err_b1, err_b2), max(err_b3, err_b4))
            if step_max > max_pos_error:
                max_pos_error = step_max
    return max_pos_error


print("Running Leapfrog 4-body simulation with energy tracking (Numba fastmath)...")

(
    b1_x_positions, b1_y_positions, b1_x_velocities, b1_y_velocities,
    b2_x_positions, b2_y_positions, b2_x_velocities, b2_y_velocities,
    b3_x_positions, b3_y_positions, b3_x_velocities, b3_y_velocities,
    b4_x_positions, b4_y_positions, b4_x_velocities, b4_y_velocities,
    energy_errors,
) = run_leapfrog_4body(
    measurements,
    dt,
    G,
    b1_mass, b2_mass, b3_mass, b4_mass,
    b1_x_0, b1_y_0, b1_x_v_initial, b1_y_v_initial,
    b2_x_0, b2_y_0, b2_x_v_initial, b2_y_v_initial,
    b3_x_0, b3_y_0, b3_x_v_initial, b3_y_v_initial,
    b4_x_0, b4_y_0, b4_x_v_initial, b4_y_v_initial,
)

print("Simulation complete. Loading reference arrays for position error comparison...")

# ==========================================
# REFERENCE INTERPOLATION & POSITION ERROR
# ==========================================
try:
    ref_b1_x = np.load("ref_4body_b1_x.npy")
    ref_b1_y = np.load("ref_4body_b1_y.npy")
    ref_b2_x = np.load("ref_4body_b2_x.npy")
    ref_b2_y = np.load("ref_4body_b2_y.npy")
    ref_b3_x = np.load("ref_4body_b3_x.npy")
    ref_b3_y = np.load("ref_4body_b3_y.npy")
    ref_b4_x = np.load("ref_4body_b4_x.npy")
    ref_b4_y = np.load("ref_4body_b4_y.npy")
    ref_time = np.load("ref_4body_time.npy")

    max_pos_error = compute_max_position_error_4body(
        dt,
        b1_x_positions, b1_y_positions,
        b2_x_positions, b2_y_positions,
        b3_x_positions, b3_y_positions,
        b4_x_positions, b4_y_positions,
        ref_b1_x, ref_b1_y,
        ref_b2_x, ref_b2_y,
        ref_b3_x, ref_b3_y,
        ref_b4_x, ref_b4_y,
        len(ref_time),
    )
    print(f"Maximum Position Error vs RK4 Reference: {max_pos_error:.6f} meters")
except FileNotFoundError:
    print(
        "Reference .npy files not found. Run the 4-body RK4 reference script first to enable position error comparison."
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
body4, = ax.plot([], [], "o", markersize=4, color="lime")

trail_b1, = ax.plot([], [], linewidth=0.5, color="cyan", alpha=0.6)
trail_b2, = ax.plot([], [], linewidth=0.5, color="magenta", alpha=0.6)
trail_b3, = ax.plot([], [], linewidth=0.5, color="yellow", alpha=0.6)
trail_b4, = ax.plot([], [], linewidth=0.5, color="lime", alpha=0.6)

limit = (
    max(
        np.max(np.abs(b1_x_positions)),
        np.max(np.abs(b1_y_positions)),
        np.max(np.abs(b2_x_positions)),
        np.max(np.abs(b2_y_positions)),
        np.max(np.abs(b3_x_positions)),
        np.max(np.abs(b3_y_positions)),
        np.max(np.abs(b4_x_positions)),
        np.max(np.abs(b4_y_positions)),
    )
    * 1.1
)

ax.set_xlim(-limit, limit)
ax.set_ylim(-limit, limit)

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_title("Orbit - 4 Body System - Leapfrog")
ax.set_aspect("equal")

frame_step = max(1, measurements // 2000)
trail_step = 100


def update(frame):
    i = frame * frame_step
    body.set_data([b1_x_positions[i]], [b1_y_positions[i]])
    trail_b1.set_data(b1_x_positions[:i:trail_step], b1_y_positions[:i:trail_step])

    body2.set_data([b2_x_positions[i]], [b2_y_positions[i]])
    trail_b2.set_data(b2_x_positions[:i:trail_step], b2_y_positions[:i:trail_step])

    body3.set_data([b3_x_positions[i]], [b3_y_positions[i]])
    trail_b3.set_data(b3_x_positions[:i:trail_step], b3_y_positions[:i:trail_step])

    body4.set_data([b4_x_positions[i]], [b4_y_positions[i]])
    trail_b4.set_data(b4_x_positions[:i:trail_step], b4_y_positions[:i:trail_step])

    return body, body2, body3, body4, trail_b1, trail_b2, trail_b3, trail_b4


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