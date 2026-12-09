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
dt = 0.00001
measurements = 5000000000

# Save 1 snapshot every 0.01 s (1000 steps at dt=0.00001) -> 5,000,001 points (~440 MB total)
save_stride = max(1, int(round(0.01 / dt)))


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
def derivatives_3body(
    b1x, b1y, b1vx, b1vy,
    b2x, b2y, b2vx, b2vy,
    b3x, b3y, b3vx, b3vy,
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

    return (
        b1vx, b1vy, b2vx, b2vy, b3vx, b3vy,
        b1ax, b1ay, b2ax, b2ay, b3ax, b3ay,
    )


@njit(fastmath=True)
def rk4_step_3body(
    dt,
    b1x, b1y, b1vx, b1vy,
    b2x, b2y, b2vx, b2vy,
    b3x, b3y, b3vx, b3vy,
    G, m1, m2, m3,
):
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0

    (
        k1_b1x, k1_b1y, k1_b2x, k1_b2y, k1_b3x, k1_b3y,
        k1_b1vx, k1_b1vy, k1_b2vx, k1_b2vy, k1_b3vx, k1_b3vy,
    ) = derivatives_3body(
        b1x, b1y, b1vx, b1vy,
        b2x, b2y, b2vx, b2vy,
        b3x, b3y, b3vx, b3vy,
        G, m1, m2, m3,
    )

    (
        k2_b1x, k2_b1y, k2_b2x, k2_b2y, k2_b3x, k2_b3y,
        k2_b1vx, k2_b1vy, k2_b2vx, k2_b2vy, k2_b3vx, k2_b3vy,
    ) = derivatives_3body(
        b1x + half_dt * k1_b1x, b1y + half_dt * k1_b1y,
        b1vx + half_dt * k1_b1vx, b1vy + half_dt * k1_b1vy,
        b2x + half_dt * k1_b2x, b2y + half_dt * k1_b2y,
        b2vx + half_dt * k1_b2vx, b2vy + half_dt * k1_b2vy,
        b3x + half_dt * k1_b3x, b3y + half_dt * k1_b3y,
        b3vx + half_dt * k1_b3vx, b3vy + half_dt * k1_b3vy,
        G, m1, m2, m3,
    )

    (
        k3_b1x, k3_b1y, k3_b2x, k3_b2y, k3_b3x, k3_b3y,
        k3_b1vx, k3_b1vy, k3_b2vx, k3_b2vy, k3_b3vx, k3_b3vy,
    ) = derivatives_3body(
        b1x + half_dt * k2_b1x, b1y + half_dt * k2_b1y,
        b1vx + half_dt * k2_b1vx, b1vy + half_dt * k2_b1vy,
        b2x + half_dt * k2_b2x, b2y + half_dt * k2_b2y,
        b2vx + half_dt * k2_b2vx, b2vy + half_dt * k2_b2vy,
        b3x + half_dt * k2_b3x, b3y + half_dt * k2_b3y,
        b3vx + half_dt * k2_b3vx, b3vy + half_dt * k2_b3vy,
        G, m1, m2, m3,
    )

    (
        k4_b1x, k4_b1y, k4_b2x, k4_b2y, k4_b3x, k4_b3y,
        k4_b1vx, k4_b1vy, k4_b2vx, k4_b2vy, k4_b3vx, k4_b3vy,
    ) = derivatives_3body(
        b1x + dt * k3_b1x, b1y + dt * k3_b1y,
        b1vx + dt * k3_b1vx, b1vy + dt * k3_b1vy,
        b2x + dt * k3_b2x, b2y + dt * k3_b2y,
        b2vx + dt * k3_b2vx, b2vy + dt * k3_b2vy,
        b3x + dt * k3_b3x, b3y + dt * k3_b3y,
        b3vx + dt * k3_b3vx, b3vy + dt * k3_b3vy,
        G, m1, m2, m3,
    )

    b1x += sixth_dt * (k1_b1x + 2.0 * k2_b1x + 2.0 * k3_b1x + k4_b1x)
    b1y += sixth_dt * (k1_b1y + 2.0 * k2_b1y + 2.0 * k3_b1y + k4_b1y)
    b1vx += sixth_dt * (k1_b1vx + 2.0 * k2_b1vx + 2.0 * k3_b1vx + k4_b1vx)
    b1vy += sixth_dt * (k1_b1vy + 2.0 * k2_b1vy + 2.0 * k3_b1vy + k4_b1vy)

    b2x += sixth_dt * (k1_b2x + 2.0 * k2_b2x + 2.0 * k3_b2x + k4_b2x)
    b2y += sixth_dt * (k1_b2y + 2.0 * k2_b2y + 2.0 * k3_b2y + k4_b2y)
    b2vx += sixth_dt * (k1_b2vx + 2.0 * k2_b2vx + 2.0 * k3_b2vx + k4_b2vx)
    b2vy += sixth_dt * (k1_b2vy + 2.0 * k2_b2vy + 2.0 * k3_b2vy + k4_b2vy)

    b3x += sixth_dt * (k1_b3x + 2.0 * k2_b3x + 2.0 * k3_b3x + k4_b3x)
    b3y += sixth_dt * (k1_b3y + 2.0 * k2_b3y + 2.0 * k3_b3y + k4_b3y)
    b3vx += sixth_dt * (k1_b3vx + 2.0 * k2_b3vx + 2.0 * k3_b3vx + k4_b3vx)
    b3vy += sixth_dt * (k1_b3vy + 2.0 * k2_b3vy + 2.0 * k3_b3vy + k4_b3vy)

    return (
        b1x, b1y, b1vx, b1vy,
        b2x, b2y, b2vx, b2vy,
        b3x, b3y, b3vx, b3vy,
    )


@njit(fastmath=True)
def run_rk4_reference_3body(
    measurements,
    dt,
    save_stride,
    G,
    m1, m2, m3,
    b1x, b1y, b1vx, b1vy,
    b2x, b2y, b2vx, b2vy,
    b3x, b3y, b3vx, b3vy,
):
    n_saved = (measurements - 1) // save_stride + 1

    ref_t = np.empty(n_saved, dtype=np.float64)
    ref_b1_x = np.empty(n_saved, dtype=np.float64)
    ref_b1_y = np.empty(n_saved, dtype=np.float64)
    ref_b2_x = np.empty(n_saved, dtype=np.float64)
    ref_b2_y = np.empty(n_saved, dtype=np.float64)
    ref_b3_x = np.empty(n_saved, dtype=np.float64)
    ref_b3_y = np.empty(n_saved, dtype=np.float64)

    initial_energy = compute_total_energy_3body(
        b1x, b1y, b1vx, b1vy,
        b2x, b2y, b2vx, b2vy,
        b3x, b3y, b3vx, b3vy,
        G, m1, m2, m3,
    )
    max_energy_error = 0.0
    final_energy_error = 0.0

    ref_t[0] = 0.0
    ref_b1_x[0] = b1x
    ref_b1_y[0] = b1y
    ref_b2_x[0] = b2x
    ref_b2_y[0] = b2y
    ref_b3_x[0] = b3x
    ref_b3_y[0] = b3y

    save_idx = 1

    for step in range(1, measurements):
        (
            b1x, b1y, b1vx, b1vy,
            b2x, b2y, b2vx, b2vy,
            b3x, b3y, b3vx, b3vy,
        ) = rk4_step_3body(
            dt,
            b1x, b1y, b1vx, b1vy,
            b2x, b2y, b2vx, b2vy,
            b3x, b3y, b3vx, b3vy,
            G, m1, m2, m3,
        )

        cur_energy = compute_total_energy_3body(
            b1x, b1y, b1vx, b1vy,
            b2x, b2y, b2vx, b2vy,
            b3x, b3y, b3vx, b3vy,
            G, m1, m2, m3,
        )
        err = np.abs((cur_energy - initial_energy) / initial_energy) * 100.0
        if err > max_energy_error:
            max_energy_error = err
        final_energy_error = err

        if step % save_stride == 0 and save_idx < n_saved:
            ref_t[save_idx] = step * dt
            ref_b1_x[save_idx] = b1x
            ref_b1_y[save_idx] = b1y
            ref_b2_x[save_idx] = b2x
            ref_b2_y[save_idx] = b2y
            ref_b3_x[save_idx] = b3x
            ref_b3_y[save_idx] = b3y
            save_idx += 1

    return (
        ref_t,
        ref_b1_x, ref_b1_y,
        ref_b2_x, ref_b2_y,
        ref_b3_x, ref_b3_y,
        initial_energy,
        max_energy_error,
        final_energy_error,
    )


print(
    f"Running 3-body RK4 reference ({measurements:,} measurements, dt={dt}, "
    f"save_stride={save_stride})..."
)

(
    ref_time,
    b1_x_positions, b1_y_positions,
    b2_x_positions, b2_y_positions,
    b3_x_positions, b3_y_positions,
    initial_energy,
    max_energy_error,
    final_energy_error,
) = run_rk4_reference_3body(
    measurements,
    dt,
    save_stride,
    G,
    b1_mass, b2_mass, b3_mass,
    b1_x_0, b1_y_0, b1_x_v_initial, b1_y_v_initial,
    b2_x_0, b2_y_0, b2_x_v_initial, b2_y_v_initial,
    b3_x_0, b3_y_0, b3_x_v_initial, b3_y_v_initial,
)

np.save("ref_3body_time.npy", ref_time)
np.save("ref_3body_b1_x.npy", b1_x_positions)
np.save("ref_3body_b1_y.npy", b1_y_positions)
np.save("ref_3body_b2_x.npy", b2_x_positions)
np.save("ref_3body_b2_y.npy", b2_y_positions)
np.save("ref_3body_b3_x.npy", b3_x_positions)
np.save("ref_3body_b3_y.npy", b3_y_positions)
print("Saved ref_3body_*.npy reference files.")

print(f"Initial mechanical energy E0: {initial_energy:.6e} J")
print(f"Maximum energy error across all steps: {max_energy_error:.12e}%")
print(
    "Absolute percentage difference in mechanical energy between the first and last measurements: ",
    final_energy_error,
    "%",
)

# ==========================================
# ANIMATION & PLOTTING (from saved snapshots)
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
ax.set_title("Orbit - Periodic 3 Body RK4 Reference")
ax.set_aspect("equal")

n_saved = len(b1_x_positions)
frame_step = max(1, n_saved // 2000)
trail_step = max(1, n_saved // 5000)


def update(frame):
    i = min(frame * frame_step, n_saved - 1)
    body.set_data([b1_x_positions[i]], [b1_y_positions[i]])
    trail_b1.set_data(b1_x_positions[:i:trail_step], b1_y_positions[:i:trail_step])

    body2.set_data([b2_x_positions[i]], [b2_y_positions[i]])
    trail_b2.set_data(b2_x_positions[:i:trail_step], b2_y_positions[:i:trail_step])

    body3.set_data([b3_x_positions[i]], [b3_y_positions[i]])
    trail_b3.set_data(b3_x_positions[:i:trail_step], b3_y_positions[:i:trail_step])

    return body, body2, body3, trail_b1, trail_b2, trail_b3


frames = max(1, n_saved // frame_step)
ani = animation.FuncAnimation(
    fig,
    update,
    frames=frames,
    interval=1,
    blit=False,
)

plt.tight_layout()
plt.show()
