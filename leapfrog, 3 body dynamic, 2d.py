"""
from matplotlib import animation
import matplotlib.pyplot as plt
import matplotlib.style as mplstyle
import numpy as np

# Lists for body 1
b1_x_positions = []
b1_y_positions = []
b1_x_velocities = []
b1_y_velocities = []

# Lists for body 2
b2_x_positions = []
b2_y_positions = []
b2_x_velocities = []
b2_y_velocities = []

# Lists for body 3
b3_x_positions = []
b3_y_positions = []
b3_x_velocities = []
b3_y_velocities = []

# Energy error tracking list
energy_errors = []

# Constants
G = 6.67430e-11

# Masses
b1_mass = 1e20
b2_mass = 1e20
b3_mass = 1e20

# Body 1 initial position
b1_x_0 = -1.5e5
b1_y_0 = -5e4

# Body 2 initial position
b2_x_0 = 1.5e5
b2_y_0 = 5e4

# Body 3 initial position
b3_x_0 = 0
b3_y_0 = -1e5

# Body 1 initial velocity
b1_x_v_initial = 20
b1_y_v_initial = -65

# Body 2 initial velocity
b2_x_v_initial = -20
b2_y_v_initial = 65

# Body 3 initial velocity
b3_x_v_initial = 0
b3_y_v_initial = 0

# Integration step size and measurements
dt = 0.001
measurements = 50000000

# List of measurements for plotting
time_points = [i * dt for i in range(measurements)]

# Restablishing initial values for body 1
b1x = b1_x_0
b1y = b1_y_0
b1vx = b1_x_v_initial
b1vy = b1_y_v_initial

# Restablishing initial values for body 2
b2x = b2_x_0
b2y = b2_y_0
b2vx = b2_x_v_initial
b2vy = b2_y_v_initial

# Restablishing initial values for body 3
b3x = b3_x_0
b3y = b3_y_0
b3vx = b3_x_v_initial
b3vy = b3_y_v_initial

# Store initial values
b1_x_positions.append(b1x)
b1_y_positions.append(b1y)
b1_x_velocities.append(b1vx)
b1_y_velocities.append(b1vy)

b2_x_positions.append(b2x)
b2_y_positions.append(b2y)
b2_x_velocities.append(b2vx)
b2_y_velocities.append(b2vy)

b3_x_positions.append(b3x)
b3_y_positions.append(b3y)
b3_x_velocities.append(b3vx)
b3_y_velocities.append(b3vy)

# Calculate initial total mechanical energy (3 unique pairs: 1-2, 2-3, 3-1)
r12_init = np.sqrt((b2x - b1x)**2 + (b2y - b1y)**2)
r23_init = np.sqrt((b3x - b2x)**2 + (b3y - b2y)**2)
r31_init = np.sqrt((b1x - b3x)**2 + (b1y - b3y)**2)

initial_kinetic = (
    0.5 * b1_mass * (b1vx**2 + b1vy**2) +
    0.5 * b2_mass * (b2vx**2 + b2vy**2) +
    0.5 * b3_mass * (b3vx**2 + b3vy**2)
)
initial_potential = -G * (
    (b1_mass * b2_mass / r12_init) +
    (b2_mass * b3_mass / r23_init) +
    (b3_mass * b1_mass / r31_init)
)
initial_mechanical_energy = initial_kinetic + initial_potential
energy_errors.append(0.0)

# Calculate initial gravitational accelerations
dx = b2x - b1x
dy = b2y - b1y
dx1 = b3x - b1x
dy1 = b3y - b1y
dx2 = b3x - b2x
dy2 = b3y - b2y

r = np.sqrt(dx**2 + dy**2)
r1 = np.sqrt(dx1**2 + dy1**2)
r2 = np.sqrt(dx2**2 + dy2**2)

b1ax = (G * b2_mass * dx / r**3) + (G * b3_mass * dx1 / r1**3)
b1ay = (G * b2_mass * dy / r**3) + (G * b3_mass * dy1 / r1**3)

b2ax = (G * b1_mass * -dx / r**3) + (G * b3_mass * dx2 / r2**3)
b2ay = (G * b1_mass * -dy / r**3) + (G * b3_mass * dy2 / r2**3)

b3ax = (G * b1_mass * -dx1 / r1**3) + (G * b2_mass * -dx2 / r2**3)
b3ay = (G * b1_mass * -dy1 / r1**3) + (G * b2_mass * -dy2 / r2**3)

# Initialize velocities at half-time steps
b1vx += b1ax * dt / 2
b1vy += b1ay * dt / 2
b2vx += b2ax * dt / 2
b2vy += b2ay * dt / 2
b3vx += b3ax * dt / 2
b3vy += b3ay * dt / 2

print("Running Leapfrog 3-body simulation with energy tracking...")

# Updating and storing values using leapfrog integration method
for i in range(measurements - 1):

    # Update positions using half-step velocity
    b1x += b1vx * dt
    b1y += b1vy * dt
    b2x += b2vx * dt
    b2y += b2vy * dt
    b3x += b3vx * dt
    b3y += b3vy * dt

    # Distance vectors
    dx = b2x - b1x
    dy = b2y - b1y
    dx1 = b3x - b1x
    dy1 = b3y - b1y
    dx2 = b3x - b2x
    dy2 = b3y - b2y

    # Distance moduli
    r = np.sqrt(dx**2 + dy**2)
    r1 = np.sqrt(dx1**2 + dy1**2)
    r2 = np.sqrt(dx2**2 + dy2**2)

    # Gravitational accelerations
    b1ax = (G * b2_mass * dx / r**3) + (G * b3_mass * dx1 / r1**3)
    b1ay = (G * b2_mass * dy / r**3) + (G * b3_mass * dy1 / r1**3)

    b2ax = (G * b1_mass * -dx / r**3) + (G * b3_mass * dx2 / r2**3)
    b2ay = (G * b1_mass * -dy / r**3) + (G * b3_mass * dy2 / r2**3)

    b3ax = (G * b1_mass * -dx1 / r1**3) + (G * b2_mass * -dx2 / r2**3)
    b3ay = (G * b1_mass * -dy1 / r1**3) + (G * b2_mass * -dy2 / r2**3)

    # Update velocities by one full timestep
    b1vx += b1ax * dt
    b1vy += b1ay * dt
    b2vx += b2ax * dt
    b2vy += b2ay * dt
    b3vx += b3ax * dt
    b3vy += b3ay * dt

    # Store positions
    b1_x_positions.append(b1x)
    b1_y_positions.append(b1y)
    b2_x_positions.append(b2x)
    b2_y_positions.append(b2y)
    b3_x_positions.append(b3x)
    b3_y_positions.append(b3y)

    # Synchronized whole-step velocities for energy calculation
    v1x_sync = b1vx - b1ax * dt / 2
    v1y_sync = b1vy - b1ay * dt / 2
    v2x_sync = b2vx - b2ax * dt / 2
    v2y_sync = b2vy - b2ay * dt / 2
    v3x_sync = b3vx - b3ax * dt / 2
    v3y_sync = b3vy - b3ay * dt / 2

    b1_x_velocities.append(v1x_sync)
    b1_y_velocities.append(v1y_sync)
    b2_x_velocities.append(v2x_sync)
    b2_y_velocities.append(v2y_sync)
    b3_x_velocities.append(v3x_sync)
    b3_y_velocities.append(v3y_sync)

    # Calculate current energy error at this step
    r12 = np.sqrt((b2x - b1x)**2 + (b2y - b1y)**2)
    r23 = np.sqrt((b3x - b2x)**2 + (b3y - b2y)**2)
    r31 = np.sqrt((b1x - b3x)**2 + (b1y - b3y)**2)

    cur_kinetic = (
        0.5 * b1_mass * (v1x_sync**2 + v1y_sync**2) +
        0.5 * b2_mass * (v2x_sync**2 + v2y_sync**2) +
        0.5 * b3_mass * (v3x_sync**2 + v3y_sync**2)
    )
    cur_potential = -G * (
        (b1_mass * b2_mass / r12) +
        (b2_mass * b3_mass / r23) +
        (b3_mass * b1_mass / r31)
    )
    cur_total_energy = cur_kinetic + cur_potential
    pct_error = abs((cur_total_energy - initial_mechanical_energy) / initial_mechanical_energy) * 100
    energy_errors.append(pct_error)

print("Simulation complete. Loading reference arrays for position error comparison...")

# ==========================================
# REFERENCE INTERPOLATION & POSITION ERROR
# ==========================================
try:
    ref_b1_x = np.load('ref_3body_b1_x.npy')
    ref_b1_y = np.load('ref_3body_b1_y.npy')
    ref_b2_x = np.load('ref_3body_b2_x.npy')
    ref_b2_y = np.load('ref_3body_b2_y.npy')
    ref_b3_x = np.load('ref_3body_b3_x.npy')
    ref_b3_y = np.load('ref_3body_b3_y.npy')
    ref_time = np.load('ref_3body_time.npy')

    lf_times = np.array(time_points)
    max_pos_error = 0.0
    for idx, t in enumerate(lf_times):
        ref_idx = int(round(t / 0.01))
        if ref_idx < len(ref_time):
            err_b1 = np.sqrt((b1_x_positions[idx] - ref_b1_x[ref_idx])**2 + (b1_y_positions[idx] - ref_b1_y[ref_idx])**2)
            err_b2 = np.sqrt((b2_x_positions[idx] - ref_b2_x[ref_idx])**2 + (b2_y_positions[idx] - ref_b2_y[ref_idx])**2)
            err_b3 = np.sqrt((b3_x_positions[idx] - ref_b3_x[ref_idx])**2 + (b3_y_positions[idx] - ref_b3_y[ref_idx])**2)
            step_max = max(err_b1, err_b2, err_b3)
            if step_max > max_pos_error:
                max_pos_error = step_max

    print(f"Maximum Position Error vs RK4 Reference: {max_pos_error:.6f} meters")
except FileNotFoundError:
    print("Reference .npy files not found. Run the RK4 reference script first to enable position error comparison.")

print(f"Maximum Energy Error recorded: {max(energy_errors):.6f}%")
print(f"Final Energy Error: {energy_errors[-1]:.6f}%")

# ==========================================
# ANIMATION & PLOTTING
# ==========================================
mplstyle.use(['dark_background', 'fast'])
fig, ax = plt.subplots()
ax.set_facecolor("black")
fig.patch.set_facecolor("black")

body, = ax.plot([], [], "o", markersize=4, color='cyan')
body2, = ax.plot([], [], "o", markersize=4, color='magenta')
body3, = ax.plot([], [], "o", markersize=4, color='yellow')

trail_b1, = ax.plot([], [], linewidth=0.5, color='cyan', alpha=0.6)
trail_b2, = ax.plot([], [], linewidth=0.5, color='magenta', alpha=0.6)
trail_b3, = ax.plot([], [], linewidth=0.5, color='yellow', alpha=0.6)

limit = max(
    max(abs(np.array(b1_x_positions))),
    max(abs(np.array(b1_y_positions))),
    max(abs(np.array(b2_x_positions))),
    max(abs(np.array(b2_y_positions))),
    max(abs(np.array(b3_x_positions))),
    max(abs(np.array(b3_y_positions)))
) * 1.1

ax.set_xlim(-limit, limit)
ax.set_ylim(-limit, limit)
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_title("Orbit - 3 Body System - Leapfrog")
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
    blit=False
)

plt.tight_layout()
plt.show()

print(
    "Absolute percentage difference in mechanical energy between the first and last measurements: ",
    energy_errors[-1],
    "%"
)
"""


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
def run_leapfrog(
    measurements,
    dt,
    G,
    m1,
    m2,
    m3,
    b1x,
    b1y,
    b1vx,
    b1vy,
    b2x,
    b2y,
    b2vx,
    b2vy,
    b3x,
    b3y,
    b3vx,
    b3vy,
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

    # Store initial values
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

    # Calculate initial total mechanical energy (3 unique pairs: 1-2, 2-3, 3-1)
    r12_init = np.sqrt((b2x - b1x) ** 2 + (b2y - b1y) ** 2)
    r23_init = np.sqrt((b3x - b2x) ** 2 + (b3y - b2y) ** 2)
    r31_init = np.sqrt((b1x - b3x) ** 2 + (b1y - b3y) ** 2)

    initial_kinetic = (
        0.5 * m1 * (b1vx ** 2 + b1vy ** 2)
        + 0.5 * m2 * (b2vx ** 2 + b2vy ** 2)
        + 0.5 * m3 * (b3vx ** 2 + b3vy ** 2)
    )
    initial_potential = -G * (
        (m1 * m2 / r12_init)
        + (m2 * m3 / r23_init)
        + (m3 * m1 / r31_init)
    )
    initial_mechanical_energy = initial_kinetic + initial_potential
    energy_errors[0] = 0.0

    # Calculate initial gravitational accelerations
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

    b1ax = (G * m2 * dx / r3) + (G * m3 * dx1 / r1_3)
    b1ay = (G * m2 * dy / r3) + (G * m3 * dy1 / r1_3)

    b2ax = (G * m1 * -dx / r3) + (G * m3 * dx2 / r2_3)
    b2ay = (G * m1 * -dy / r3) + (G * m3 * dy2 / r2_3)

    b3ax = (G * m1 * -dx1 / r1_3) + (G * m2 * -dx2 / r2_3)
    b3ay = (G * m1 * -dy1 / r1_3) + (G * m2 * -dy2 / r2_3)

    # Initialize velocities at half-time steps
    half_dt = 0.5 * dt
    b1vx += b1ax * half_dt
    b1vy += b1ay * half_dt
    b2vx += b2ax * half_dt
    b2vy += b2ay * half_dt
    b3vx += b3ax * half_dt
    b3vy += b3ay * half_dt

    for i in range(measurements - 1):
        # Update positions using half-step velocity
        b1x += b1vx * dt
        b1y += b1vy * dt
        b2x += b2vx * dt
        b2y += b2vy * dt
        b3x += b3vx * dt
        b3y += b3vy * dt

        # Distance vectors
        dx = b2x - b1x
        dy = b2y - b1y
        dx1 = b3x - b1x
        dy1 = b3y - b1y
        dx2 = b3x - b2x
        dy2 = b3y - b2y

        # Distance moduli
        r = np.sqrt(dx ** 2 + dy ** 2)
        r1 = np.sqrt(dx1 ** 2 + dy1 ** 2)
        r2 = np.sqrt(dx2 ** 2 + dy2 ** 2)

        r3 = r ** 3
        r1_3 = r1 ** 3
        r2_3 = r2 ** 3

        # Gravitational accelerations
        b1ax = (G * m2 * dx / r3) + (G * m3 * dx1 / r1_3)
        b1ay = (G * m2 * dy / r3) + (G * m3 * dy1 / r1_3)

        b2ax = (G * m1 * -dx / r3) + (G * m3 * dx2 / r2_3)
        b2ay = (G * m1 * -dy / r3) + (G * m3 * dy2 / r2_3)

        b3ax = (G * m1 * -dx1 / r1_3) + (G * m2 * -dx2 / r2_3)
        b3ay = (G * m1 * -dy1 / r1_3) + (G * m2 * -dy2 / r2_3)

        # Update velocities by one full timestep
        b1vx += b1ax * dt
        b1vy += b1ay * dt
        b2vx += b2ax * dt
        b2vy += b2ay * dt
        b3vx += b3ax * dt
        b3vy += b3ay * dt

        # Store positions
        idx = i + 1
        b1_x_pos[idx] = b1x
        b1_y_pos[idx] = b1y
        b2_x_pos[idx] = b2x
        b2_y_pos[idx] = b2y
        b3_x_pos[idx] = b3x
        b3_y_pos[idx] = b3y

        # Synchronized whole-step velocities for energy calculation
        v1x_sync = b1vx - b1ax * half_dt
        v1y_sync = b1vy - b1ay * half_dt
        v2x_sync = b2vx - b2ax * half_dt
        v2y_sync = b2vy - b2ay * half_dt
        v3x_sync = b3vx - b3ax * half_dt
        v3y_sync = b3vy - b3ay * half_dt

        b1_x_vel[idx] = v1x_sync
        b1_y_vel[idx] = v1y_sync
        b2_x_vel[idx] = v2x_sync
        b2_y_vel[idx] = v2y_sync
        b3_x_vel[idx] = v3x_sync
        b3_y_vel[idx] = v3y_sync

        # Calculate current energy error at this step
        r12 = np.sqrt((b2x - b1x) ** 2 + (b2y - b1y) ** 2)
        r23 = np.sqrt((b3x - b2x) ** 2 + (b3y - b2y) ** 2)
        r31 = np.sqrt((b1x - b3x) ** 2 + (b1y - b3y) ** 2)

        cur_kinetic = (
            0.5 * m1 * (v1x_sync ** 2 + v1y_sync ** 2)
            + 0.5 * m2 * (v2x_sync ** 2 + v2y_sync ** 2)
            + 0.5 * m3 * (v3x_sync ** 2 + v3y_sync ** 2)
        )
        cur_potential = -G * (
            (m1 * m2 / r12)
            + (m2 * m3 / r23)
            + (m3 * m1 / r31)
        )
        cur_total_energy = cur_kinetic + cur_potential
        energy_errors[idx] = (
            np.abs((cur_total_energy - initial_mechanical_energy) / initial_mechanical_energy)
            * 100.0
        )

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


print("Running Leapfrog 3-body simulation with energy tracking (Numba fastmath)...")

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
) = run_leapfrog(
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
ax.set_title("Orbit - 3 Body System - Leapfrog")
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