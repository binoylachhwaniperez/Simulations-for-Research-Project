from matplotlib import animation
import matplotlib.pyplot as plt
import matplotlib.style as mplstyle
import numpy as np

#lists and whatnot, body 1
b1_x_positions = []
b1_y_positions = []
b1_x_velocities = []
b1_y_velocities = []

#lists and whatnot, body 2
b2_x_positions = []
b2_y_positions = []
b2_x_velocities = []
b2_y_velocities = []

#constants
G = 6.67430e-11

#masses
b1_mass = 1e20
b2_mass = 1e20

# body 1 initial position
b1_x_0 = -1.5e5
b1_y_0 = -5e4

# body 2 initial position
b2_x_0 = 1.5e5
b2_y_0 = 5e4

#body 1 initial velocity
b1_x_v_initial = 20
b1_y_v_initial = -65

# body 2 initial velocity
b2_x_v_initial = -20
b2_y_v_initial = 65

#integration step size and measurements 
dt = 0.01
measurements = 5000000

#restablishing initial values for body 1
b1x = b1_x_0
b1y = b1_y_0
b1vx = b1_x_v_initial
b1vy = b1_y_v_initial

#restablishing initial values for body 2
b2x = b2_x_0
b2y = b2_y_0
b2vx = b2_x_v_initial
b2vy = b2_y_v_initial

# Initial energy calculation using single mutual potential energy
initial_r = np.sqrt((b1x - b2x)**2 + (b1y - b2y)**2)
initial_kinetic = 0.5 * b1_mass * (b1vx**2 + b1vy**2) + 0.5 * b2_mass * (b2vx**2 + b2vy**2)
initial_potential = -G * b1_mass * b2_mass / initial_r
initial_total_energy = initial_kinetic + initial_potential

energy_deviations = []

# Initial acceleration for Leapfrog kick-half-step
dx = b2x - b1x
dy = b2y - b1y
r = np.sqrt(dx**2 + dy**2)

b1ax = G * b2_mass * dx / r**3
b1ay = G * b2_mass * dy / r**3
b2ax = G * b1_mass * -dx / r**3
b2ay = G * b1_mass * -dy / r**3

# Velocity at half-step
b1_vx_half = b1vx + b1ax * (dt / 2)
b1_vy_half = b1vy + b1ay * (dt / 2)
b2_vx_half = b2vx + b2ax * (dt / 2)
b2_vy_half = b2vy + b2ay * (dt / 2)

# updating and storing values using leapfrog integration method
for i in range(measurements):
    # Update position using half-step velocity
    b1x += b1_vx_half * dt
    b1y += b1_vy_half * dt
    b2x += b2_vx_half * dt
    b2y += b2_vy_half * dt

    # Update acceleration based on new position
    dx = b2x - b1x
    dy = b2y - b1y
    r = np.sqrt(dx**2 + dy**2)

    b1ax = G * b2_mass * dx / r**3
    b1ay = G * b2_mass * dy / r**3
    b2ax = G * b1_mass * -dx / r**3
    b2ay = G * b1_mass * -dy / r**3

    # Update velocity to full step for energy calculation & storage
    b1vx = b1_vx_half + b1ax * (dt / 2)
    b1vy = b1_vy_half + b1ay * (dt / 2)
    b2vx = b2_vx_half + b2ax * (dt / 2)
    b2vy = b2_vy_half + b2ay * (dt / 2)

    # Calculate current energy deviation at every dt
    cur_kinetic = 0.5 * b1_mass * (b1vx**2 + b1vy**2) + 0.5 * b2_mass * (b2vx**2 + b2vy**2)
    cur_potential = -G * b1_mass * b2_mass / r
    cur_total_energy = cur_kinetic + cur_potential
    
    pct_error = abs((cur_total_energy - initial_total_energy) / initial_total_energy) * 100
    energy_deviations.append(pct_error)

    # Store values
    b1_x_positions.append(b1x)
    b1_y_positions.append(b1y)
    b1_x_velocities.append(b1vx)
    b1_y_velocities.append(b1vy)

    b2_x_positions.append(b2x)
    b2_y_positions.append(b2y)
    b2_x_velocities.append(b2vx)
    b2_y_velocities.append(b2vy)

    # Advance half-step velocity for the next iteration
    b1_vx_half += b1ax * dt
    b1_vy_half += b1ay * dt
    b2_vx_half += b2ax * dt
    b2_vy_half += b2ay * dt

print("Maximum energy error during entire Leapfrog run: {:.10f}%".format(max(energy_deviations)))

# ==========================================
# POSITION ERROR INTERPOLATION AGAINST REFERENCE
# ==========================================
try:
    ref_time = np.load('ref_time_points.npy')
    ref_b1_x = np.load('ref_b1_x_positions.npy')
    ref_b1_y = np.load('ref_b1_y_positions.npy')
    ref_b2_x = np.load('ref_b2_x_positions.npy')
    ref_b2_y = np.load('ref_b2_y_positions.npy')

    test_times = np.array([i * dt for i in range(measurements)])

    interp_ref_b1x = np.interp(test_times, ref_time, ref_b1_x)
    interp_ref_b1y = np.interp(test_times, ref_time, ref_b1_y)
    interp_ref_b2x = np.interp(test_times, ref_time, ref_b2_x)
    interp_ref_b2y = np.interp(test_times, ref_time, ref_b2_y)

    b1_pos_errors = np.sqrt((np.array(b1_x_positions) - interp_ref_b1x)**2 + (np.array(b1_y_positions) - interp_ref_b1y)**2)
    b2_pos_errors = np.sqrt((np.array(b2_x_positions) - interp_ref_b2x)**2 + (np.array(b2_y_positions) - interp_ref_b2y)**2)

    print("Max position error for Body 1 against reference: {:.4f} meters".format(np.max(b1_pos_errors)))
    print("Max position error for Body 2 against reference: {:.4f} meters".format(np.max(b2_pos_errors)))
except FileNotFoundError:
    print("Reference .npy files not found. Run the reference generator script first to enable position error interpolation.")

# animation setup
mplstyle.use(['dark_background', 'fast'])
fig, ax = plt.subplots()
ax.set_facecolor("black")
fig.patch.set_facecolor("black")
body, = ax.plot([], [], "o", markersize=4)
body2, = ax.plot([], [], "o", markersize=4)
trail_b1, = ax.plot([], [], linewidth=0.5)
trail_b2, = ax.plot([], [], linewidth=0.5)

limit = max(
    max(abs(np.array(b1_x_positions))),
    max(abs(np.array(b1_y_positions))),
    max(abs(np.array(b2_x_positions))),
    max(abs(np.array(b2_y_positions)))
)
limit *= 1.1

ax.set_xlim(-limit, limit)
ax.set_ylim(-limit, limit)
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_title("Leapfrog Orbit")
ax.set_aspect("equal")

frame_step = 5000
trail_step = 100
def update(frame):
    i = frame * frame_step
    body.set_data([b1_x_positions[i]], [b1_y_positions[i]])
    trail_b1.set_data(b1_x_positions[:i:trail_step], b1_y_positions[:i:trail_step])
    body2.set_data([b2_x_positions[i]], [b2_y_positions[i]])
    trail_b2.set_data(b2_x_positions[:i:trail_step], b2_y_positions[:i:trail_step])
    return body, body2, trail_b1, trail_b2

anim = animation.FuncAnimation(fig, update, frames=measurements // frame_step, interval=1, blit=False)
plt.show()