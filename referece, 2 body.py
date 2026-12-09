import matplotlib.pyplot as plt
import matplotlib.style as mplstyle
from matplotlib import animation
import numpy as np
from numba import njit

# ==========================================
# CONSTANTS & PARAMETERS (2-BODY REFERENCE)
# ==========================================
G = 6.67430e-11

b1_mass = 1e20
b2_mass = 1e20

b1_x_0 = -1.5e5
b1_y_0 = -5e4
b2_x_0 = 1.5e5
b2_y_0 = 5e4

b1_x_v_initial = 20.0
b1_y_v_initial = -65.0
b2_x_v_initial = -20.0
b2_y_v_initial = 65.0

dt = 0.0001
total_steps = 500000000  # 500 million steps
save_interval = 1000     # Save every 1000th step to manage memory safely
stored_measurements = total_steps // save_interval

# ==========================================
# COMPILED NUMBA DERIVATIVES & RK4 LOOP
# ==========================================
@njit(fastmath=True)
def derivatives(state):
    b1x, b1y, b1vx, b1vy, b2x, b2y, b2vx, b2vy = state
    dx = b2x - b1x
    dy = b2y - b1y
    r = np.sqrt(dx*dx + dy*dy)

    b1ax = G * b2_mass * dx / (r*r*r)
    b1ay = G * b2_mass * dy / (r*r*r)
    b2ax = -G * b1_mass * dx / (r*r*r)
    b2ay = -G * b1_mass * dy / (r*r*r)

    return np.array([b1vx, b1vy, b1ax, b1ay, b2vx, b2vy, b2ax, b2ay], dtype=np.float64)

@njit(fastmath=True)
def run_simulation(state, total_steps, dt, save_interval, stored_size, initial_energy):
    b1_x_pos = np.empty(stored_size, dtype=np.float64)
    b1_y_pos = np.empty(stored_size, dtype=np.float64)
    b1_x_vel = np.empty(stored_size, dtype=np.float64)
    b1_y_vel = np.empty(stored_size, dtype=np.float64)
    
    b2_x_pos = np.empty(stored_size, dtype=np.float64)
    b2_y_pos = np.empty(stored_size, dtype=np.float64)
    b2_x_vel = np.empty(stored_size, dtype=np.float64)
    b2_y_vel = np.empty(stored_size, dtype=np.float64)
    
    energy_errors = np.empty(stored_size, dtype=np.float64)

    storage_idx = 0

    for i in range(total_steps):
        if i % save_interval == 0 and storage_idx < stored_size:
            b1x, b1y, b1vx, b1vy, b2x, b2y, b2vx, b2vy = state
            
            b1_x_pos[storage_idx] = b1x
            b1_y_pos[storage_idx] = b1y
            b1_x_vel[storage_idx] = b1vx
            b1_y_vel[storage_idx] = b1vy

            b2_x_pos[storage_idx] = b2x
            b2_y_pos[storage_idx] = b2y
            b2_x_vel[storage_idx] = b2vx
            b2_y_vel[storage_idx] = b2vy

            # Calculate current energy deviation at saved checkpoint
            r = np.sqrt((b1x - b2x)**2 + (b1y - b2y)**2)
            cur_kinetic = 0.5 * b1_mass * (b1vx**2 + b1vy**2) + 0.5 * b2_mass * (b2vx**2 + b2vy**2)
            cur_potential = -G * b1_mass * b2_mass / r
            cur_total_energy = cur_kinetic + cur_potential
            
            pct_error = abs((cur_total_energy - initial_energy) / initial_energy) * 100
            energy_errors[storage_idx] = pct_error
            
            storage_idx += 1

        k1 = derivatives(state)
        k2 = derivatives(state + 0.5 * dt * k1)
        k3 = derivatives(state + 0.5 * dt * k2)
        k4 = derivatives(state + dt * k3)
        state += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return b1_x_pos, b1_y_pos, b1_x_vel, b1_y_vel, b2_x_pos, b2_y_pos, b2_x_vel, b2_y_vel, energy_errors

# Calculate initial energy for reference baseline
initial_r = np.sqrt((b1_x_0 - b2_x_0)**2 + (b1_y_0 - b2_y_0)**2)
initial_kinetic = 0.5 * b1_mass * (b1_x_v_initial**2 + b1_y_v_initial**2) + 0.5 * b2_mass * (b2_x_v_initial**2 + b2_y_v_initial**2)
initial_potential = -G * b1_mass * b2_mass / initial_r
initial_total_energy = initial_kinetic + initial_potential

initial_state = np.array([b1_x_0, b1_y_0, b1_x_v_initial, b1_y_v_initial, 
                          b2_x_0, b2_y_0, b2_x_v_initial, b2_y_v_initial], dtype=np.float64)

print(f"Running compiled 2-body reference simulation for {total_steps:,} steps...")
b1_x_positions, b1_y_positions, b1_x_velocities, b1_y_velocities, \
b2_x_positions, b2_y_positions, b2_x_velocities, b2_y_velocities, energy_deviations = run_simulation(
    initial_state, total_steps, dt, save_interval, stored_measurements, initial_total_energy
)
print("Simulation complete! Saving reference arrays...")

# ==========================================
# SAVE REFERENCE ARRAYS
# ==========================================
np.save('ref_b1_x_positions.npy', b1_x_positions)
np.save('ref_b1_y_positions.npy', b1_y_positions)
np.save('ref_b2_x_positions.npy', b2_x_positions)
np.save('ref_b2_y_positions.npy', b2_y_positions)

ref_time_points = np.array([i * dt * save_interval for i in range(stored_measurements)])
np.save('ref_time_points.npy', ref_time_points)
print("Reference files saved successfully: ref_b1_x_positions.npy, ref_b1_y_positions.npy, ref_b2_x_positions.npy, ref_b2_y_positions.npy, ref_time_points.npy")

# Print maximum energy error recorded across checkpoints
print("Maximum energy error during entire RK4 reference run: {:.10f}%".format(np.max(energy_deviations)))

# ==========================================
# ANIMATION
# ==========================================
mplstyle.use(['dark_background', 'fast'])
fig, ax = plt.subplots(figsize=(8, 8))
body, = ax.plot([], [], "o", markersize=4, color='cyan', label='Body 1')
body2, = ax.plot([], [], "o", markersize=4, color='magenta', label='Body 2')
trail_b1, = ax.plot([], [], linewidth=0.5, color='cyan', alpha=0.6)
trail_b2, = ax.plot([], [], linewidth=0.5, color='magenta', alpha=0.6)

limit = max(
    np.max(np.abs(b1_x_positions)), np.max(np.abs(b1_y_positions)),
    np.max(np.abs(b2_x_positions)), np.max(np.abs(b2_y_positions))
) * 1.1
ax.set_xlim(-limit, limit)
ax.set_ylim(-limit, limit)
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_title("Orbit - 2 Body System - RK4 Reference Simulation")
ax.set_aspect("equal")

frame_step = max(1, stored_measurements // 1000)
def update(frame):
    i = min(frame * frame_step, stored_measurements - 1)
    body.set_data([b1_x_positions[i]], [b1_y_positions[i]])
    trail_b1.set_data(b1_x_positions[:i:frame_step], b1_y_positions[:i:frame_step])
    body2.set_data([b2_x_positions[i]], [b2_y_positions[i]])
    trail_b2.set_data(b2_x_positions[:i:frame_step], b2_y_positions[:i:frame_step])
    return body, body2, trail_b1, trail_b2

ani = animation.FuncAnimation(fig, update, frames=stored_measurements // frame_step, interval=1, blit=False)
plt.show()
