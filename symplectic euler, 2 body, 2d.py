from matplotlib import animation
import matplotlib.pyplot as plt
import matplotlib.style as mplstyle
import numpy as np
from scipy.interpolate import interp1d

#lists and whatnot
x_positions = []
y_positions = []
x_velocities = []
y_velocities = []

#constants
G = 6.67430e-11

#masses
attractor_mass = 1e21
attracted_mass = 1e20

# Orbiter initial position
x_0 = -3.02e6
y_0 = 3.02e6

# Orbiter initial velocity
x_v_initial = 80
y_v_initial = 100

# Fixed attractor coordinates
attractor_x = 0
attractor_y = 0

#integration step size (1dt = 1 second) and measurments 
dt = 0.1
measurements = 5000000

#list of measurments for plotting
time_points = [i * dt for i in range(measurements)]
#restablishing initial values
x = x_0
y = y_0
vx = x_v_initial
vy = y_v_initial

#updating and storing values using symplectic euler integration method
for i in range(measurements):

    # Distance from the fixed attractor
    dx = attractor_x - x
    dy = attractor_y - y
    
    #modulus of the distance vector
    r = np.sqrt(dx**2 + dy**2)

    # components of gravitational acceleration multiplied by unit vector dx/r and dy/r
    ax = G * attractor_mass * dx / r**3
    ay = G * attractor_mass * dy / r**3

    # Update velocity
    vx += ax * dt
    vy += ay * dt

    # Update position
    x += vx * dt
    y += vy * dt

    # Store values
    x_positions.append(x)
    y_positions.append(y)

    x_velocities.append(vx)
    y_velocities.append(vy)

# ==========================================
# POSITION ERROR MEASUREMENT AGAINST REFERENCE
# ==========================================
try:
    # Load reference arrays saved from your RK4 reference script
    ref_x_positions = np.load('ref_x_positions.npy')
    ref_y_positions = np.load('ref_y_positions.npy')
    ref_time_points = np.load('ref_time_points.npy')
    
    # Convert lists to numpy arrays
    symplectic_times = np.array(time_points)
    symplectic_x = np.array(x_positions)
    symplectic_y = np.array(y_positions)
    
    # Interpolate reference data onto Symplectic Euler's time points to compare head-to-head
    interp_ref_x = interp1d(ref_time_points, ref_x_positions, kind='linear', fill_value="extrapolate")
    interp_ref_y = interp1d(ref_time_points, ref_y_positions, kind='linear', fill_value="extrapolate")
    
    ref_x_matched = interp_ref_x(symplectic_times)
    ref_y_matched = interp_ref_y(symplectic_times)
    
    # Calculate Euclidean distance error at every step
    position_errors = np.sqrt((symplectic_x - ref_x_matched)**2 + (symplectic_y - ref_y_matched)**2)
    
    max_pos_error = np.max(position_errors)
    mean_pos_error = np.mean(position_errors)
    
    print(f"\n--- Position Error Metrics ---")
    print(f"Max Position Error vs Reference: {max_pos_error:.4e} meters")
    print(f"Mean Position Error vs Reference: {mean_pos_error:.4e} meters")
except FileNotFoundError:
    print("\n[Warning] Reference .npy files not found! Run the RK4 reference script first to enable position error calculations.")

#animation setup
mplstyle.use(['dark_background', 'fast'])
fig, ax = plt.subplots()
ax.set_facecolor("black")
fig.patch.set_facecolor("black")
# Attractor
ax.scatter(0, 0, s=1, c='orange', label='Attractor')
# Orbiter
body, = ax.plot([], [], "o", markersize=4)
# Trail
trail, = ax.plot([], [], linewidth=0.5)
# Set limits
limit = max(
    max(abs(np.array(x_positions))),
    max(abs(np.array(y_positions)))
)
limit *= 1.1  # 10% margin

ax.set_xlim(-limit, limit)
ax.set_ylim(-limit, limit)
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_title("Orbit")
ax.set_aspect("equal")
# How many simulation steps between animation frames
frame_step = 5000
# Only display every nth point of the trail
trail_step = 100
def update(frame):
    # Convert animation frame into simulation index
    i = frame * frame_step
    # Update orbiter
    body.set_data(
        [x_positions[i]],
        [y_positions[i]]
    )
    
    # Update trail
    trail.set_data(
        x_positions[:i:trail_step],
        y_positions[:i:trail_step]
    )

    return body, trail

# Number of animation frames
frames = measurements // frame_step
ani = animation.FuncAnimation(
    fig,
    update,
    frames=frames,
    interval=1,
    blit=False
)

plt.show()
#difference in mechanical energy between the first and last measurments
initial_kinetic_energy = 0.5 * attracted_mass * (x_v_initial**2 + y_v_initial**2)
initial_potential_energy = -G * attractor_mass * attracted_mass / np.sqrt((x_0 - attractor_x)**2 + (y_0 - attractor_y)**2)
final_kinetic_energy = 0.5 * attracted_mass * (x_velocities[-1]**2 + y_velocities[-1]**2)
final_potential_energy = -G * attractor_mass * attracted_mass / np.sqrt((x_positions[-1] - attractor_x)**2 + (y_positions[-1] - attractor_y)**2)
print("Absolute percentage difference in mechanical energy between the first and last measurments: ", ((final_kinetic_energy + final_potential_energy) - (initial_kinetic_energy + initial_potential_energy)) / (initial_kinetic_energy + initial_potential_energy) * -100, "%")