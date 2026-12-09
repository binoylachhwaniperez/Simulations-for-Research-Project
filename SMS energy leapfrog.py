
import matplotlib.pyplot as plt

y_positions_leapfrog = []
y_velocities_leapfrog = []
mechanical_energies_leapfrog = []

y_0 = 2
y_initial = 4
v_initial = 0

mass = 2
spring_constant = 0.5

measurements = 100000
dt = 0.0005

time_points = [i * dt for i in range(measurements)]

G = 9.81

# Initial acceleration
initial_acceleration = -G - (spring_constant / mass) * (y_initial - y_0)

# Initial half-step velocity
velocity_at_halfstep = v_initial + initial_acceleration * (dt / 2)

# Initial mechanical energy
initial_mechanical_energy = (
    0.5 * mass * v_initial**2
    + 0.5 * spring_constant * (y_initial - y_0)**2
    + mass * G * y_initial
)

for i in range(measurements):

    # Leapfrog: update position using half-step velocity FIRST
    updated_position = y_initial + velocity_at_halfstep * dt

    # Calculate acceleration at the updated position
    acceleration = -G - (spring_constant / mass) * (updated_position - y_0)

    # Update half-step velocity
    velocity_at_halfstep = velocity_at_halfstep + acceleration * dt

    # Calculate full-step velocity for energy computation
    updated_velocity = velocity_at_halfstep - acceleration * (dt / 2)

    # Store position and velocity
    y_positions_leapfrog.append(updated_position)
    y_velocities_leapfrog.append(updated_velocity)

    # Calculate mechanical energy at this timestep
    mechanical_energy = (
        0.5 * mass * updated_velocity**2
        + 0.5 * spring_constant * (updated_position - y_0)**2
        + mass * G * updated_position
    )

    mechanical_energies_leapfrog.append(mechanical_energy)

    # Prepare for next iteration
    y_initial = updated_position


# Final mechanical energy
final_mechanical_energy = mechanical_energies_leapfrog[-1]

difference_in_energy = final_mechanical_energy - initial_mechanical_energy

print("Initial mechanical energy:", initial_mechanical_energy)
print("Final mechanical energy:", final_mechanical_energy)
print("Difference in mechanical energy:", difference_in_energy)


# Plot mechanical energy
plt.plot(time_points, mechanical_energies_leapfrog, label="Mechanical Energy")

# Horizontal line showing the initial mechanical energy
plt.axhline(
    y=initial_mechanical_energy,
    linestyle="--",
    label="Initial Mechanical Energy"
)

plt.xlabel("Time (s)")
plt.ylabel("Mechanical Energy (J)")
plt.title("Mechanical Energy vs Time — Leapfrog")
plt.legend()
plt.grid(True)
plt.show()
