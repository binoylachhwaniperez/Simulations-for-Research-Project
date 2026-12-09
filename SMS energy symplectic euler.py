import matplotlib.pyplot as plt

y_positions = []
y_velocities = []
mechanical_energies = []

y_0 = 2
y_initial = 4
v_initial = 0

mass = 2
spring_constant = 0.5

measurements = 100000
dt = 0.0005

time_points = [i * dt for i in range(measurements)]

G = 9.81

# Initial mechanical energy
initial_mechanical_energy = (
    0.5 * mass * v_initial**2
    + 0.5 * spring_constant * (y_initial - y_0)**2
    + mass * G * y_initial
)

for i in range(measurements):

    # Symplectic Euler: update velocity FIRST
    acceleration = -G - (spring_constant / mass) * (y_initial - y_0)

    updated_velocity = v_initial + acceleration * dt

    # Then update position using the NEW velocity
    updated_position = y_initial + updated_velocity * dt

    # Store position and velocity
    y_positions.append(updated_position)
    y_velocities.append(updated_velocity)

    # Calculate mechanical energy at this timestep
    mechanical_energy = (
        0.5 * mass * updated_velocity**2
        + 0.5 * spring_constant * (updated_position - y_0)**2
        + mass * G * updated_position
    )

    mechanical_energies.append(mechanical_energy)

    # Prepare for next iteration
    y_initial = updated_position
    v_initial = updated_velocity


# Final mechanical energy
final_mechanical_energy = mechanical_energies[-1]

difference_in_energy = final_mechanical_energy - initial_mechanical_energy

print("Initial mechanical energy:", initial_mechanical_energy)
print("Final mechanical energy:", final_mechanical_energy)
print("Difference in mechanical energy:", difference_in_energy)


# Plot mechanical energy
plt.plot(time_points, mechanical_energies, label="Mechanical Energy")

# Horizontal line showing the initial mechanical energy
plt.axhline(
    y=initial_mechanical_energy,
    linestyle="--",
    label="Initial Mechanical Energy"
)

plt.xlabel("Time (s)")
plt.ylabel("Mechanical Energy (J)")
plt.title("Mechanical Energy vs Time — Symplectic Euler")
plt.legend()
plt.grid(True)
plt.show()