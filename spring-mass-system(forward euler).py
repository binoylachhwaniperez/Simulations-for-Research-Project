import matplotlib.pyplot as plt
import numpy as np


def spring_mass_system(state, mass, spring_constant, equilibrium, gravity):
    y, v = state
    acceleration = -gravity - (spring_constant / mass) * (y - equilibrium)
    return np.array([v, acceleration], dtype=float)


def rk4_step(state, dt, mass, spring_constant, equilibrium, gravity):
    k1 = spring_mass_system(state, mass, spring_constant, equilibrium, gravity)
    k2 = spring_mass_system(state + 0.5 * dt * k1, mass, spring_constant, equilibrium, gravity)
    k3 = spring_mass_system(state + 0.5 * dt * k2, mass, spring_constant, equilibrium, gravity)
    k4 = spring_mass_system(state + dt * k3, mass, spring_constant, equilibrium, gravity)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


y_0 = 2.0
initial_position = 4.0
initial_velocity = 0.0
mass = 2.0
spring_constant = 0.5
G = 9.81

dt = 0.0005
measurements = 100000
time_points = np.arange(measurements) * dt

state = np.array([initial_position, initial_velocity], dtype=float)
y_positions = [state[0]]
y_velocities = [state[1]]

initial_mechanical_energy = 0.5 * mass * initial_velocity**2 + 0.5 * spring_constant * (initial_position - y_0)**2 + mass * G * initial_position

for _ in range(1, measurements):
    state = rk4_step(state, dt, mass, spring_constant, y_0, G)
    y_positions.append(state[0])
    y_velocities.append(state[1])

final_position = state[0]
final_velocity = state[1]
final_mechanical_energy = 0.5 * mass * final_velocity**2 + 0.5 * spring_constant * (final_position - y_0)**2 + mass * G * final_position
difference_in_energy = final_mechanical_energy - initial_mechanical_energy

print("Initial mechanical energy: ", initial_mechanical_energy)
print("Final mechanical energy: ", final_mechanical_energy)
print("Difference in mechanical energy: ", difference_in_energy)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].plot(time_points, y_positions)
axes[0].set_title("Position vs Time")
axes[0].grid(True)

axes[1].plot(time_points, y_velocities)
axes[1].set_title("Velocity vs Time")
axes[1].grid(True)

plt.tight_layout()
plt.show()