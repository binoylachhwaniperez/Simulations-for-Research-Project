
import matplotlib.pyplot as plt

measurements = 100000
dt = 0.0005
time_points = [i * dt for i in range(measurements)]

G = 9.81

y_positions_leapfrog = []
y_velocities_leapfrog = []

# Initial conditions
y_0 = 2
y_initial = 4
v_initial = 0
mass = 2
spring_constant = 0.5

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

    updated_position = y_initial + velocity_at_halfstep * dt

    acceleration = -G - (spring_constant / mass) * (updated_position - y_0)

    velocity_at_halfstep += acceleration * dt

    y_positions_leapfrog.append(updated_position)
    y_velocities_leapfrog.append(velocity_at_halfstep)

    y_initial = updated_position

# Final mechanical energy
final_mechanical_energy = (
    0.5 * mass * velocity_at_halfstep**2
    + 0.5 * spring_constant * (y_initial - y_0)**2
    + mass * G * y_initial
)

increase_in_energy = final_mechanical_energy - initial_mechanical_energy

print("Initial mechanical energy:", initial_mechanical_energy)
print("Final mechanical energy:", final_mechanical_energy)
print("Increase in mechanical energy:", increase_in_energy)

plt.plot(time_points, y_positions_leapfrog)
plt.title("Position vs Time")
plt.xlabel("Time (s)")
plt.ylabel("Position (m)")
plt.grid(True)

plt.show()
