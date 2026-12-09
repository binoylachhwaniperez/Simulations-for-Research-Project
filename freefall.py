import matplotlib.pyplot as plt

y_positions = []
y_velocities = []
y_initial = 50
v_initial = 0

measurments = 100
dt = 0.05  # stepsize
time_points = [i * dt for i in range(measurments)]
G = 9.81  # acceleration due to gravity

for i in range(measurments):
  y_position = y_initial - 1 / 2 * G * (time_points[i]) ** 2
  y_positions.append(y_position)

for i in range(measurments):
  y_velocity = v_initial - G * time_points[i]
  y_velocities.append(y_velocity)

# First graph
plt.subplot(1, 2, 1)
plt.plot(time_points, y_positions)
plt.title("Position vs Time", fontsize=16)
plt.xlabel("Time (s)", fontsize=14)
plt.ylabel("Position (m)", fontsize=14)
plt.tick_params(
    axis="both", labelsize=16
)  # Makes the tick numbers larger on both axes
plt.grid(True)

# Second graph
plt.subplot(1, 2, 2)
plt.plot(time_points, y_velocities)
plt.title("Velocity vs Time", fontsize=16)
plt.xlabel("Time (s)", fontsize=14)
plt.ylabel("Velocity (m/s)", fontsize=14)
plt.tick_params(
    axis="both", labelsize=16
)  # Makes the tick numbers larger on both axes
plt.grid(True)

plt.tight_layout()
plt.show()