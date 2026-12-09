
import matplotlib.pyplot as plt

y_positions_rk4 = []
y_velocities_rk4 = []

y_0 = 2
y_initial = 4
v_initial = 0

mass = 2
spring_constant = 0.5

measurements = 100000
dt = 0.0005

time_points = [i * dt for i in range(measurements)]

G = 9.81

for i in range(measurements):

    # RK4: calculate four approximations

    # k1
    k1_y = v_initial
    k1_v = -G - (spring_constant / mass) * (y_initial - y_0)

    # k2
    k2_y = v_initial + k1_v * (dt / 2)
    k2_v = -G - (spring_constant / mass) * (
        y_initial + k1_y * (dt / 2) - y_0
    )

    # k3
    k3_y = v_initial + k2_v * (dt / 2)
    k3_v = -G - (spring_constant / mass) * (
        y_initial + k2_y * (dt / 2) - y_0
    )

    # k4
    k4_y = v_initial + k3_v * dt
    k4_v = -G - (spring_constant / mass) * (
        y_initial + k3_y * dt - y_0
    )

    # Update position and velocity using RK4 weights
    updated_position = y_initial + (dt / 6) * (
        k1_y + 2 * k2_y + 2 * k3_y + k4_y
    )

    updated_velocity = v_initial + (dt / 6) * (
        k1_v + 2 * k2_v + 2 * k3_v + k4_v
    )

    # Store position and velocity
    y_positions_rk4.append(updated_position)
    y_velocities_rk4.append(updated_velocity)

    # Prepare for next iteration
    y_initial = updated_position
    v_initial = updated_velocity


# Plot position
plt.plot(time_points, y_positions_rk4)

plt.xlabel("Time (s)")
plt.ylabel("Position (m)")
plt.title("Position vs Time — RK4")
plt.grid(True)
plt.show()
