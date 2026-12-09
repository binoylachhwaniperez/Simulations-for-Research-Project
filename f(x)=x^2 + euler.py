import matplotlib.pyplot as plt
from math import e

x_values = [i * 0.1 for i in range(0, 50)]
y_values = [e**x for x in x_values]

# Forward Euler approximation
dt = 0.9
measurements = 8

approximate_x_values = [0]
approximate_y_values = [1]

for i in range(measurements - 1):

    previous_x = approximate_x_values[-1]
    previous_y = approximate_y_values[-1]

    # dy/dx = y
    next_y = previous_y + previous_y * dt
    next_x = previous_x + dt

    approximate_x_values.append(next_x)
    approximate_y_values.append(next_y)

plt.plot(x_values, y_values, label="Exact Solution")

# Plot Euler points and connect them with straight lines
plt.plot(
    approximate_x_values,
    approximate_y_values,
    label="Forward Euler Approximation"
)

plt.title("f(x) = e^x")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.grid(True)
plt.legend()
plt.show()