import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Rössler system
def rossler(t, state, a=0.2, b=0.2, c=5.7):
    x, y, z = state

    dxdt = -y - z
    dydt = x + a * y
    dzdt = b + z * (x - c)

    return [dxdt, dydt, dzdt]


# Initial conditions
initial_state = [1.0, 1.0, 1.0]

# Time interval
t_span = (0, 1200)
t_eval = np.linspace(t_span[0], t_span[1], 1000000)

# Solve the differential equations
solution = solve_ivp(
    rossler,
    t_span,
    initial_state,
    t_eval=t_eval,
    rtol=1e-9,
    atol=1e-12
)

# Extract coordinates
x = solution.y[0]
y = solution.y[1]
z = solution.y[2]

# Create 3D plot
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

ax.plot(x, y, z, linewidth=0.5)

ax.set_title("Rössler Attractor")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

plt.show()