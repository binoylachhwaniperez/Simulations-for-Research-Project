
import matplotlib.pyplot as plt
from numba import njit
import numpy as np

y_0 = 2.0
y_initial = 4.0
v_initial = 0.0

mass = 2.0
spring_constant = 0.5

measurements = 50000000
dt = 0.0005
G = 9.81


@njit(fastmath=True)
def simulate_rk4_1d(
    y_0, y_initial, v_initial, mass, spring_constant, measurements, dt, G
):
    y_positions = np.empty(measurements, dtype=np.float64)
    y_velocities = np.empty(measurements, dtype=np.float64)
    mechanical_energies = np.empty(measurements, dtype=np.float64)

    inv_mass = 1.0 / mass
    k_over_m = spring_constant * inv_mass
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0
    half_k = 0.5 * spring_constant
    half_m = 0.5 * mass
    mg = mass * G

    initial_energy = (
        half_m * v_initial * v_initial
        + half_k * (y_initial - y_0) * (y_initial - y_0)
        + mg * y_initial
    )

    y = y_initial
    v = v_initial

    for i in range(measurements):
        k1_y = v
        k1_v = -G - k_over_m * (y - y_0)

        k2_y = v + k1_v * half_dt
        k2_v = -G - k_over_m * (y + k1_y * half_dt - y_0)

        k3_y = v + k2_v * half_dt
        k3_v = -G - k_over_m * (y + k2_v * half_dt - y_0)

        k4_y = v + k3_v * dt
        k4_v = -G - k_over_m * (y + k3_y * dt - y_0)

        y = y + sixth_dt * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y)
        v = v + sixth_dt * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

        y_positions[i] = y
        y_velocities[i] = v
        dy = y - y_0
        mechanical_energies[i] = half_m * v * v + half_k * dy * dy + mg * y

    return y_positions, y_velocities, mechanical_energies, initial_energy


time_points = np.arange(measurements, dtype=np.float64) * dt

# Warm up JIT once if benchmarking, or call directly
y_positions_rk4, y_velocities_rk4, mechanical_energies_rk4, initial_mechanical_energy = (
    simulate_rk4_1d(
        y_0, y_initial, v_initial, mass, spring_constant, measurements, dt, G
    )
)

final_mechanical_energy = mechanical_energies_rk4[-1]
difference_in_energy = final_mechanical_energy - initial_mechanical_energy

print("Initial mechanical energy:", initial_mechanical_energy)
print("Final mechanical energy:", final_mechanical_energy)
print("Difference in mechanical energy:", difference_in_energy)

plt.plot(time_points, mechanical_energies_rk4, label="Mechanical Energy")
plt.axhline(
    y=initial_mechanical_energy,
    linestyle="--",
    label="Initial Mechanical Energy",
)
plt.xlabel("Time (s)")
plt.ylabel("Mechanical Energy (J)")
plt.title("Mechanical Energy vs Time — RK4")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()