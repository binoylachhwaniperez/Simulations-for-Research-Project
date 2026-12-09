import matplotlib.pyplot as plt

y_positions = []
y_velocities = []
y_0 = 2
y_initial = 4
v_initial = 0
mass = 2
spring_constant = 0.5

measurments = 1000000
dt = 0.0005 #stepsize
time_points = [i * dt for i in range(measurments)]
G = 9.81 #acceleration due to gravity

#difference in mechanical energy between the initial and final states of the system
initial_mechanical_energy = 0.5 * mass * v_initial**2 + 0.5 * spring_constant * (y_initial - y_0)**2 + mass * G * y_initial

for i in range(measurments):
    updated_velocity = v_initial + (-G-(spring_constant/mass) * (y_initial-y_0)) * dt
    updated_position = y_initial + updated_velocity * dt
    y_positions.append(updated_position)
    y_velocities.append(updated_velocity)
    y_initial = updated_position
    v_initial = updated_velocity

final_mechanical_energy = 0.5 * mass * v_initial**2 + 0.5 * spring_constant * (y_initial - y_0)**2 + mass * G * y_initial
difference_in_energy = final_mechanical_energy - initial_mechanical_energy
print("Initial mechanical energy: ", initial_mechanical_energy)
print("Final mechanical energy: ", final_mechanical_energy)
print("Difference in mechanical energy: ", difference_in_energy)
   
plt.subplot(1, 2, 1) 
plt.plot(time_points, y_positions)
plt.title("Position vs Time")
plt.grid(True)

"""
plt.subplot(1, 2, 2)   # second graph
plt.plot(time_points, y_velocities)
plt.title("Velocity vs Time")
plt.grid(True)
"""
plt.show()

