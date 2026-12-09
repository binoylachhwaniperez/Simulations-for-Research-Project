import matplotlib.pyplot as plt
import math 

measurments = 50
dt = 1 #stepsize
time_points = [i * dt for i in range(measurments)]

initial_population = 5
lambda_growth_rate = 0.5

population_measurments = []

for i in range(measurments):
    population = math.e**(lambda_growth_rate * time_points[i]) * initial_population
    population_measurments.append(population)

approximate_population_measurments = []

for i in range(measurments-1):
    if i == 0:
        previous_approximate_measurment = initial_population
        approximate_population_measurments.append(previous_approximate_measurment)
    next_approximate_measurment = previous_approximate_measurment + lambda_growth_rate * previous_approximate_measurment * dt
    approximate_population_measurments.append(next_approximate_measurment)
    previous_approximate_measurment = next_approximate_measurment


plt.plot(time_points, population_measurments, label="Exact Solution", color = "blue")
plt.plot(time_points, approximate_population_measurments, label="Approximate Solution", color = "red")
plt.xlabel("Time")
plt.ylabel("Population")
plt.title("Population measurements over time")
plt.grid(True)
plt.show()