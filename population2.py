import matplotlib.pyplot as plt
import math 

measurments = 2500
dt = 0.005 #stepsize
time_points = [i * dt for i in range(measurments)]

initial_population = 2
lambda_growth_rate_1 = 0.5
lambda_growth_rate_2 = 0.3
lambda_growth_rate_3 = 0.1
lambda_growth_rate_4 = 0.01
lambda_growth_rate_5 = 0.2


population_measurments_1 = []
population_measurments_2 = []
population_measurments_3 = []
population_measurments_4 = []
population_measurments_5 = []


for i in range(measurments):
    population = math.e**(lambda_growth_rate_1 * time_points[i]) * initial_population
    population_measurments_1.append(population)

for i in range(measurments):
    population = math.e**(lambda_growth_rate_2 * time_points[i]) * initial_population
    population_measurments_2.append(population)

for i in range(measurments):
    population = math.e**(lambda_growth_rate_3 * time_points[i]) * initial_population
    population_measurments_3.append(population)

for i in range(measurments):
    population = math.e**(lambda_growth_rate_4 * time_points[i]) * initial_population
    population_measurments_4.append(population)

for i in range(measurments):
    population = math.e**(lambda_growth_rate_5 * time_points[i]) * initial_population
    population_measurments_5.append(population)


plt.plot(time_points, population_measurments_1, label="λ = 0.5", color = "blue")
plt.plot(time_points, population_measurments_2, label="λ = 0.3", color = "red")
plt.plot(time_points, population_measurments_5, label="λ = 0.2", color = "purple")
plt.plot(time_points, population_measurments_3, label="λ = 0.1", color = "green")
plt.plot(time_points, population_measurments_4, label="λ = 0.01", color = "orange")
plt.xlabel("Time")
plt.ylabel("Population")
plt.title("Exponential Growth of Population")
plt.legend()
plt.show()
