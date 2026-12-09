import matplotlib.pyplot as plt
from math import e

x_values = [i * 0.1 for i in range(0, 50)]
y_values = [e**x for x in x_values]


plt.plot(x_values, y_values)
plt.scatter(4, e**4, s=50, c='red', label='f(4) = e^4')
plt.scatter(2, e**2, s=50, c='red', label='f(2) = e^2')
#plot entire line between two points
plt.plot([2, 4], [e**2, e**4], c='blue', linestyle='--', label='Line between points')
plt.title("f(x) = e^x")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.grid(True)
plt.show()
