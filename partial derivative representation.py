import matplotlib.pyplot as plt
import numpy as np

# multivariable function

def f(x, y):
    return x**2 + y**2

# keep the original surface appearance and plot a tangent plane at a gentler point
x0, y0 = 0, -4
z0 = f(x0, y0)
fx0 = 2 * x0
fy0 = 2 * y0


def tangent_plane(x, y):
    return z0 + fx0 * (x - x0) + fy0 * (y - y0)

# graphing the function
x_values = [i * 0.1 for i in range(-50, 51)]
y_values = [i * 0.1 for i in range(-50, 51)]

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
X, Y = np.meshgrid(x_values, y_values)
Z = f(X, Y)

# original function appearance stays the same
ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.9)

# tangent plane overlay at (0, -4)
plane_X, plane_Y = np.meshgrid(x_values, y_values)
plane_Z = tangent_plane(plane_X, plane_Y)
ax.plot_surface(plane_X, plane_Y, plane_Z, color='red', alpha=0.2, edgecolor='none')
ax.scatter(x0, y0, z0, color='black', s=20)

ax.set_title('Surface with Tangent Plane at (0, -4)')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z')

plt.show()