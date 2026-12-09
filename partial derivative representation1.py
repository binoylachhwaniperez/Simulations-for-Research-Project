import matplotlib.pyplot as plt
import numpy as np

# Multivariable function
def f(x, y):
    return x**2 + y**2


# Partial derivatives

def df_dx(x, y):
    return 2 * x


def df_dy(x, y):
    return 2 * y


# --------------------------------------------------
# Plot the actual function
# --------------------------------------------------

x_values = np.linspace(-5, 5, 100)
y_values = np.linspace(-5, 5, 100)
X, Y = np.meshgrid(x_values, y_values)
Z = f(X, Y)

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='none')
ax.set_title(r'$f(x,y)=x^2+y^2$')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('f(x,y)')

plt.show()