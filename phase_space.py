import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Parameters
# ============================================================

omega = 10.0
x_initial = 0.5
v_initial = 0.0

dt = 0.0005
t_final = 10.0

time = np.arange(0, t_final + dt, dt)
measurements = len(time)


# ============================================================
# Arrays for the two numerical methods
# ============================================================

# Forward Euler
x_euler = np.zeros(measurements)
v_euler = np.zeros(measurements)

x_euler[0] = x_initial
v_euler[0] = v_initial


# Symplectic Euler
x_symplectic = np.zeros(measurements)
v_symplectic = np.zeros(measurements)

x_symplectic[0] = x_initial
v_symplectic[0] = v_initial


# ============================================================
# Forward Euler
#
# x' = v
# v' = -omega^2 x
#
# x_(n+1) = x_n + v_n dt
# v_(n+1) = v_n - omega^2 x_n dt
# ============================================================

for i in range(measurements - 1):

    x_euler[i + 1] = (
        x_euler[i]
        + v_euler[i] * dt
    )

    v_euler[i + 1] = (
        v_euler[i]
        - omega**2 * x_euler[i] * dt
    )


# ============================================================
# Symplectic Euler
#
# First update velocity:
#
# v_(n+1) = v_n - omega^2 x_n dt
#
# Then use the NEW velocity:
#
# x_(n+1) = x_n + v_(n+1) dt
# ============================================================

for i in range(measurements - 1):

    v_symplectic[i + 1] = (
        v_symplectic[i]
        - omega**2 * x_symplectic[i] * dt
    )

    x_symplectic[i + 1] = (
        x_symplectic[i]
        + v_symplectic[i + 1] * dt
    )


# ============================================================
# Plotting
# ============================================================

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm"
})


# Figure and layout
fig = plt.figure(figsize=(4.89, 2.04), dpi=100)

grid = fig.add_gridspec(
    2,
    2,
    width_ratios=[0.58, 1],
    height_ratios=[1, 1],
    wspace=0.22,
    hspace=0.38,
    left=0.095,
    right=0.99,
    top=0.94,
    bottom=0.17
)


# ============================================================
# Colours
# ============================================================

euler_colour = "#1079BE"
symplectic_colour = "#D84A16"


# ============================================================
# (a) Phase-space plot
# ============================================================

ax_phase = fig.add_subplot(grid[:, 0])

ax_phase.plot(
    x_euler,
    v_euler,
    color=euler_colour,
    linewidth=1.0,
    label="Forward Euler"
)

ax_phase.plot(
    x_symplectic,
    v_symplectic,
    color=symplectic_colour,
    linewidth=1.0,
    label="Symplectic Euler"
)

ax_phase.set_xlim(-0.8, 0.8)
ax_phase.set_ylim(-8, 8)

ax_phase.set_xlabel(r"$x$")
ax_phase.set_ylabel(r"$y$")

ax_phase.legend(
    loc="upper center",
    ncol=2,
    frameon=False,
    fontsize=10,
    handlelength=2.1,
    columnspacing=0.8,
    borderaxespad=0.2
)


# ============================================================
# (b) Position x(t)
# ============================================================

ax_x = fig.add_subplot(grid[0, 1])

ax_x.plot(
    time,
    x_euler,
    color=euler_colour,
    linewidth=1.0,
    label="Forward Euler"
)

ax_x.plot(
    time,
    x_symplectic,
    color=symplectic_colour,
    linewidth=1.0,
    label="Symplectic Euler"
)

ax_x.set_xlim(0, 10)
ax_x.set_ylim(-0.7, 0.7)

ax_x.set_xticks([0, 2, 4, 6, 8, 10])
ax_x.set_yticks([-0.5, 0, 0.5])

ax_x.set_xlabel(r"$t$")
ax_x.set_ylabel(r"$x$")

ax_x.legend(
    loc="upper left",
    ncol=2,
    frameon=False,
    fontsize=10,
    handlelength=2.1,
    columnspacing=0.8,
    borderaxespad=0.2
)


# ============================================================
# (b) Velocity y(t)
# ============================================================

ax_y = fig.add_subplot(grid[1, 1])

ax_y.plot(
    time,
    v_euler,
    color=euler_colour,
    linewidth=1.0,
    label="Forward Euler"
)

ax_y.plot(
    time,
    v_symplectic,
    color=symplectic_colour,
    linewidth=1.0,
    label="Symplectic Euler"
)

ax_y.set_xlim(0, 10)
ax_y.set_ylim(-7, 7)

ax_y.set_xticks([0, 2, 4, 6, 8, 10])
ax_y.set_yticks([-5, 0, 5])

ax_y.set_xlabel(r"$t$")
ax_y.set_ylabel(r"$y$")

ax_y.legend(
    loc="upper left",
    ncol=2,
    frameon=False,
    fontsize=10,
    handlelength=2.1,
    columnspacing=0.8,
    borderaxespad=0.2
)


# ============================================================
# Panel labels
# ============================================================

fig.text(
    0.21,
    0.015,
    "(a)",
    ha="center",
    fontsize=8
)

fig.text(
    0.74,
    0.015,
    "(b)",
    ha="center",
    fontsize=8
)


# ============================================================
# Display
# ============================================================

plt.show()