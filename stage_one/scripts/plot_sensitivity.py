import numpy as np
import matplotlib.pyplot as plt

t = np.linspace(0, 60, 1000)
velocity = 1e-6 * np.sin(2 * np.pi * 0.05 * t)

sensitivity = 636672000
counts = velocity * sensitivity

fig, axes = plt.subplots(2, 1, sharex=True)

axes[0].plot(t, velocity * 1e6)
axes[0].set_ylabel("Velocity (µm/s)")

axes[1].plot(t, counts)
axes[1].set_ylabel("Counts")
axes[1].set_xlabel("Time (s)")

for ax in axes:
    ax.grid()
recovered_velocity = counts / sensitivity

axes[0].plot(
    t,
    recovered_velocity * 1e6,
    "--",
    label="Recovered velocity"
)
axes[0].legend()
plt.tight_layout()
plt.show()