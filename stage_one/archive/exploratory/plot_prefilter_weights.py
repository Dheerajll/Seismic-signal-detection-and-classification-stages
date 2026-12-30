import numpy as np
import matplotlib.pyplot as plt

f = np.geomspace(0.001, 20, 2000)
f1, f2, f3, f4 = 0.005, 0.02, 5, 10

weight = np.zeros_like(f)

low = (f >= f1) & (f < f2)
weight[low] = 0.5 * (
    1 - np.cos(np.pi * (f[low] - f1) / (f2 - f1))
)

weight[(f >= f2) & (f <= f3)] = 1

high = (f > f3) & (f <= f4)
weight[high] = 0.5 * (
    1 + np.cos(np.pi * (f[high] - f3) / (f4 - f3))
)

plt.semilogx(f, weight)
for corner in [f1, f2, f3, f4]:
    plt.axvline(corner, linestyle="--", alpha=0.5)

plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude weight")
plt.title("Illustrative pre-filter")
plt.grid(True)
plt.show()