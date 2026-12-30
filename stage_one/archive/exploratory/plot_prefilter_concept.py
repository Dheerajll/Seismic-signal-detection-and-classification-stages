import numpy as np
import matplotlib.pyplot as plt

# Illustrative values only
f = np.logspace(-3, 1.4, 1000)
corners = [0.005, 0.02, 5, 10]

weight = np.interp(
    np.log10(f),
    np.log10(corners),
    [0, 1, 1, 0],
    left=0,
    right=0
)

plt.semilogx(f, weight)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Filter weight")
plt.title("Illustrative pre-filter")
plt.grid(True)
plt.show()