import numpy as np
import matplotlib.pyplot as plt

frequency = np.linspace(0.1, 25, 500)

# Simplified illustrative response, not the real KKN response
response = 1 / np.sqrt(1 + (frequency / 3)**2)

plt.plot(frequency, response)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Relative response")
plt.title("Illustrative instrument response")
plt.grid()
plt.show()