import numpy as np

X = np.array([
    [30000, 10000, 2],
    [60000, 5000, 0],
    [45000, 15000, 1],
    [25000, 20000, 4]
])

print("Feature matrix:")
print(X)

print("Dimensions:", X.ndim)
print("Shape:", X.shape)
print("Total elements:", X.size)