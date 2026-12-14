import numpy as np

X = np.array([
    [30000, 10000, 2],
    [60000, 5000, 0],
    [45000, 15000, 1],
    [25000, 20000, 4],
    [75000, 8000, 0]
])

income = X[:, 0]

print("Income:", income)

print("Mean:", np.mean(income))
print("Median:", np.median(income))
print("Variance:", np.var(income))
print("Standard deviation:", np.std(income))

print("Minimum:", np.min(income))
print("Maximum:", np.max(income))

print("Feature means:", np.mean(X, axis=0))
print("Feature standard deviations:", np.std(X, axis=0))