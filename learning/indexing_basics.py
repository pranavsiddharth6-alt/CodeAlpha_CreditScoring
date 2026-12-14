import numpy as np

X = np.array([
    [30000, 10000, 2],
    [60000, 5000, 0],
    [45000, 15000, 1],
    [25000, 20000, 4],
    [75000, 8000, 0]
])

print("Second customer income:")
print(X[1, 0])

print("Second customer details:")
print(X[1])

print("All customer incomes:")
print(X[:, 0])

print("First three customers:")
print(X[:3, :])

print("Income and debt:")
print(X[:, :2])

print("Last customer:")
print(X[-1])