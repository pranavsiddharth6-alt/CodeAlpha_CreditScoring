import numpy as np

X = np.array([
    [30000, 10000, 2],
    [60000, 5000, 0],
    [45000, 15000, 1],
    [25000, 20000, 4],
    [75000, 8000, 0]
])

income = X[:, 0]
debt = X[:, 1]

annual_income = income * 12

dti = (debt / income) * 100

print("Monthly income:", income)
print("Monthly debt payments:", debt)
print("Annual income:", annual_income)
print("DTI percentage:", np.round(dti, 2))