import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.linear_model import SGDRegressor 
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
m = 100

size = np.random.randint(500, 3500, m)
bedrooms = np.random.randint(1, 5, m)
floors = np.random.randint(1, 3, m)
age = np.random.randint(0, 30, m)

X_train = np.c_[size, bedrooms, floors, age]
y_train = 50 + 0.1 * size - 10 * bedrooms - 5 * floors

scaler = StandardScaler()
X_norm = scaler.fit_transform(X_train)

sgdr = SGDRegressor(max_iter=1000, eta0=0.01, learning_rate='constant') # eta it learning rate
sgdr.fit(X_norm, y_train)

w = sgdr.coef_
b = sgdr.intercept_
print(f"Weights: {w}")
print(f"Bias: {b}") # bias represents the predicted value of y when all features are 0.

y_pred = sgdr.predict(X_norm)

print("\nPredictions vs Actual:")
for i in range(5):
    print(f"Predicted: {y_pred[i]:.2f}, Actual: {y_train[i]:.2f}")

    



# python "Linear Regression.py"