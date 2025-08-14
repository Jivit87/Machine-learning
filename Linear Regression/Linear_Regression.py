import numpy as np
from sklearn.linear_model import LinearRegression

# features: [size, bedrooms, floors, age]
X = np.array([
    [1000, 2, 1, 10],
    [1500, 3, 1, 5],
    [2000, 3, 1, 20],
    [1200, 2, 1, 15],
    [2500, 4, 2, 7]
])

y = np.array([200, 280, 340, 220, 400]) # Price in $

model = LinearRegression()
model.fit(X, y)

print(f"w: {model.coef_}, b: {model.intercept_}")
print(f"Predicted price of a 1800 sqft, 3-bed, 1-floor, 10-year house: ${model.predict([[1800, 3, 1, 10]])[0]:.2f}")

