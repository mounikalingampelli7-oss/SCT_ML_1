import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Sample data
data = {
    'square_footage': [1500, 1800, 2400, 3000, 3500],
    'bedrooms': [3, 4, 3, 5, 4],
    'bathrooms': [2, 3, 2, 4, 3],
    'price': [300000, 450000, 550000, 650000, 700000]
}

df = pd.DataFrame(data)
X = df[['square_footage', 'bedrooms', 'bathrooms']]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Plot 1: Actual vs Predicted Prices
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, color='blue')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', linewidth=2)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")
plt.grid(True)
plt.show()

# Plot 2: 3D plot for square_footage vs price (ignoring other features)
fig = plt.figure(figsize=(10,7))
ax = fig.add_subplot(111, projection='3d')

# Scatter plot of actual data
ax.scatter(df['square_footage'], df['bedrooms'], df['price'], color='blue', label='Actual')

# Create a grid for square_footage and bedrooms
square_footage_range = np.linspace(df['square_footage'].min(), df['square_footage'].max(), 10)
bedrooms_range = np.linspace(df['bedrooms'].min(), df['bedrooms'].max(), 10)
square_footage_grid, bedrooms_grid = np.meshgrid(square_footage_range, bedrooms_range)

# Predict prices over the grid, fixing bathrooms at mean
bathrooms_mean = df['bathrooms'].mean()
price_grid = model.predict(np.c_[
    square_footage_grid.ravel(),
    bedrooms_grid.ravel(),
    np.full_like(square_footage_grid.ravel(), bathrooms_mean)
])
price_grid = price_grid.reshape(square_footage_grid.shape)

# Plot regression plane
ax.plot_surface(square_footage_grid, bedrooms_grid, price_grid, color='orange', alpha=0.5, label='Regression Plane')

ax.set_xlabel('Square Footage')
ax.set_ylabel('Bedrooms')
ax.set_zlabel('Price')
ax.set_title('3D Regression Plane for House Price Prediction')

plt.show()
