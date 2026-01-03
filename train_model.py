import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle

# -----------------------------
# 1. Create Dataset
# -----------------------------
data = {
    "Area": [800, 900, 1000, 1100, 1200, 1300],
    "Bedrooms": [1, 2, 2, 3, 3, 4],
    "Price": [40000, 50000, 60000, 70000, 80000, 90000]
}

df = pd.DataFrame(data)

# -----------------------------
# 2. EDA
# -----------------------------
print("Dataset Info:\n")
print(df.info())

print("\nStatistical Summary:\n")
print(df.describe())

# -----------------------------
# 3. Train-Test Split
# -----------------------------
X = df[['Area', 'Bedrooms']]
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 4. Model Training
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------
# 5. Prediction
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# 6. Evaluation Metrics
# -----------------------------
print("\nEvaluation Metrics:")
print("MSE :", mean_squared_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("MAE :", mean_absolute_error(y_test, y_pred))
print("R2  :", r2_score(y_test, y_pred))

# -----------------------------
# 7. Save Model
# -----------------------------
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel saved as model.pkl")
