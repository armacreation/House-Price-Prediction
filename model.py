
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
data = pd.read_csv("Housing.csv")

# Convert yes/no columns into numbers
varlist = [
    'mainroad', 'guestroom', 'basement',
    'hotwaterheating', 'airconditioning', 'prefarea'
]

data[varlist] = data[varlist].apply(
    lambda column: column.map({'yes': 1, 'no': 0})
)

# Convert furnishing status into numeric columns
data = pd.get_dummies(
    data,
    columns=['furnishingstatus'],
    drop_first=True,
    dtype=int
)

# Separate features and target
X = data.drop('price', axis=1)
y = data['price']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=100
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test, predictions)

# Save trained model and feature columns
joblib.dump(model, "house_price_model.pkl")
joblib.dump(X.columns.tolist(), "feature_columns.pkl")

print("Model trained and saved successfully!")
print(f"R2 Score: {r2:.2f}")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
