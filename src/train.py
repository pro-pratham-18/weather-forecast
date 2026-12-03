import pandas as pd
import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    classification_report
)

# Load dataset
df = pd.read_csv("dataset/weather.csv")

# Convert date column
df["time"] = pd.to_datetime(df["time"])

# Sort data by date
df = df.sort_values("time").reset_index(drop=True)


# Features used for prediction
FEATURES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
    "cloud_cover_mean",
    "pressure_msl_mean"
]


# Convert weather codes into readable categories
def get_weather_condition(code):

    code = int(code)

    if code == 0:
        return "Clear"

    elif code in [1, 2, 3]:
        return "Cloudy"

    elif code in [45, 48]:
        return "Fog"

    elif code in [51, 53, 55, 56, 57,
                  61, 63, 65, 66, 67,
                  80, 81, 82]:
        return "Rain"

    elif code in [71, 73, 75, 77, 85, 86]:
        return "Snow"

    elif code in [95, 96, 99]:
        return "Thunderstorm"

    else:
        return "Other"


# Create target for tomorrow's maximum temperature
df["next_day_temperature"] = df["temperature_2m_max"].shift(-1)

# Create target for tomorrow's weather condition
df["next_day_condition"] = (
    df["weather_code"]
    .shift(-1)
    .map(lambda x: get_weather_condition(x) if pd.notna(x) else np.nan)
)

# Remove rows containing missing values
df.dropna(subset=FEATURES + [
    "next_day_temperature",
    "next_day_condition"
], inplace=True)

# Input features
X = df[FEATURES]

# Targets
y_temperature = df["next_day_temperature"]
y_condition = df["next_day_condition"]


# Chronological train-test split
split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_temp_train = y_temperature.iloc[:split_index]
y_temp_test = y_temperature.iloc[split_index:]

y_condition_train = y_condition.iloc[:split_index]
y_condition_test = y_condition.iloc[split_index:]


# -----------------------------
# MODEL 1: Temperature Prediction
# -----------------------------

temperature_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

temperature_model.fit(X_train, y_temp_train)

temperature_predictions = temperature_model.predict(X_test)


# Evaluate regression model
mae = mean_absolute_error(
    y_temp_test,
    temperature_predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_temp_test,
        temperature_predictions
    )
)

print("\nTemperature Model Evaluation")

print("MAE:", round(mae, 2), "°C")
print("RMSE:", round(rmse, 2), "°C")


# -----------------------------
# MODEL 2: Weather Classification
# -----------------------------

condition_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

condition_model.fit(X_train, y_condition_train)

condition_predictions = condition_model.predict(X_test)


# Evaluate classification model
accuracy = accuracy_score(
    y_condition_test,
    condition_predictions
)

print("\nWeather Condition Model Evaluation")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(classification_report(
    y_condition_test,
    condition_predictions,
    zero_division=0
))


# Save models
os.makedirs("models", exist_ok=True)

joblib.dump(
    temperature_model,
    "models/temperature_model.pkl"
)

joblib.dump(
    condition_model,
    "models/condition_model.pkl"
)

# Save feature order for reference
joblib.dump(
    FEATURES,
    "models/features.pkl"
)

print("\nModels saved successfully!")