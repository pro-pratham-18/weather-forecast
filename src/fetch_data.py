import requests
import pandas as pd
from datetime import date, timedelta
import os

# Bhopal coordinates
LATITUDE = 23.2599
LONGITUDE = 77.4126

# API endpoint
URL = "https://archive-api.open-meteo.com/v1/archive"

# Fetch historical data up to 5 days ago
end_date = date.today() - timedelta(days=5)

params = {
    "latitude": LATITUDE,
    "longitude": LONGITUDE,

    "start_date": "2015-01-01",
    "end_date": end_date.isoformat(),

    "daily": [
        "temperature_2m_max",
        "temperature_2m_min",
        "temperature_2m_mean",
        "relative_humidity_2m_mean",
        "precipitation_sum",
        "wind_speed_10m_max",
        "cloud_cover_mean",
        "pressure_msl_mean",
        "weather_code"
    ],

    "timezone": "Asia/Kolkata"
}

print("Fetching historical weather data...")

response = requests.get(URL, params=params, timeout=60)

response.raise_for_status()

data = response.json()

# Convert API response into DataFrame
df = pd.DataFrame(data["daily"])

# Create dataset directory
os.makedirs("dataset", exist_ok=True)

# Save dataset
df.to_csv("dataset/weather.csv", index=False)

print("\nDataset downloaded successfully!")

print("Total records:", len(df))

print("\nFirst five records:")
print(df.head())