from flask import Flask, render_template, jsonify, request
import pandas as pd
import joblib
import requests

from datetime import datetime
from zoneinfo import ZoneInfo

app = Flask(__name__)

# Load trained ML models
temperature_model = joblib.load(
    "models/temperature_model.pkl"
)

condition_model = joblib.load(
    "models/condition_model.pkl"
)

FEATURES = joblib.load("models/features.pkl")


# Open-Meteo API
WEATHER_API = "https://api.open-meteo.com/v1/forecast"


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/predict")
def predict():

    try:

        # Get coordinates from frontend
        latitude = float(request.args.get("lat"))
        longitude = float(request.args.get("lon"))

        if not (-90 <= latitude <= 90):
            return jsonify({"error": "Invalid latitude."}), 400

        if not (-180 <= longitude <= 180):
            return jsonify({"error": "Invalid longitude."}), 400

        # Fetch hourly weather data
        params = {
            "latitude": latitude,
            "longitude": longitude,

            "hourly": [
                "temperature_2m",
                "relative_humidity_2m",
                "precipitation",
                "wind_speed_10m",
                "cloud_cover",
                "pressure_msl"
            ],

            "timezone": "auto",
            "past_days": 1,
            "forecast_days": 2
        }

        response = requests.get(
            WEATHER_API,
            params=params,
            timeout=30
        )

        response.raise_for_status()

        data = response.json()

        hourly = data["hourly"]

        # Get user's local date using API timezone
        local_timezone = ZoneInfo(data["timezone"])

        today = datetime.now(local_timezone).date().isoformat()

        # Collect today's hourly observations/forecasts
        today_data = []

        for i, time in enumerate(hourly["time"]):

            if time.startswith(today):

                today_data.append({
                    "temperature": hourly["temperature_2m"][i],
                    "humidity": hourly["relative_humidity_2m"][i],
                    "precipitation": hourly["precipitation"][i],
                    "wind_speed": hourly["wind_speed_10m"][i],
                    "cloud_cover": hourly["cloud_cover"][i],
                    "pressure": hourly["pressure_msl"][i]
                })

        if not today_data:
            return jsonify({
                "error": "Today's weather data is unavailable."
            }), 503

        # Extract today's weather features
        temperatures = [
            x["temperature"] for x in today_data
            if x["temperature"] is not None
        ]

        humidities = [
            x["humidity"] for x in today_data
            if x["humidity"] is not None
        ]

        precipitations = [
            x["precipitation"] for x in today_data
            if x["precipitation"] is not None
        ]

        wind_speeds = [
            x["wind_speed"] for x in today_data
            if x["wind_speed"] is not None
        ]

        clouds = [
            x["cloud_cover"] for x in today_data
            if x["cloud_cover"] is not None
        ]

        pressures = [
            x["pressure"] for x in today_data
            if x["pressure"] is not None
        ]

        if not all([
            temperatures,
            humidities,
            precipitations,
            wind_speeds,
            clouds,
            pressures
        ]):
            return jsonify({
                "error": "Incomplete weather data received."
            }), 503

        # Prepare input features in the same format
        # used during model training
        input_data = {
            "temperature_2m_max": max(temperatures),
            "temperature_2m_min": min(temperatures),
            "temperature_2m_mean": sum(temperatures) / len(temperatures),

            "relative_humidity_2m_mean":
                sum(humidities) / len(humidities),

            "precipitation_sum": sum(precipitations),

            "wind_speed_10m_max": max(wind_speeds),

            "cloud_cover_mean": sum(clouds) / len(clouds),

            "pressure_msl_mean": sum(pressures) / len(pressures)
        }

        # Convert into DataFrame
        input_df = pd.DataFrame(
            [input_data],
            columns=FEATURES
        )

        # Temperature prediction
        temperature = float(
            temperature_model.predict(input_df)[0]
        )

        # Weather condition prediction
        condition = condition_model.predict(input_df)[0]

        # Classification probability
        probabilities = condition_model.predict_proba(input_df)[0]

        confidence = float(max(probabilities)) * 100

        # Today's weather summary
        current_weather = {
            "temperature": round(
                input_data["temperature_2m_mean"], 1
            ),
            "humidity": round(
                input_data["relative_humidity_2m_mean"], 1
            ),
            "wind_speed": round(
                input_data["wind_speed_10m_max"], 1
            ),
            "cloud_cover": round(
                input_data["cloud_cover_mean"], 1
            )
        }

        return jsonify({

            "current_weather": current_weather,

            "prediction": {
                "temperature": round(temperature, 1),
                "condition": str(condition),
                "confidence": round(confidence, 2)
            },

            "location": {
                "latitude": latitude,
                "longitude": longitude
            },

            "date": today

        })

    except requests.RequestException:
        return jsonify({
            "error": "Unable to connect to the weather service."
        }), 502

    except (KeyError, ValueError, TypeError):
        return jsonify({
            "error": "Unable to process weather data."
        }), 500


if __name__ == "__main__":
    app.run(debug=True)