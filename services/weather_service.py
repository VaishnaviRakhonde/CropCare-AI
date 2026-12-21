
import requests
import os

API_KEY = os.getenv("OPENWEATHER_API_KEY")

WEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"


def generate_farmer_advisory(
    temperature,
    humidity,
    rainfall,
    wind_speed,
    weather_condition
):
    advisories = []

    condition = weather_condition.lower()

    # 1. Weather condition advisory
    if "thunderstorm" in condition:
        advisories.append(
            "Thunderstorm conditions detected. Avoid field activities during storms and protect crops from possible damage."
        )

    elif "rain" in condition or "drizzle" in condition:
        advisories.append(
            "Rainy conditions detected. Check field drainage and avoid unnecessary irrigation."
        )

    elif "snow" in condition:
        advisories.append(
            "Cold weather conditions detected. Monitor crops for cold damage and protect sensitive plants."
        )

    elif "cloud" in condition:
        advisories.append(
            "Cloudy conditions detected. Monitor crop health and check soil moisture before watering."
        )

    elif "clear" in condition:
        advisories.append(
            "Clear weather detected. Monitor soil moisture and plan irrigation according to crop requirements."
        )

    elif "mist" in condition or "fog" in condition or "haze" in condition:
        advisories.append(
            "Misty or foggy conditions detected. Monitor crop leaves for disease symptoms and maintain suitable field ventilation."
        )

    else:
        advisories.append(
            "Monitor local weather conditions and inspect your crops regularly."
        )

    # 2. Temperature advisory
    if temperature >= 35:
        advisories.append(
            "High temperature detected. Check crops for heat stress and maintain adequate soil moisture."
        )

    elif temperature >= 30:
        advisories.append(
            "Warm conditions detected. Monitor soil moisture and irrigate according to crop requirements."
        )

    elif temperature <= 10:
        advisories.append(
            "Low temperature detected. Monitor sensitive crops for cold stress and take suitable protective measures."
        )

    # 3. Humidity advisory
    if humidity >= 85:
        advisories.append(
            "Very high humidity detected. Monitor leaves for fungal disease symptoms and avoid excessive irrigation."
        )

    elif humidity >= 70:
        advisories.append(
            "High humidity detected. Inspect crops regularly for fungal infections."
        )

    elif humidity <= 30:
        advisories.append(
            "Low humidity detected. Check soil moisture and watch for signs of crop water stress."
        )

    # 4. Rainfall advisory
    if rainfall >= 10:
        advisories.append(
            "Significant recent rainfall detected. Check for waterlogging and ensure proper field drainage."
        )

    elif rainfall > 0:
        advisories.append(
            "Recent rainfall detected. Check soil moisture before deciding whether irrigation is needed."
        )

    # 5. Wind advisory
    if wind_speed >= 10:
        advisories.append(
            "Strong winds detected. Protect vulnerable crops and avoid spraying during unsuitable windy conditions."
        )

    elif wind_speed >= 6:
        advisories.append(
            "Moderate to strong winds detected. Take care when planning pesticide or fertilizer spraying."
        )

    return advisories


def get_weather(city):

    if not API_KEY:
        return {
            "error": "API key is missing. Please configure OPENWEATHER_API_KEY."
        }

    if not city or not city.strip():
        return {
            "error": "Please enter a city name."
        }

    params = {
        "q": city.strip(),
        "appid": API_KEY,
        "units": "metric"
    }

    try:
        response = requests.get(
            WEATHER_URL,
            params=params,
            timeout=15
        )

        if response.status_code != 200:
            try:
                message = response.json().get(
                    "message",
                    "Unknown API error"
                )
            except ValueError:
                message = "Unexpected API response"

            return {
                "error": (
                    f"Weather API error "
                    f"({response.status_code}): {message}"
                )
            }

        data = response.json()

        temperature = data["main"]["temp"]
        humidity = data["main"]["humidity"]
        wind_speed = data.get("wind", {}).get("speed", 0)

        weather_info = data["weather"][0]

        weather_condition = weather_info.get(
            "main", "Unknown"
        )

        weather_description = weather_info.get(
            "description", "Unknown"
        )

        # OpenWeather current-weather rainfall (last 1 hour)
        rainfall = data.get("rain", {}).get("1h", 0)

        # Generate dynamic farmer advisory
        advisories = generate_farmer_advisory(
            temperature=temperature,
            humidity=humidity,
            rainfall=rainfall,
            wind_speed=wind_speed,
            weather_condition=weather_condition
        )

        return {
            "city": data["name"],
            "temperature": temperature,
            "humidity": humidity,
            "weather": weather_description,
            "weather_condition": weather_condition,
            "wind_speed": wind_speed,
            "rainfall": rainfall,

            # Combined advisory for simple template display
            "advisory": " ".join(advisories),

            # Individual advisories for a list-style template
            "advisories": advisories
        }

    except requests.exceptions.Timeout:
        return {
            "error": "Weather API request timed out."
        }

    except requests.exceptions.RequestException:
        return {
            "error": "Check your internet connection."
        }

    except (KeyError, TypeError, ValueError):
        return {
            "error": "Unable to process weather information."
        }
