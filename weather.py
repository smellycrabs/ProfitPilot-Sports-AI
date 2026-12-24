"""Kickoff weather for NFL games, from Open-Meteo (free, no key).

Open-Meteo's free service is for non-commercial use.
"""

from datetime import timedelta, timezone
from zoneinfo import ZoneInfo

import requests

URL = "https://api.open-meteo.com/v1/forecast"
GAME_HOURS = 4

# Home stadium coordinates. Teams with a dome or retractable roof are left out:
# their games are treated as indoors.
STADIUMS = {
    "BAL": (39.278, -76.623), "BUF": (42.774, -78.787), "CAR": (35.226, -80.853),
    "CHI": (41.862, -87.617), "CIN": (39.095, -84.516), "CLE": (41.506, -81.700),
    "DEN": (39.744, -105.020), "GB": (44.501, -88.062), "JAX": (30.324, -81.638),
    "KC": (39.049, -94.484), "MIA": (25.958, -80.239), "NE": (42.091, -71.264),
    "NYG": (40.813, -74.074), "NYJ": (40.813, -74.074), "PHI": (39.901, -75.168),
    "PIT": (40.447, -80.016), "SEA": (47.595, -122.332), "SF": (37.403, -121.970),
    "TB": (27.976, -82.503), "TEN": (36.166, -86.771), "WAS": (38.908, -76.865),
}


def forecast(home, kickoff):
    """{"rain": bool, "wind": mph} for the game window, or None if unknown.

    ``kickoff`` is naive Eastern time, as DraftKings writes it.
    """
    if home not in STADIUMS:
        return {"rain": False, "wind": 0}
    if kickoff is None:
        return None
    latitude, longitude = STADIUMS[home]
    response = requests.get(URL, timeout=15, params={
        "latitude": latitude, "longitude": longitude, "forecast_days": 16,
        "hourly": "rain,showers,precipitation_probability,wind_speed_10m",
        "wind_speed_unit": "mph", "timezone": "GMT",
    })
    response.raise_for_status()
    return summarize(response.json()["hourly"], kickoff)


def summarize(hourly, kickoff):
    """Average the forecast over the hours the game is played."""
    start = kickoff.replace(tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
    start = start.replace(minute=0)
    wanted = {(start + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(GAME_HOURS)}
    rows = [i for i, time in enumerate(hourly["time"]) if time in wanted]
    if not rows:
        return None                                  # beyond the forecast range

    def values(name):
        return [hourly[name][i] or 0 for i in rows]

    amount = sum(values("rain")) + sum(values("showers"))          # millimetres
    chance = sum(values("precipitation_probability")) / len(rows)
    return {"rain": amount >= 0.5 and chance >= 50,
            "wind": round(sum(values("wind_speed_10m")) / len(rows))}
