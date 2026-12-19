"""Distance calculation utilities using the Haversine formula and optional OSRM API."""

import json
import math
import urllib.error
import urllib.request

EARTH_RADIUS_KM = 6371.0
OSRM_ROUTE_URL = "https://router.project-osrm.org/route/v1/driving"


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle straight-line distance (in km) between two coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return EARTH_RADIUS_KM * c


def build_distance_matrix(locations: list[dict]) -> list[list[float]]:
    """Build a symmetric N x N Haversine straight-line distance matrix (in km)."""
    n = len(locations)
    matrix = [[0.0] * n for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            dist = haversine_distance(
                locations[i]["lat"],
                locations[i]["lng"],
                locations[j]["lat"],
                locations[j]["lng"],
            )
            matrix[i][j] = dist
            matrix[j][i] = dist

    return matrix


def fetch_osrm_road_route(route_locations: list[dict], timeout: float = 3.0) -> dict:
    """Optionally query the public OSRM server for actual road distance and geometry.

    Note: TSP optimization always uses the Haversine distance matrix. This helper
    provides an optional separate road-distance estimate for real-world context.
    """
    if len(route_locations) < 2:
        return {"available": False, "reason": "At least two points are required."}

    coords_param = ";".join(
        f"{loc['lng']},{loc['lat']}" for loc in route_locations
    )
    url = f"{OSRM_ROUTE_URL}/{coords_param}?overview=full&geometries=geojson"

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "TouristRouteOptimizer-DAA-Demo/1.0"},
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return {
            "available": False,
            "reason": "OSRM road routing service unreachable (offline or rate-limited).",
        }

    if payload.get("code") != "Ok" or not payload.get("routes"):
        return {
            "available": False,
            "reason": "OSRM could not compute a road route for the given coordinates.",
        }

    best_route = payload["routes"][0]
    road_distance_km = best_route["distance"] / 1000.0
    road_duration_min = best_route["duration"] / 60.0

    # Convert GeoJSON [lng, lat] coordinates to Leaflet [lat, lng] pairs
    geojson_coords = best_route.get("geometry", {}).get("coordinates", [])
    leaflet_geometry = [[coord[1], coord[0]] for coord in geojson_coords]

    return {
        "available": True,
        "road_distance_km": round(road_distance_km, 2),
        "road_duration_min": round(road_duration_min, 1),
        "geometry": leaflet_geometry,
    }
