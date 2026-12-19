"""Flask backend for Tourist Route Optimizer (TSP DAA Demonstration)."""

import os

from flask import Flask, jsonify, render_template, request

from algorithms import (
    MAX_BRUTE_FORCE_LOCATIONS,
    brute_force_tsp,
    held_karp_tsp,
    nearest_neighbour_tsp,
)
from distance import build_distance_matrix, fetch_osrm_road_route
from locations import DEFAULT_CITY, get_all_locations, get_ordered_locations

app = Flask(__name__)

ALGORITHMS = {
    "brute_force": brute_force_tsp,
    "held_karp": held_karp_tsp,
    "nearest_neighbour": nearest_neighbour_tsp,
}


@app.route("/")
def index():
    """Render the single-page Tourist Route Optimizer application."""
    return render_template(
        "index.html",
        city=DEFAULT_CITY,
        locations=get_all_locations(),
        max_brute_force=MAX_BRUTE_FORCE_LOCATIONS,
    )


@app.route("/api/locations", methods=["GET"])
def api_locations():
    """Return default city details and available tourist attractions."""
    return jsonify(
        {
            "city": DEFAULT_CITY,
            "locations": get_all_locations(),
            "max_brute_force": MAX_BRUTE_FORCE_LOCATIONS,
        }
    )


@app.route("/api/distance-matrix", methods=["POST"])
def api_distance_matrix():
    """Generate the Haversine straight-line distance matrix for selected locations."""
    data = request.get_json(silent=True) or {}
    start_id = data.get("start_id", "")
    selected_ids = data.get("selected_ids", [])

    if not isinstance(selected_ids, list):
        return jsonify({"error": "selected_ids must be a list of location IDs."}), 400

    try:
        ordered_locations = get_ordered_locations(start_id, selected_ids)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    if len(ordered_locations) < 2:
        return (
            jsonify(
                {
                    "error": "Please select at least one tourist attraction in addition to the starting point."
                }
            ),
            400,
        )

    matrix = build_distance_matrix(ordered_locations)

    return jsonify(
        {
            "locations": ordered_locations,
            "distance_matrix": matrix,
            "distance_unit": "km",
            "distance_method": "Haversine straight-line distance",
        }
    )


@app.route("/api/optimize", methods=["POST"])
def api_optimize():
    """Execute a selected TSP algorithm on the Haversine distance matrix."""
    data = request.get_json(silent=True) or {}
    algorithm_key = data.get("algorithm", "")
    start_id = data.get("start_id", "")
    selected_ids = data.get("selected_ids", [])

    if algorithm_key not in ALGORITHMS:
        return (
            jsonify(
                {
                    "error": f"Invalid algorithm '{algorithm_key}'. Choose from: {', '.join(ALGORITHMS)}."
                }
            ),
            400,
        )

    if not isinstance(selected_ids, list):
        return jsonify({"error": "selected_ids must be a list of location IDs."}), 400

    try:
        ordered_locations = get_ordered_locations(start_id, selected_ids)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    if len(ordered_locations) < 2:
        return (
            jsonify(
                {
                    "error": "Please select at least one tourist attraction in addition to the starting point."
                }
            ),
            400,
        )

    matrix = build_distance_matrix(ordered_locations)

    try:
        result = ALGORITHMS[algorithm_key](matrix, start_index=0)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    route_indices = result["route_indices"]
    route_stops = [ordered_locations[idx] for idx in route_indices]

    legs = []
    for step_idx in range(len(route_indices) - 1):
        u = route_indices[step_idx]
        v = route_indices[step_idx + 1]
        legs.append(
            {
                "step": step_idx + 1,
                "from": ordered_locations[u]["name"],
                "to": ordered_locations[v]["name"],
                "distance_km": round(matrix[u][v], 3),
            }
        )

    return jsonify(
        {
            "algorithm_key": result["algorithm_key"],
            "algorithm_name": result["algorithm_name"],
            "is_exact": result["is_exact"],
            "time_complexity": result["time_complexity"],
            "locations_visited": len(ordered_locations),
            "total_distance_km": round(result["total_distance"], 2),
            "total_distance_exact_km": result["total_distance"],
            "execution_time_ms": round(result["execution_time_ms"], 4),
            "route_indices": route_indices,
            "route": route_stops,
            "legs": legs,
            "locations": ordered_locations,
            "distance_matrix": matrix,
        }
    )


@app.route("/api/road-route", methods=["POST"])
def api_road_route():
    """Optional endpoint returning OSRM road distance and road polyline geometry."""
    data = request.get_json(silent=True) or {}
    route = data.get("route", [])

    if not isinstance(route, list) or len(route) < 2:
        return jsonify({"available": False, "reason": "Invalid route coordinates."}), 400

    try:
        sanitized_route = [
            {"lat": float(point["lat"]), "lng": float(point["lng"])}
            for point in route
        ]
    except (KeyError, TypeError, ValueError):
        return jsonify({"available": False, "reason": "Malformed coordinate objects."}), 400

    osrm_data = fetch_osrm_road_route(sanitized_route)
    return jsonify(osrm_data)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    app.run(host="127.0.0.1", port=port, debug=True)
