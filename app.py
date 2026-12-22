"""Streamlit Web Application for Tourist Route Optimizer (TSP DAA Demonstration)."""

import html
import json
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from algorithms import (
    MAX_BRUTE_FORCE_LOCATIONS,
    brute_force_tsp,
    held_karp_tsp,
    nearest_neighbour_tsp,
)
from distance import build_distance_matrix, fetch_osrm_road_route
from locations import DEFAULT_CITY, get_all_locations, get_ordered_locations

st.set_page_config(
    page_title="Tourist Route Optimizer | Explore More, Travel Smarter.",
    page_icon="🗺️",
    layout="wide",
)

ALL_LOCATIONS = get_all_locations()
LOCATIONS_BY_ID = {loc["id"]: loc for loc in ALL_LOCATIONS}

ALGORITHMS = {
    "brute_force": brute_force_tsp,
    "held_karp": held_karp_tsp,
    "nearest_neighbour": nearest_neighbour_tsp,
}


def clean_html(raw_html: str) -> str:
    """Strip leading indentation and blank lines so Markdown never treats HTML as a code block."""
    return "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())


def inject_custom_css() -> None:
    """Apply clean light-themed academic styling with blue and green accents."""
    st.markdown(
        clean_html(
            """
            <style>
            .block-container {
                padding-top: 1.4rem;
                padding-bottom: 2.5rem;
                max-width: 1340px;
            }
            [data-testid="stColumn"] {
                min-width: 0 !important;
            }
            .hero-banner {
                background: linear-gradient(135deg, #1e3a8a 0%, #1d4ed8 55%, #047857 100%);
                color: #ffffff;
                padding: 20px 26px;
                border-radius: 12px;
                display: flex;
                align-items: center;
                justify-content: space-between;
                flex-wrap: wrap;
                gap: 14px;
                margin-bottom: 20px;
                box-shadow: 0 3px 12px rgba(15, 23, 42, 0.12);
            }
            .hero-badge {
                display: inline-block;
                font-size: 0.74rem;
                font-weight: 700;
                letter-spacing: 0.04em;
                text-transform: uppercase;
                background: rgba(255, 255, 255, 0.18);
                padding: 3px 10px;
                border-radius: 999px;
                margin-bottom: 5px;
            }
            .hero-banner h1 {
                margin: 0;
                font-size: 1.85rem;
                font-weight: 700;
                color: #ffffff !important;
                line-height: 1.2;
            }
            .hero-tagline {
                margin: 4px 0 0;
                font-size: 1rem;
                color: #dbeafe;
            }
            .city-pill {
                display: inline-flex;
                align-items: center;
                gap: 8px;
                background: rgba(255, 255, 255, 0.15);
                border: 1px solid rgba(255, 255, 255, 0.3);
                padding: 8px 15px;
                border-radius: 999px;
                font-size: 0.9rem;
                color: #ffffff;
            }
            .city-dot {
                width: 9px;
                height: 9px;
                border-radius: 50%;
                background: #34d399;
                display: inline-block;
                box-shadow: 0 0 0 3px rgba(52, 211, 153, 0.3);
            }
            .section-card {
                background: #ffffff;
                border: 1px solid #dbe3ee;
                border-radius: 10px;
                padding: 18px 20px;
                margin-bottom: 18px;
                box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
            }
            .section-title {
                margin: 0 0 4px 0;
                font-size: 1.12rem;
                font-weight: 700;
                color: #0f172a;
            }
            .section-sub {
                margin: 0 0 14px 0;
                font-size: 0.85rem;
                color: #64748b;
            }
            .info-callout {
                background: #f8fafc;
                border-left: 3.5px solid #1d4ed8;
                padding: 10px 12px;
                border-radius: 4px;
                font-size: 0.84rem;
                color: #334155;
                margin-bottom: 12px;
            }
            .metrics-row {
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 12px;
                margin: 12px 0 16px;
            }
            .matrix-stats-row {
                display: grid;
                grid-template-columns: repeat(3, 1fr);
                gap: 12px;
                margin: 10px 0 14px;
            }
            @media (max-width: 900px) {
                .metrics-row, .matrix-stats-row {
                    grid-template-columns: repeat(2, 1fr);
                }
            }
            .metric-tile {
                background: #f8fafc;
                border: 1px solid #dbe3ee;
                border-radius: 8px;
                padding: 12px 14px;
            }
            .metric-label {
                font-size: 0.74rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.03em;
                color: #64748b;
            }
            .metric-val {
                font-size: 1.25rem;
                font-weight: 700;
                color: #0f172a;
                margin: 4px 0 2px;
            }
            .metric-val.road {
                color: #0369a1;
            }
            .metric-note {
                font-size: 0.75rem;
                color: #64748b;
            }
            .algo-pill {
                display: inline-block;
                font-size: 0.78rem;
                font-weight: 700;
                padding: 4px 11px;
                border-radius: 999px;
            }
            .algo-pill.exact {
                background: #ecfdf5;
                color: #047857;
                border: 1px solid #6ee7b7;
            }
            .algo-pill.heuristic {
                background: #eff6ff;
                color: #1d4ed8;
                border: 1px solid #bfdbfe;
            }
            .route-flow {
                display: flex;
                flex-wrap: wrap;
                align-items: center;
                gap: 8px;
                margin-top: 8px;
            }
            .stop-chip {
                display: inline-flex;
                align-items: center;
                gap: 7px;
                background: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 999px;
                padding: 5px 12px 5px 6px;
                font-size: 0.86rem;
                font-weight: 600;
                color: #0f172a;
            }
            .stop-chip.start-chip {
                background: #ecfdf5;
                border-color: #6ee7b7;
                color: #065f46;
            }
            .stop-num {
                display: inline-flex;
                align-items: center;
                justify-content: center;
                width: 22px;
                height: 22px;
                border-radius: 50%;
                background: #1d4ed8;
                color: #ffffff;
                font-size: 0.74rem;
                font-weight: 700;
            }
            .stop-chip.start-chip .stop-num {
                background: #059669;
            }
            .leg-arrow {
                display: inline-flex;
                flex-direction: column;
                align-items: center;
                font-size: 0.72rem;
                color: #64748b;
                line-height: 1.1;
            }
            .leg-km {
                font-size: 0.68rem;
                font-weight: 600;
                color: #1d4ed8;
            }
            .daa-table {
                width: 100%;
                border-collapse: collapse;
                font-size: 0.9rem;
            }
            .daa-table th, .daa-table td {
                padding: 10px 12px;
                text-align: left;
                border-bottom: 1px solid #e2e8f0;
            }
            .daa-table th {
                background: #f8fafc;
                font-size: 0.78rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.03em;
                color: #475569;
            }
            .daa-table tr.optimal-row {
                background-color: #ecfdf5;
            }
            .daa-table tr.optimal-row td:first-child {
                box-shadow: inset 4px 0 0 #059669;
            }
            .opt-badge {
                display: inline-block;
                margin-left: 8px;
                font-size: 0.72rem;
                font-weight: 700;
                color: #065f46;
                background: #a7f3d0;
                padding: 2px 8px;
                border-radius: 999px;
            }
            .comp-tag {
                display: inline-block;
                margin-left: 6px;
                font-size: 0.75rem;
                color: #64748b;
                background: #f1f5f9;
                padding: 1px 6px;
                border-radius: 4px;
                font-weight: 500;
            }
            .gap-tag {
                display: inline-block;
                margin-left: 6px;
                font-size: 0.76rem;
                color: #b45309;
                font-weight: 600;
            }
            </style>
            """
        ),
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Initialize Streamlit session state defaults."""
    if "start_id" not in st.session_state:
        st.session_state.start_id = ALL_LOCATIONS[0]["id"]

    for loc in ALL_LOCATIONS:
        key = f"chk_{loc['id']}"
        if key not in st.session_state:
            st.session_state[key] = True

    st.session_state[f"chk_{st.session_state.start_id}"] = True

    if "comparison_results" not in st.session_state:
        st.session_state.comparison_results = {
            "brute_force": None,
            "held_karp": None,
            "nearest_neighbour": None,
        }
    if "active_algo" not in st.session_state:
        st.session_state.active_algo = None
    if "matrix_visible" not in st.session_state:
        st.session_state.matrix_visible = False
    if "last_action" not in st.session_state:
        st.session_state.last_action = None
    if "road_cache" not in st.session_state:
        st.session_state.road_cache = {}
    if "selection_sig" not in st.session_state:
        st.session_state.selection_sig = None


def on_start_change() -> None:
    """Ensure newly chosen starting location is checked."""
    start_id = st.session_state.start_id
    st.session_state[f"chk_{start_id}"] = True


def select_all_attractions() -> None:
    """Check all tourist attractions."""
    for loc in ALL_LOCATIONS:
        st.session_state[f"chk_{loc['id']}"] = True


def clear_attractions() -> None:
    """Uncheck all tourist attractions except the active starting location."""
    start_id = st.session_state.start_id
    for loc in ALL_LOCATIONS:
        st.session_state[f"chk_{loc['id']}"] = loc["id"] == start_id


def execute_tsp_algorithm(
    algo_key: str,
    ordered_locations: list[dict],
    matrix: list[list[float]],
) -> dict:
    """Run one TSP algorithm on the shared Haversine distance matrix and enrich output."""
    raw = ALGORITHMS[algo_key](matrix, start_index=0)
    route_indices = raw["route_indices"]
    route_stops = [ordered_locations[i] for i in route_indices]

    legs = []
    for idx in range(len(route_indices) - 1):
        u = route_indices[idx]
        v = route_indices[idx + 1]
        legs.append(
            {
                "step": idx + 1,
                "from": ordered_locations[u]["name"],
                "to": ordered_locations[v]["name"],
                "distance_km": round(matrix[u][v], 3),
            }
        )

    route_key = tuple(loc["id"] for loc in route_stops)
    if route_key not in st.session_state.road_cache:
        st.session_state.road_cache[route_key] = fetch_osrm_road_route(route_stops)
    osrm_info = st.session_state.road_cache[route_key]

    return {
        "algorithm_key": raw["algorithm_key"],
        "algorithm_name": raw["algorithm_name"],
        "is_exact": raw["is_exact"],
        "time_complexity": raw["time_complexity"],
        "locations_visited": len(ordered_locations),
        "total_distance_km": round(raw["total_distance"], 2),
        "total_distance_exact_km": raw["total_distance"],
        "execution_time_ms": round(raw["execution_time_ms"], 4),
        "route_indices": route_indices,
        "route": route_stops,
        "legs": legs,
        "osrm": osrm_info,
    }


def build_leaflet_map_html(
    ordered_locations: list[dict],
    active_result: dict | None,
    matrix: list[list[float]] | None = None,
    show_matrix_graph: bool = False,
) -> str:
    """Generate an interactive Leaflet.js + OpenStreetMap HTML component."""
    payload = json.dumps(
        {
            "city": DEFAULT_CITY,
            "locations": ordered_locations,
            "result": active_result,
            "matrix": matrix if show_matrix_graph else None,
            "showMatrixGraph": show_matrix_graph,
        }
    )

    return f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="utf-8" />
        <link
            rel="stylesheet"
            href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
            integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY="
            crossorigin=""
        />
        <style>
            * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
            body {{ margin: 0; padding: 0; background: #ffffff; color: #0f172a; }}
            .map-wrap {{
                border: 1px solid #dbe3ee;
                border-radius: 10px;
                padding: 12px 14px;
                background: #ffffff;
            }}
            .map-top {{
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 10px;
                margin-bottom: 10px;
                flex-wrap: wrap;
            }}
            .map-title {{ margin: 0; font-size: 1.05rem; font-weight: 700; color: #0f172a; }}
            .map-sub {{ margin: 2px 0 0; font-size: 0.82rem; color: #64748b; }}
            .controls {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
            .mode-switch {{
                display: inline-flex;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                overflow: hidden;
            }}
            .mode-btn {{
                background: #ffffff;
                border: none;
                padding: 5px 10px;
                font-size: 0.76rem;
                font-weight: 600;
                color: #475569;
                cursor: pointer;
            }}
            .mode-btn + .mode-btn {{ border-left: 1px solid #cbd5e1; }}
            .mode-btn.active {{ background: #1d4ed8; color: #ffffff; }}
            .lbl-toggle {{
                display: inline-flex;
                align-items: center;
                gap: 5px;
                font-size: 0.8rem;
                color: #475569;
                cursor: pointer;
                user-select: none;
            }}
            #map {{
                width: 100%;
                height: 405px;
                border-radius: 8px;
                border: 1px solid #dbe3ee;
            }}
            .legend {{
                display: flex;
                align-items: center;
                gap: 16px;
                margin-top: 9px;
                font-size: 0.79rem;
                color: #475569;
                flex-wrap: wrap;
            }}
            .leg-item {{ display: inline-flex; align-items: center; gap: 6px; }}
            .dot {{ width: 12px; height: 12px; border-radius: 50%; display: inline-block; }}
            .dot.start {{ background: #059669; border: 2px solid #fff; box-shadow: 0 0 0 1px #059669; }}
            .dot.stop {{ background: #1d4ed8; border: 2px solid #fff; box-shadow: 0 0 0 1px #1d4ed8; }}
            .line-swatch {{ width: 22px; height: 3.5px; background: #1d4ed8; display: inline-block; border-radius: 2px; }}
            .tsp-marker {{
                display: flex;
                align-items: center;
                justify-content: center;
                width: 28px;
                height: 28px;
                border-radius: 50%;
                background: #1d4ed8;
                color: #ffffff;
                font-weight: 700;
                font-size: 0.78rem;
                border: 2.5px solid #ffffff;
                box-shadow: 0 2px 6px rgba(15, 23, 42, 0.35);
            }}
            .tsp-marker.start {{
                background: #059669;
                width: 32px;
                height: 32px;
                font-size: 0.84rem;
            }}
            .leaflet-tooltip.loc-tip {{
                background: rgba(255, 255, 255, 0.96);
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                color: #0f172a;
                font-weight: 600;
                font-size: 11px;
                padding: 2px 6px;
                box-shadow: 0 1px 4px rgba(15, 23, 42, 0.14);
            }}
            .hide-labels .leaflet-tooltip.loc-tip {{ display: none; }}
        </style>
    </head>
    <body>
        <div class="map-wrap">
            <div class="map-top">
                <div>
                    <h3 class="map-title">Interactive Route Map (Mysuru)</h3>
                    <p class="map-sub" id="status-sub"></p>
                </div>
                <div class="controls">
                    <div class="mode-switch" id="mode-switch" style="display:none;">
                        <button type="button" class="mode-btn active" id="btn-straight">Straight-Line (TSP)</button>
                        <button type="button" class="mode-btn" id="btn-road">Road Preview (OSRM)</button>
                    </div>
                    <label class="lbl-toggle">
                        <input type="checkbox" id="chk-labels" checked />
                        <span>Show Names</span>
                    </label>
                </div>
            </div>
            <div id="map"></div>
            <div class="legend">
                <span class="leg-item"><span class="dot start"></span> Starting Point</span>
                <span class="leg-item"><span class="dot stop"></span> Selected Attraction</span>
                <span class="leg-item"><span class="line-swatch" id="legend-swatch"></span> <span id="legend-line-text">Calculated TSP Tour</span></span>
            </div>
        </div>

        <script
            src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
            integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo="
            crossorigin=""
        ></script>
        <script>
            const DATA = {payload};
            const LABEL_DIRS = {{
                mysore_palace: "top",
                jaganmohan_palace: "left",
                mysuru_zoo: "bottom",
                karanji_lake: "right",
                lalitha_mahal_palace: "right",
                st_philomenas_church: "top",
                chamundi_hills: "bottom",
                brindavan_gardens: "top"
            }};
            const COLORS = {{
                brute_force: "#1d4ed8",
                held_karp: "#059669",
                nearest_neighbour: "#0369a1"
            }};

            const mapEl = document.getElementById("map");
            const statusSub = document.getElementById("status-sub");
            const modeSwitch = document.getElementById("mode-switch");
            const btnStraight = document.getElementById("btn-straight");
            const btnRoad = document.getElementById("btn-road");
            const chkLabels = document.getElementById("chk-labels");
            const legendSwatch = document.getElementById("legend-swatch");
            const legendLineText = document.getElementById("legend-line-text");

            const map = L.map("map").setView(DATA.city.center, DATA.city.zoom);
            L.tileLayer("https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png", {{
                maxZoom: 19,
                attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
            }}).addTo(map);

            const markersLayer = L.layerGroup().addTo(map);
            const routeLayer = L.layerGroup().addTo(map);
            let pathMode = "straight";

            function makeIcon(text, isStart) {{
                return L.divIcon({{
                    className: "",
                    html: `<div class="tsp-marker${{isStart ? ' start' : ''}}">${{text}}</div>`,
                    iconSize: isStart ? [32, 32] : [28, 28],
                    iconAnchor: isStart ? [16, 16] : [14, 14],
                    popupAnchor: [0, -14]
                }});
            }}

            function drawPolyline(result, color) {{
                routeLayer.clearLayers();
                const straightCoords = result.route.map(p => [p.lat, p.lng]);
                const osrm = result.osrm || {{}};

                if (pathMode === "road" && osrm.available && osrm.geometry && osrm.geometry.length > 1) {{
                    L.polyline(straightCoords, {{
                        color: "#94a3b8",
                        weight: 2,
                        dashArray: "6, 6",
                        opacity: 0.7
                    }}).addTo(routeLayer);
                    L.polyline(osrm.geometry, {{
                        color: color,
                        weight: 4.5,
                        opacity: 0.92
                    }}).addTo(routeLayer);
                }} else {{
                    L.polyline(straightCoords, {{
                        color: color,
                        weight: 4,
                        opacity: 0.92
                    }}).addTo(routeLayer);

                    for (let i = 0; i < straightCoords.length - 1; i++) {{
                        const p1 = straightCoords[i];
                        const p2 = straightCoords[i + 1];
                        const mid = [(p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2];
                        const leg = result.legs[i];
                        const dot = L.circleMarker(mid, {{
                            radius: 4,
                            color: "#ffffff",
                            weight: 1.5,
                            fillColor: color,
                            fillOpacity: 1
                        }});
                        if (leg) {{
                            dot.bindTooltip(
                                `Leg ${{leg.step}}: ${{leg.from}} → ${{leg.to}} (${{leg.distance_km.toFixed(2)}} km)`,
                                {{ direction: "top" }}
                            );
                        }}
                        dot.addTo(routeLayer);
                    }}
                }}
            }}

            function drawMatrixGraph(locations, matrix) {{
                routeLayer.clearLayers();
                const n = locations.length;
                for (let i = 0; i < n; i++) {{
                    for (let j = i + 1; j < n; j++) {{
                        const edge = L.polyline(
                            [[locations[i].lat, locations[i].lng], [locations[j].lat, locations[j].lng]],
                            {{
                                color: "#3b82f6",
                                weight: 1.8,
                                dashArray: "5, 5",
                                opacity: 0.55
                            }}
                        );
                        edge.bindTooltip(
                            `${{locations[i].name}} ↔ ${{locations[j].name}}: ${{matrix[i][j].toFixed(2)}} km`,
                            {{ sticky: true }}
                        );
                        edge.addTo(routeLayer);
                    }}
                }}
            }}

            const bounds = [];
            if (DATA.result && !DATA.showMatrixGraph) {{
                const res = DATA.result;
                const color = COLORS[res.algorithm_key] || "#1d4ed8";
                legendSwatch.style.background = color;
                legendLineText.textContent = "Calculated TSP Tour";
                statusSub.textContent = `${{res.algorithm_name}}: ${{res.total_distance_km.toFixed(2)}} km Haversine tour across ${{res.locations_visited}} locations.`;

                const uniqueStops = res.route.slice(0, res.route.length - 1);
                uniqueStops.forEach((loc, idx) => {{
                    const isStart = idx === 0;
                    const step = idx + 1;
                    const marker = L.marker([loc.lat, loc.lng], {{
                        icon: makeIcon(step, isStart),
                        zIndexOffset: isStart ? 1000 : 100
                    }});
                    marker.bindTooltip(`${{step}}. ${{loc.name}}`, {{
                        permanent: true,
                        direction: LABEL_DIRS[loc.id] || "top",
                        className: "loc-tip",
                        offset: [0, -10]
                    }});
                    const role = isStart ? "Stop 1 (Start) & Final Return" : `Stop ${{step}} of ${{uniqueStops.length}}`;
                    marker.bindPopup(
                        `<strong>${{step}}. ${{loc.name}}</strong><br><em>${{role}}</em><br><small>${{loc.description}}</small><br><small>${{loc.lat.toFixed(4)}}° N, ${{loc.lng.toFixed(4)}}° E</small>`
                    );
                    marker.addTo(markersLayer);
                    bounds.push([loc.lat, loc.lng]);
                }});

                if (res.osrm && res.osrm.available) {{
                    modeSwitch.style.display = "inline-flex";
                }}
                drawPolyline(res, color);
            }} else {{
                const n = DATA.locations.length;
                if (DATA.showMatrixGraph && DATA.matrix && n >= 2) {{
                    const pairCount = (n * (n - 1)) / 2;
                    legendSwatch.style.background = "#3b82f6";
                    legendLineText.textContent = "Pairwise Haversine Matrix Edges";
                    statusSub.textContent = `Distance Matrix Graph (K_${{n}}): Showing all ${{pairCount}} pairwise straight-line Haversine connections. Hover any edge for distance.`;
                    drawMatrixGraph(DATA.locations, DATA.matrix);
                }} else {{
                    statusSub.textContent = "Showing selected tourist attractions. Generate the distance matrix or run an algorithm on the left.";
                }}

                DATA.locations.forEach((loc, idx) => {{
                    const isStart = idx === 0;
                    const badge = DATA.showMatrixGraph ? String(idx + 1) : (isStart ? "S" : "•");
                    const labelText = DATA.showMatrixGraph ? `${{idx + 1}}. ${{loc.name}}` : loc.name;
                    const marker = L.marker([loc.lat, loc.lng], {{
                        icon: makeIcon(badge, isStart),
                        zIndexOffset: isStart ? 1000 : 100
                    }});
                    marker.bindTooltip(labelText, {{
                        permanent: true,
                        direction: LABEL_DIRS[loc.id] || "top",
                        className: "loc-tip",
                        offset: [0, -10]
                    }});
                    marker.bindPopup(
                        `<strong>${{labelText}}</strong><br>${{isStart ? '<em>Starting & Ending Point (Matrix Index 1)</em><br>' : ''}}<small>${{loc.description}}</small><br><small>${{loc.lat.toFixed(4)}}° N, ${{loc.lng.toFixed(4)}}° E</small>`
                    );
                    marker.addTo(markersLayer);
                    bounds.push([loc.lat, loc.lng]);
                }});
            }}

            if (bounds.length > 1) {{
                map.fitBounds(bounds, {{ padding: [38, 38] }});
            }} else if (bounds.length === 1) {{
                map.setView(bounds[0], 14);
            }}

            chkLabels.addEventListener("change", () => {{
                if (chkLabels.checked) mapEl.classList.remove("hide-labels");
                else mapEl.classList.add("hide-labels");
            }});

            btnStraight.addEventListener("click", () => {{
                if (!DATA.result) return;
                pathMode = "straight";
                btnStraight.classList.add("active");
                btnRoad.classList.remove("active");
                drawPolyline(DATA.result, COLORS[DATA.result.algorithm_key] || "#1d4ed8");
            }});

            btnRoad.addEventListener("click", () => {{
                if (!DATA.result) return;
                pathMode = "road";
                btnRoad.classList.add("active");
                btnStraight.classList.remove("active");
                drawPolyline(DATA.result, COLORS[DATA.result.algorithm_key] || "#1d4ed8");
            }});
        </script>
    </body>
    </html>
    """


def render_results_section(active_result: dict | None) -> None:
    """Render Section 4: Optimization Results."""
    if not active_result:
        st.markdown(
            clean_html(
                """
                <div class="section-card">
                    <h3 class="section-title">Optimization Results</h3>
                    <p class="section-sub">Select your starting point and tourist attractions, then run any TSP algorithm to view the optimized visiting order, distance, and execution time.</p>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        return

    pill_cls = "exact" if active_result["is_exact"] else "heuristic"
    pill_label = "Exact Optimal" if active_result["is_exact"] else "Greedy Heuristic"

    osrm = active_result.get("osrm") or {}
    if osrm.get("available"):
        road_val = f"{osrm['road_distance_km']:.2f} km"
        road_note = f"~{round(osrm['road_duration_min'])} min drive (OSRM)"
    else:
        road_val = "N/A"
        road_note = "Offline — Haversine straight-line used"

    chips_html = []
    route = active_result["route"]
    legs = active_result["legs"]
    for idx, loc in enumerate(route):
        is_endpoint = idx == 0 or idx == len(route) - 1
        chip_cls = "stop-chip start-chip" if is_endpoint else "stop-chip"
        badge = "↺" if idx == len(route) - 1 else str(idx + 1)
        suffix = " (Start)" if idx == 0 else " (Return)" if idx == len(route) - 1 else ""
        safe_name = html.escape(loc["name"] + suffix)
        chips_html.append(
            f'<div class="{chip_cls}"><span class="stop-num">{badge}</span><span>{safe_name}</span></div>'
        )
        if idx < len(route) - 1:
            leg_km = f"{legs[idx]['distance_km']:.2f} km"
            chips_html.append(
                f'<div class="leg-arrow"><span class="leg-km">{leg_km}</span><span>&rarr;</span></div>'
            )

    sequence_str = "".join(chips_html)

    st.markdown(
        clean_html(
            f"""
            <div class="section-card">
                <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;">
                    <h3 class="section-title" style="margin:0;">Optimization Results</h3>
                    <span class="algo-pill {pill_cls}">{html.escape(active_result['algorithm_name'])} &bull; {pill_label}</span>
                </div>
                <div class="metrics-row">
                    <div class="metric-tile">
                        <div class="metric-label">Total Distance (Haversine)</div>
                        <div class="metric-val">{active_result['total_distance_km']:.2f} km</div>
                        <div class="metric-note">Straight-line great-circle distance</div>
                    </div>
                    <div class="metric-tile">
                        <div class="metric-label">Execution Time</div>
                        <div class="metric-val">{active_result['execution_time_ms']:.4f} ms</div>
                        <div class="metric-note">Complexity: {html.escape(active_result['time_complexity'])}</div>
                    </div>
                    <div class="metric-tile">
                        <div class="metric-label">Locations Visited</div>
                        <div class="metric-val">{active_result['locations_visited']}</div>
                        <div class="metric-note">Visits each once &amp; returns to start</div>
                    </div>
                    <div class="metric-tile">
                        <div class="metric-label">Est. Road Distance (OSRM)</div>
                        <div class="metric-val road">{road_val}</div>
                        <div class="metric-note">{html.escape(road_note)}</div>
                    </div>
                </div>
                <div style="font-size:0.9rem;font-weight:700;color:#334155;">Optimized Visiting Sequence</div>
                <div class="route-flow">{sequence_str}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_comparison_section(comparison_results: dict) -> None:
    """Render Section 6: Algorithm Comparison table highlighting exact optimal results."""
    exact_benchmark = None
    for exact_key in ("brute_force", "held_karp"):
        res = comparison_results.get(exact_key)
        if res is not None:
            d = res["total_distance_exact_km"]
            if exact_benchmark is None or d < exact_benchmark:
                exact_benchmark = d

    rows_meta = [
        ("brute_force", "Brute Force", "O((n − 1)!)"),
        ("held_karp", "Held-Karp", "O(n² · 2ⁿ)"),
        ("nearest_neighbour", "Nearest Neighbour", "O(n²)"),
    ]

    tr_list = []
    for key, label, comp in rows_meta:
        data = comparison_results.get(key)
        if data is None:
            tr_list.append(
                f'<tr><td><strong>{label}</strong><span class="comp-tag">{comp}</span></td>'
                f"<td>&mdash;</td><td>&mdash;</td></tr>"
            )
            continue

        matches_exact = (
            exact_benchmark is not None
            and abs(data["total_distance_exact_km"] - exact_benchmark) < 1e-6
        )
        row_cls = ' class="optimal-row"' if (data["is_exact"] and matches_exact) else ""

        if data["is_exact"] and matches_exact:
            dist_html = f'<strong>{data["total_distance_km"]:.2f} km</strong><span class="opt-badge">Exact Optimal</span>'
        elif not data["is_exact"] and matches_exact:
            dist_html = f'<strong>{data["total_distance_km"]:.2f} km</strong><span class="opt-badge">Matches Optimal</span>'
        elif exact_benchmark is not None:
            diff_km = data["total_distance_exact_km"] - exact_benchmark
            pct = (diff_km / exact_benchmark * 100.0) if exact_benchmark > 0 else 0.0
            dist_html = f'{data["total_distance_km"]:.2f} km<span class="gap-tag">(+{diff_km:.2f} km / +{pct:.1f}%)</span>'
        else:
            dist_html = f'{data["total_distance_km"]:.2f} km'

        time_html = f'{data["execution_time_ms"]:.4f} ms'
        tr_list.append(
            f"<tr{row_cls}>"
            f'<td><strong>{label}</strong><span class="comp-tag">{comp}</span></td>'
            f"<td>{dist_html}</td>"
            f"<td>{time_html}</td>"
            f"</tr>"
        )

    rows_joined = "".join(tr_list)
    st.markdown(
        clean_html(
            f"""
            <div class="section-card">
                <h3 class="section-title">Algorithm Comparison</h3>
                <p class="section-sub">All three algorithms execute on the identical Haversine distance matrix for the active attraction selection.</p>
                <table class="daa-table">
                    <thead>
                        <tr>
                            <th>Algorithm</th>
                            <th>Total Distance (Haversine)</th>
                            <th>Execution Time</th>
                        </tr>
                    </thead>
                    <tbody>{rows_joined}</tbody>
                </table>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_distance_matrix_section(ordered_locations: list[dict], matrix: list[list[float]]) -> None:
    """Render the symmetric N x N Haversine distance matrix using an interactive DataFrame."""
    n = len(ordered_locations)
    pair_count = n * (n - 1) // 2

    min_pair = None
    max_pair = None
    for i in range(n):
        for j in range(i + 1, n):
            d = matrix[i][j]
            pair_info = (d, ordered_locations[i]["name"], ordered_locations[j]["name"])
            if min_pair is None or d < min_pair[0]:
                min_pair = pair_info
            if max_pair is None or d > max_pair[0]:
                max_pair = pair_info

    row_labels = [
        f"{idx + 1}. {loc['name']}{' (Start)' if idx == 0 else ''}"
        for idx, loc in enumerate(ordered_locations)
    ]
    col_labels = [
        f"{idx + 1}. {loc['name']}"
        for idx, loc in enumerate(ordered_locations)
    ]

    df = pd.DataFrame(
        [[round(val, 2) for val in row] for row in matrix],
        index=row_labels,
        columns=col_labels,
    )
    df.index.name = "From / To"

    col_cfg = {
        col: st.column_config.NumberColumn(col, format="%.2f km")
        for col in col_labels
    }

    with st.container(border=True):
        st.markdown(
            clean_html(
                f"""
                <div>
                    <h3 class="section-title">Haversine Distance Matrix (km)</h3>
                    <p class="section-sub" style="margin-bottom:8px;">
                        Symmetric straight-line (great-circle) geographical distances in kilometers calculated via the Haversine formula &mdash; not actual driving road distances.
                    </p>
                    <div class="matrix-stats-row">
                        <div class="metric-tile">
                            <div class="metric-label">Matrix Dimensions</div>
                            <div class="metric-val">{n} &times; {n}</div>
                            <div class="metric-note">{pair_count} unique attraction pairs</div>
                        </div>
                        <div class="metric-tile">
                            <div class="metric-label">Closest Pair</div>
                            <div class="metric-val">{min_pair[0]:.2f} km</div>
                            <div class="metric-note">{html.escape(min_pair[1])} &harr; {html.escape(min_pair[2])}</div>
                        </div>
                        <div class="metric-tile">
                            <div class="metric-label">Farthest Pair</div>
                            <div class="metric-val">{max_pair[0]:.2f} km</div>
                            <div class="metric-note">{html.escape(max_pair[1])} &harr; {html.escape(max_pair[2])}</div>
                        </div>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        st.dataframe(df, width="stretch", column_config=col_cfg)


def main() -> None:
    inject_custom_css()
    init_session_state()

    # Section 1: Header
    st.markdown(
        clean_html(
            f"""
            <div class="hero-banner">
                <div>
                    <div class="hero-badge">DAA Demonstration &bull; Travelling Salesman Problem (TSP)</div>
                    <h1>Tourist Route Optimizer</h1>
                    <p class="hero-tagline">Explore More, Travel Smarter.</p>
                </div>
                <div class="city-pill">
                    <span class="city-dot"></span>
                    <span>Default City: <strong>{html.escape(DEFAULT_CITY['name'])}</strong> ({html.escape(DEFAULT_CITY['state'])})</span>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    col_controls, col_workspace = st.columns([1.05, 2.15], gap="medium")

    with col_controls:
        # Section 2: Location Selection
        with st.container(border=True):
            st.markdown("#### 1. Location Selection")
            st.text_input(
                "Destination City",
                value=f"{DEFAULT_CITY['name']}, {DEFAULT_CITY['state']}",
                disabled=True,
            )

            st.selectbox(
                "Starting & Ending Location",
                options=[loc["id"] for loc in ALL_LOCATIONS],
                format_func=lambda loc_id: LOCATIONS_BY_ID[loc_id]["name"],
                key="start_id",
                on_change=on_start_change,
            )

            active_start_id = st.session_state.start_id
            st.session_state[f"chk_{active_start_id}"] = True

            act_col1, act_col2 = st.columns(2)
            with act_col1:
                st.button("Select All", width="stretch", on_click=select_all_attractions)
            with act_col2:
                st.button("Clear", width="stretch", on_click=clear_attractions)

            st.caption("Select Tourist Attractions to Visit:")
            for loc in ALL_LOCATIONS:
                is_start = loc["id"] == active_start_id
                label = (
                    f"{loc['name']}  🟢 (Start / Return)"
                    if is_start
                    else f"{loc['name']} ({loc['lat']:.4f}°N, {loc['lng']:.4f}°E)"
                )
                st.checkbox(
                    label,
                    key=f"chk_{loc['id']}",
                    disabled=is_start,
                )

            selected_ids = [
                loc["id"]
                for loc in ALL_LOCATIONS
                if loc["id"] == active_start_id or st.session_state.get(f"chk_{loc['id']}", False)
            ]
            st.info(f"**{len(selected_ids)} of {len(ALL_LOCATIONS)}** locations selected.")

        # Reset stored outputs if user changed start point or checkboxes
        current_sig = (active_start_id, tuple(selected_ids))
        if st.session_state.selection_sig != current_sig:
            st.session_state.selection_sig = current_sig
            st.session_state.comparison_results = {
                "brute_force": None,
                "held_karp": None,
                "nearest_neighbour": None,
            }
            st.session_state.active_algo = None
            st.session_state.matrix_visible = False
            st.session_state.last_action = None

        # Section 3: Optimization
        with st.container(border=True):
            st.markdown("#### 2. Optimization")
            st.markdown(
                clean_html(
                    """
                    <div class="info-callout">
                        <strong>Distance Model:</strong> Haversine straight-line distance (km), not actual road distance. All 3 TSP algorithms use the identical distance matrix.
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

            btn_matrix = st.button("Generate Distance Matrix", width="stretch")
            btn_bf = st.button(
                f"Run Brute Force  •  O((n−1)!) [Max {MAX_BRUTE_FORCE_LOCATIONS}]",
                type="primary",
                width="stretch",
            )
            btn_hk = st.button(
                "Run Held-Karp (DP)  •  O(n² · 2ⁿ)",
                type="primary",
                width="stretch",
            )
            btn_nn = st.button(
                "Run Nearest Neighbour  •  O(n²)",
                type="primary",
                width="stretch",
            )
            btn_all = st.button("Run All 3 & Compare", width="stretch")

            ordered_locations = get_ordered_locations(active_start_id, selected_ids)
            matrix = build_distance_matrix(ordered_locations) if len(ordered_locations) >= 2 else []

            if any([btn_matrix, btn_bf, btn_hk, btn_nn, btn_all]):
                if len(ordered_locations) < 2:
                    st.error("Please select at least one tourist attraction in addition to the starting location.")
                else:
                    st.session_state.matrix_visible = True
                    try:
                        if btn_matrix:
                            st.session_state.last_action = "matrix"
                            n = len(ordered_locations)
                            st.success(
                                f"Generated {n} × {n} Haversine Distance Matrix "
                                f"({n * (n - 1) // 2} pairwise distances)."
                            )
                        elif btn_bf:
                            st.session_state.comparison_results["brute_force"] = execute_tsp_algorithm(
                                "brute_force", ordered_locations, matrix
                            )
                            st.session_state.active_algo = "brute_force"
                            st.session_state.last_action = "optimize"
                        elif btn_hk:
                            st.session_state.comparison_results["held_karp"] = execute_tsp_algorithm(
                                "held_karp", ordered_locations, matrix
                            )
                            st.session_state.active_algo = "held_karp"
                            st.session_state.last_action = "optimize"
                        elif btn_nn:
                            st.session_state.comparison_results["nearest_neighbour"] = execute_tsp_algorithm(
                                "nearest_neighbour", ordered_locations, matrix
                            )
                            st.session_state.active_algo = "nearest_neighbour"
                            st.session_state.last_action = "optimize"
                        elif btn_all:
                            for key in ("brute_force", "held_karp", "nearest_neighbour"):
                                st.session_state.comparison_results[key] = execute_tsp_algorithm(
                                    key, ordered_locations, matrix
                                )
                            st.session_state.active_algo = "held_karp"
                            st.session_state.last_action = "optimize"
                    except ValueError as exc:
                        st.error(str(exc))

    with col_workspace:
        active_key = st.session_state.active_algo
        active_result = (
            st.session_state.comparison_results.get(active_key) if active_key else None
        )
        show_matrix_focus = st.session_state.last_action == "matrix"

        # Section 5: Interactive Leaflet.js + OpenStreetMap Map
        map_html = build_leaflet_map_html(
            ordered_locations,
            active_result,
            matrix=matrix if st.session_state.matrix_visible else None,
            show_matrix_graph=show_matrix_focus,
        )
        if hasattr(st, "iframe"):
            st.iframe(map_html, height=505)
        else:
            components.html(map_html, height=505, scrolling=False)

        # When "Generate Distance Matrix" was clicked, place the Distance Matrix immediately below the map
        if show_matrix_focus and st.session_state.matrix_visible and len(ordered_locations) >= 2:
            render_distance_matrix_section(ordered_locations, matrix)

        # Section 4: Optimization Results
        render_results_section(active_result)

        # Section 6: Algorithm Comparison
        render_comparison_section(st.session_state.comparison_results)

        # Keep Distance Matrix visible below comparison when viewing an algorithm route
        if not show_matrix_focus and st.session_state.matrix_visible and len(ordered_locations) >= 2:
            render_distance_matrix_section(ordered_locations, matrix)


if __name__ == "__main__":
    main()
