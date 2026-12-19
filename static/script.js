/* Tourist Route Optimizer — Frontend Logic & Interactive Leaflet Map */

(function () {
    "use strict";

    const initialData = window.INITIAL_DATA || { city: { center: [12.315, 76.655], zoom: 12 }, locations: [] };
    const locationsById = {};
    initialData.locations.forEach((loc) => {
        locationsById[loc.id] = loc;
    });

    // Label placement hints so nearby Mysuru landmarks do not overlap on the map
    const LABEL_DIRECTIONS = {
        mysore_palace: "top",
        jaganmohan_palace: "left",
        mysuru_zoo: "bottom",
        karanji_lake: "right",
        lalitha_mahal_palace: "right",
        st_philomenas_church: "top",
        chamundi_hills: "bottom",
        brindavan_gardens: "top",
    };

    const ALGO_COLORS = {
        brute_force: "#1d4ed8",
        held_karp: "#059669",
        nearest_neighbour: "#0369a1",
    };

    // DOM Elements
    const startSelect = document.getElementById("start-location");
    const attractionsList = document.getElementById("attractions-list");
    const selectionCountEl = document.getElementById("selection-count");
    const btnSelectAll = document.getElementById("btn-select-all");
    const btnClear = document.getElementById("btn-clear");
    const btnGenerateMatrix = document.getElementById("btn-generate-matrix");
    const btnBruteForce = document.getElementById("btn-brute-force");
    const btnHeldKarp = document.getElementById("btn-held-karp");
    const btnNearestNeighbour = document.getElementById("btn-nearest-neighbour");
    const btnRunAll = document.getElementById("btn-run-all");
    const errorBanner = document.getElementById("error-banner");

    const mapContainer = document.getElementById("map");
    const mapStatusText = document.getElementById("map-status-text");
    const toggleMapLabels = document.getElementById("toggle-map-labels");
    const pathModeGroup = document.getElementById("path-mode-group");
    const btnModeStraight = document.getElementById("btn-mode-straight");
    const btnModeRoad = document.getElementById("btn-mode-road");

    const activeAlgoBadge = document.getElementById("active-algo-badge");
    const resDistance = document.getElementById("res-distance");
    const resTime = document.getElementById("res-time");
    const resComplexity = document.getElementById("res-complexity");
    const resCount = document.getElementById("res-count");
    const resRoadDistance = document.getElementById("res-road-distance");
    const resRoadNote = document.getElementById("res-road-note");
    const resSequence = document.getElementById("res-sequence");

    const comparisonTbody = document.getElementById("comparison-tbody");
    const sectionMatrix = document.getElementById("section-matrix");
    const matrixContainer = document.getElementById("matrix-container");

    // Application State
    let comparisonResults = {
        brute_force: null,
        held_karp: null,
        nearest_neighbour: null,
    };
    let activeResult = null;
    let activeRoadGeometry = null;
    let currentPathMode = "straight"; // "straight" | "road"
    let osrmRequestCounter = 0;

    // Initialize Leaflet Map
    const map = L.map("map").setView(initialData.city.center, initialData.city.zoom);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
        maxZoom: 19,
        attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    }).addTo(map);

    const markersLayer = L.layerGroup().addTo(map);
    const routeLayer = L.layerGroup().addTo(map);

    function showError(msg) {
        if (!msg) {
            errorBanner.hidden = true;
            errorBanner.textContent = "";
            return;
        }
        errorBanner.textContent = msg;
        errorBanner.hidden = false;
    }

    function getSelection() {
        const startId = startSelect.value;
        const checkboxes = attractionsList.querySelectorAll('input[name="attraction"]');
        const selectedIds = [];
        checkboxes.forEach((cb) => {
            if (cb.checked || cb.value === startId) {
                selectedIds.push(cb.value);
            }
        });
        return { startId, selectedIds };
    }

    function syncStartLocationUI() {
        const startId = startSelect.value;
        const items = attractionsList.querySelectorAll(".checkbox-item");
        items.forEach((item) => {
            const locId = item.getAttribute("data-id");
            const checkbox = item.querySelector('input[type="checkbox"]');
            const startTag = item.querySelector(".start-tag");

            if (locId === startId) {
                checkbox.checked = true;
                checkbox.disabled = true;
                item.classList.add("is-start");
                startTag.hidden = false;
            } else {
                checkbox.disabled = false;
                item.classList.remove("is-start");
                startTag.hidden = true;
            }
        });
        updateSelectionCount();
    }

    function updateSelectionCount() {
        const { selectedIds } = getSelection();
        selectionCountEl.textContent = `${selectedIds.length} of ${initialData.locations.length} selected`;
    }

    function resetCalculatedViews() {
        showError("");
        activeResult = null;
        activeRoadGeometry = null;
        currentPathMode = "straight";
        pathModeGroup.hidden = true;

        comparisonResults = {
            brute_force: null,
            held_karp: null,
            nearest_neighbour: null,
        };
        renderComparisonTable();

        activeAlgoBadge.textContent = "Awaiting Execution";
        activeAlgoBadge.className = "algo-badge neutral";
        resDistance.textContent = "—";
        resTime.textContent = "—";
        resComplexity.textContent = "Measured in Python";
        resCount.textContent = "—";
        resRoadDistance.textContent = "—";
        resRoadNote.textContent = "Optional road-network check";
        resSequence.className = "sequence-empty";
        resSequence.textContent =
            "Select your attractions and click any algorithm button to compute the optimal sightseeing route.";

        sectionMatrix.hidden = true;
        matrixContainer.innerHTML = "";

        renderUnorderedMarkers();
    }

    function createMarkerIcon(label, isStart) {
        const extraClass = isStart ? " is-start-marker" : "";
        return L.divIcon({
            className: "",
            html: `<div class="tsp-marker${extraClass}">${label}</div>`,
            iconSize: isStart ? [32, 32] : [28, 28],
            iconAnchor: isStart ? [16, 16] : [14, 14],
            popupAnchor: [0, -14],
        });
    }

    function renderUnorderedMarkers() {
        markersLayer.clearLayers();
        routeLayer.clearLayers();

        const { startId, selectedIds } = getSelection();
        const bounds = [];

        selectedIds.forEach((id) => {
            const loc = locationsById[id];
            if (!loc) return;

            const isStart = id === startId;
            const badgeText = isStart ? "S" : "•";
            const marker = L.marker([loc.lat, loc.lng], {
                icon: createMarkerIcon(badgeText, isStart),
            });

            marker.bindTooltip(loc.name, {
                permanent: true,
                direction: LABEL_DIRECTIONS[loc.id] || "top",
                className: "location-label",
                offset: [0, -10],
            });

            marker.bindPopup(
                `<strong>${loc.name}</strong><br>` +
                    `${isStart ? "<em>Starting &amp; Ending Point</em><br>" : ""}` +
                    `<small>${loc.description}</small><br>` +
                    `<small>${loc.lat.toFixed(4)}° N, ${loc.lng.toFixed(4)}° E</small>`
            );

            marker.addTo(markersLayer);
            bounds.push([loc.lat, loc.lng]);
        });

        mapStatusText.textContent =
            "Showing selected tourist attractions. Run an algorithm to draw the TSP tour.";

        if (bounds.length > 1) {
            map.fitBounds(bounds, { padding: [38, 38] });
        } else if (bounds.length === 1) {
            map.setView(bounds[0], 14);
        }
    }

    function renderOptimizedRouteOnMap(result) {
        markersLayer.clearLayers();
        routeLayer.clearLayers();

        const routeStops = result.route; // Closed loop: [start, ..., start]
        const color = ALGO_COLORS[result.algorithm_key] || "#1d4ed8";
        const uniqueStops = routeStops.slice(0, routeStops.length - 1);
        const bounds = [];

        uniqueStops.forEach((loc, idx) => {
            const isStart = idx === 0;
            const stepNumber = idx + 1;
            const marker = L.marker([loc.lat, loc.lng], {
                icon: createMarkerIcon(stepNumber, isStart),
                zIndexOffset: isStart ? 1000 : 100,
            });

            marker.bindTooltip(`${stepNumber}. ${loc.name}`, {
                permanent: true,
                direction: LABEL_DIRECTIONS[loc.id] || "top",
                className: "location-label",
                offset: [0, -10],
            });

            const stopRole = isStart
                ? "Stop 1 (Start) &amp; Final Return"
                : `Stop ${stepNumber} of ${uniqueStops.length}`;

            marker.bindPopup(
                `<strong>${stepNumber}. ${loc.name}</strong><br>` +
                    `<em>${stopRole}</em><br>` +
                    `<small>${loc.description}</small><br>` +
                    `<small>${loc.lat.toFixed(4)}° N, ${loc.lng.toFixed(4)}° E</small>`
            );

            marker.addTo(markersLayer);
            bounds.push([loc.lat, loc.lng]);
        });

        drawActivePolyline(result, color);

        mapStatusText.textContent =
            `${result.algorithm_name}: ${result.total_distance_km.toFixed(2)} km Haversine tour across ${result.locations_visited} locations.`;

        if (bounds.length > 1) {
            map.fitBounds(bounds, { padding: [42, 42] });
        }
    }

    function drawActivePolyline(result, color) {
        routeLayer.clearLayers();

        const straightLatLngs = result.route.map((loc) => [loc.lat, loc.lng]);

        if (currentPathMode === "road" && activeRoadGeometry && activeRoadGeometry.length > 1) {
            // Subtle dashed straight-line reference underneath road geometry
            L.polyline(straightLatLngs, {
                color: "#94a3b8",
                weight: 2,
                dashArray: "6, 6",
                opacity: 0.7,
            }).addTo(routeLayer);

            L.polyline(activeRoadGeometry, {
                color: color,
                weight: 4.5,
                opacity: 0.9,
            }).addTo(routeLayer);
        } else {
            L.polyline(straightLatLngs, {
                color: color,
                weight: 4,
                opacity: 0.9,
            }).addTo(routeLayer);

            // Draw directional midpoint markers on each straight-line segment
            for (let i = 0; i < straightLatLngs.length - 1; i++) {
                const p1 = straightLatLngs[i];
                const p2 = straightLatLngs[i + 1];
                const midLat = (p1[0] + p2[0]) / 2;
                const midLng = (p1[1] + p2[1]) / 2;
                const leg = result.legs[i];

                const legMarker = L.circleMarker([midLat, midLng], {
                    radius: 4,
                    color: "#ffffff",
                    weight: 1.5,
                    fillColor: color,
                    fillOpacity: 1,
                });
                if (leg) {
                    legMarker.bindTooltip(
                        `Leg ${leg.step}: ${leg.from} → ${leg.to} (${leg.distance_km.toFixed(2)} km)`,
                        { direction: "top" }
                    );
                }
                legMarker.addTo(routeLayer);
            }
        }
    }

    function renderResultsPanel(result) {
        activeAlgoBadge.textContent = `${result.algorithm_name} • ${
            result.is_exact ? "Exact Optimal" : "Greedy Heuristic"
        }`;
        activeAlgoBadge.className = `algo-badge ${result.is_exact ? "exact" : "heuristic"}`;

        resDistance.textContent = `${result.total_distance_km.toFixed(2)} km`;
        resTime.textContent = `${result.execution_time_ms.toFixed(4)} ms`;
        resComplexity.textContent = `Time Complexity: ${result.time_complexity}`;
        resCount.textContent = `${result.locations_visited}`;

        // Render visiting sequence chips with leg distances
        resSequence.className = "route-flow";
        resSequence.innerHTML = "";

        result.route.forEach((loc, idx) => {
            const isStartOrReturn = idx === 0 || idx === result.route.length - 1;
            const chip = document.createElement("div");
            chip.className = `route-stop-chip${isStartOrReturn ? " start-chip" : ""}`;

            const badgeLabel = idx === result.route.length - 1 ? "↺" : String(idx + 1);
            const suffix = idx === 0 ? " (Start)" : idx === result.route.length - 1 ? " (Return)" : "";

            chip.innerHTML = `<span class="step-num">${badgeLabel}</span><span>${loc.name}${suffix}</span>`;
            resSequence.appendChild(chip);

            if (idx < result.route.length - 1) {
                const arrow = document.createElement("div");
                arrow.className = "route-arrow";
                const legKm = result.legs[idx] ? `${result.legs[idx].distance_km.toFixed(2)} km` : "";
                arrow.innerHTML = `<span class="leg-km">${legKm}</span><span>&rarr;</span>`;
                resSequence.appendChild(arrow);
            }
        });
    }

    async function fetchOptionalRoadDistance(result) {
        const requestId = ++osrmRequestCounter;
        resRoadDistance.textContent = "Checking...";
        resRoadNote.textContent = "Querying OSRM road network";
        activeRoadGeometry = null;
        pathModeGroup.hidden = true;
        currentPathMode = "straight";
        btnModeStraight.classList.add("active");
        btnModeRoad.classList.remove("active");

        try {
            const resp = await fetch("/api/road-route", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ route: result.route }),
            });
            const data = await resp.json();

            if (requestId !== osrmRequestCounter) return;

            if (data.available) {
                resRoadDistance.textContent = `${data.road_distance_km.toFixed(2)} km`;
                resRoadNote.textContent = `~${Math.round(data.road_duration_min)} min drive (OSRM)`;
                activeRoadGeometry = data.geometry;
                pathModeGroup.hidden = false;
            } else {
                resRoadDistance.textContent = "N/A";
                resRoadNote.textContent = "Offline — using Haversine only";
            }
        } catch (_err) {
            if (requestId !== osrmRequestCounter) return;
            resRoadDistance.textContent = "N/A";
            resRoadNote.textContent = "Offline — using Haversine only";
        }
    }

    function renderComparisonTable() {
        // Find exact optimal benchmark distance if Brute Force or Held-Karp has run
        let exactOptimalDist = null;
        ["brute_force", "held_karp"].forEach((key) => {
            if (comparisonResults[key]) {
                const d = comparisonResults[key].total_distance_exact_km;
                if (exactOptimalDist === null || d < exactOptimalDist) {
                    exactOptimalDist = d;
                }
            }
        });

        const rows = comparisonTbody.querySelectorAll("tr[data-algo]");
        rows.forEach((row) => {
            const algoKey = row.getAttribute("data-algo");
            const data = comparisonResults[algoKey];
            const distCell = row.querySelector(".col-dist");
            const timeCell = row.querySelector(".col-time");

            row.classList.remove("optimal-row");

            if (!data) {
                distCell.textContent = "—";
                timeCell.textContent = "—";
                return;
            }

            const matchesExactOptimal =
                exactOptimalDist !== null &&
                Math.abs(data.total_distance_exact_km - exactOptimalDist) < 1e-6;

            if (data.is_exact && matchesExactOptimal) {
                row.classList.add("optimal-row");
                distCell.innerHTML =
                    `<strong>${data.total_distance_km.toFixed(2)} km</strong>` +
                    `<span class="optimal-badge">Exact Optimal</span>`;
            } else if (!data.is_exact && matchesExactOptimal) {
                distCell.innerHTML =
                    `<strong>${data.total_distance_km.toFixed(2)} km</strong>` +
                    `<span class="optimal-badge">Matches Optimal</span>`;
            } else if (exactOptimalDist !== null) {
                const extraKm = data.total_distance_exact_km - exactOptimalDist;
                const pct = exactOptimalDist > 0 ? (extraKm / exactOptimalDist) * 100 : 0;
                distCell.innerHTML =
                    `${data.total_distance_km.toFixed(2)} km` +
                    `<span class="diff-note">(+${extraKm.toFixed(2)} km / +${pct.toFixed(1)}%)</span>`;
            } else {
                distCell.textContent = `${data.total_distance_km.toFixed(2)} km`;
            }

            timeCell.textContent = `${data.execution_time_ms.toFixed(4)} ms`;
        });
    }

    function renderDistanceMatrix(locations, matrix) {
        sectionMatrix.hidden = false;
        const table = document.createElement("table");
        table.className = "matrix-table";

        const thead = document.createElement("thead");
        const headRow = document.createElement("tr");
        const cornerTh = document.createElement("th");
        cornerTh.textContent = "From \\ To";
        headRow.appendChild(cornerTh);

        locations.forEach((loc, idx) => {
            const th = document.createElement("th");
            th.textContent = `${idx + 1}. ${loc.name}`;
            headRow.appendChild(th);
        });
        thead.appendChild(headRow);
        table.appendChild(thead);

        const tbody = document.createElement("tbody");
        locations.forEach((rowLoc, i) => {
            const tr = document.createElement("tr");
            const rowHeader = document.createElement("td");
            rowHeader.textContent = `${i + 1}. ${rowLoc.name}${i === 0 ? " (Start)" : ""}`;
            tr.appendChild(rowHeader);

            matrix[i].forEach((val, j) => {
                const td = document.createElement("td");
                if (i === j) {
                    td.textContent = "0.00";
                    td.className = "matrix-zero";
                } else {
                    td.textContent = val.toFixed(2);
                }
                tr.appendChild(td);
            });
            tbody.appendChild(tr);
        });
        table.appendChild(tbody);

        matrixContainer.innerHTML = "";
        matrixContainer.appendChild(table);
    }

    async function handleGenerateMatrix() {
        showError("");
        const { startId, selectedIds } = getSelection();

        if (selectedIds.length < 2) {
            showError("Please select at least one tourist attraction besides the starting location.");
            return;
        }

        try {
            const resp = await fetch("/api/distance-matrix", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ start_id: startId, selected_ids: selectedIds }),
            });
            const data = await resp.json();
            if (!resp.ok) {
                showError(data.error || "Failed to generate distance matrix.");
                return;
            }
            renderDistanceMatrix(data.locations, data.distance_matrix);
            sectionMatrix.scrollIntoView({ behavior: "smooth", block: "nearest" });
        } catch (_err) {
            showError("Network error while generating the distance matrix.");
        }
    }

    async function runAlgorithm(algorithmKey, updateActiveDisplay = true) {
        showError("");
        const { startId, selectedIds } = getSelection();

        if (selectedIds.length < 2) {
            showError("Please select at least one tourist attraction besides the starting location.");
            return null;
        }

        try {
            const resp = await fetch("/api/optimize", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    algorithm: algorithmKey,
                    start_id: startId,
                    selected_ids: selectedIds,
                }),
            });
            const data = await resp.json();
            if (!resp.ok) {
                showError(data.error || "Failed to run optimization algorithm.");
                return null;
            }

            comparisonResults[algorithmKey] = data;
            renderComparisonTable();
            renderDistanceMatrix(data.locations, data.distance_matrix);

            if (updateActiveDisplay) {
                activeResult = data;
                renderResultsPanel(data);
                renderOptimizedRouteOnMap(data);
                fetchOptionalRoadDistance(data);
            }

            return data;
        } catch (_err) {
            showError("Network error while running TSP optimization.");
            return null;
        }
    }

    async function handleRunAll() {
        showError("");
        const { selectedIds } = getSelection();
        if (selectedIds.length < 2) {
            showError("Please select at least one tourist attraction besides the starting location.");
            return;
        }

        await runAlgorithm("brute_force", false);
        const hkResult = await runAlgorithm("held_karp", false);
        await runAlgorithm("nearest_neighbour", false);

        if (hkResult) {
            activeResult = hkResult;
            renderResultsPanel(hkResult);
            renderOptimizedRouteOnMap(hkResult);
            fetchOptionalRoadDistance(hkResult);
        }
    }

    // Event Listeners
    startSelect.addEventListener("change", () => {
        syncStartLocationUI();
        resetCalculatedViews();
    });

    attractionsList.addEventListener("change", (event) => {
        if (event.target && event.target.matches('input[name="attraction"]')) {
            updateSelectionCount();
            resetCalculatedViews();
        }
    });

    btnSelectAll.addEventListener("click", () => {
        attractionsList.querySelectorAll('input[name="attraction"]').forEach((cb) => {
            cb.checked = true;
        });
        updateSelectionCount();
        resetCalculatedViews();
    });

    btnClear.addEventListener("click", () => {
        const startId = startSelect.value;
        attractionsList.querySelectorAll('input[name="attraction"]').forEach((cb) => {
            cb.checked = cb.value === startId;
        });
        updateSelectionCount();
        resetCalculatedViews();
    });

    btnGenerateMatrix.addEventListener("click", handleGenerateMatrix);
    btnBruteForce.addEventListener("click", () => runAlgorithm("brute_force", true));
    btnHeldKarp.addEventListener("click", () => runAlgorithm("held_karp", true));
    btnNearestNeighbour.addEventListener("click", () => runAlgorithm("nearest_neighbour", true));
    btnRunAll.addEventListener("click", handleRunAll);

    toggleMapLabels.addEventListener("change", () => {
        if (toggleMapLabels.checked) {
            mapContainer.classList.remove("hide-map-labels");
        } else {
            mapContainer.classList.add("hide-map-labels");
        }
    });

    btnModeStraight.addEventListener("click", () => {
        if (!activeResult) return;
        currentPathMode = "straight";
        btnModeStraight.classList.add("active");
        btnModeRoad.classList.remove("active");
        drawActivePolyline(activeResult, ALGO_COLORS[activeResult.algorithm_key] || "#1d4ed8");
    });

    btnModeRoad.addEventListener("click", () => {
        if (!activeResult || !activeRoadGeometry) return;
        currentPathMode = "road";
        btnModeRoad.classList.add("active");
        btnModeStraight.classList.remove("active");
        drawActivePolyline(activeResult, ALGO_COLORS[activeResult.algorithm_key] || "#1d4ed8");
    });

    // Initial Render
    syncStartLocationUI();
    renderUnorderedMarkers();
})();
