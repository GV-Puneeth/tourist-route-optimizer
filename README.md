# Tourist Route Optimizer

> **Explore More, Travel Smarter.**  
> A Design and Analysis of Algorithms (DAA) web application demonstrating the real-world application of the **Travelling Salesman Problem (TSP)** for tourist sightseeing in **Mysuru, Karnataka**.

---

## 1. Project Overview

When planning a sightseeing trip across multiple attractions in a city, a tourist wants to start from a chosen landmark, visit every selected attraction **exactly once**, and return to the starting point while **minimizing the total travelling distance**.

In computer science and combinatorial optimization, this problem models the classic **Travelling Salesman Problem (TSP)** on a complete weighted undirected graph $G = (V, E)$:
- **Vertices ($V$):** Selected tourist locations (including the starting location).
- **Edge Weights ($w(u, v)$):** Pairwise geographical distances between locations.
- **Objective:** Find a minimum-weight Hamiltonian cycle starting and ending at the chosen origin.

**Tourist Route Optimizer** provides an interactive single-page web interface to construct the pairwise distance matrix, execute and compare three classic TSP algorithms on identical inputs, and visualize each resulting tour on an interactive OpenStreetMap/Leaflet map.

---

## 2. Technology Stack

- **Frontend:** HTML5, CSS3, Vanilla JavaScript
- **Backend:** Python 3, Flask
- **TSP Algorithms:** Pure Python (`itertools`, bitmask dynamic programming, greedy search)
- **Interactive Map:** Leaflet.js + OpenStreetMap tiles
- **Distance Calculation:** Haversine great-circle formula (with optional OSRM road-distance estimation)

---

## 3. Default City & Mysuru Tourist Locations

The application uses **Mysuru** as the default destination city with 8 realistic landmarks:

| # | Tourist Attraction | Latitude (°N) | Longitude (°E) |
|---|--------------------|---------------|----------------|
| 1 | Mysore Palace | 12.3052 | 76.6552 |
| 2 | Chamundi Hills | 12.2725 | 76.6707 |
| 3 | Mysuru Zoo | 12.3008 | 76.6677 |
| 4 | Brindavan Gardens | 12.4261 | 76.5761 |
| 5 | St. Philomena’s Church | 12.3210 | 76.6583 |
| 6 | Karanji Lake | 12.3028 | 76.6736 |
| 7 | Jaganmohan Palace | 12.3068 | 76.6500 |
| 8 | Lalitha Mahal Palace | 12.2983 | 76.6923 |

---

## 4. Distance Calculation

### Haversine Formula (Primary TSP Matrix)
All three TSP algorithms operate on the exact same symmetric $N \times N$ distance matrix computed using the **Haversine formula**:

$$a = \sin^2\left(\frac{\Delta \phi}{2}\right) + \cos(\phi_1)\cos(\phi_2)\sin^2\left(\frac{\Delta \lambda}{2}\right)$$

$$d = 2R \cdot \text{atan2}\left(\sqrt{a}, \sqrt{1 - a}\right), \quad R = 6371\text{ km}$$

> **Important Note:** The Haversine formula computes **straight-line (great-circle) geographical distance**, not actual driving road distance.

### Optional Road Distance (OSRM)
When internet connectivity is available, the application separately queries the public **OSRM (Open Source Routing Machine)** API for the optimized visiting order to display an estimated real-world driving distance and an optional road-network preview polyline on the map. If offline, the application seamlessly operates using Haversine straight-line distances alone.

---

## 5. TSP Algorithms Implemented

All three algorithms in `algorithms.py` take the **exact same $N \times N$ Haversine distance matrix** and starting index.

### A. Brute Force (`brute_force_tsp`)
- **Approach:** Exhaustively generates all $(n - 1)!$ permutations of the remaining attractions, computes the closed-tour distance for each permutation, and selects the minimum-distance tour.
- **Time Complexity:** $O((n - 1)!)$
- **Space Complexity:** $O(n)$
- **Optimality:** Guaranteed **Exact Optimal**.
- **Restriction:** Restricted to small datasets ($n \le 10$) to prevent factorial blow-up.

### B. Held-Karp Dynamic Programming (`held_karp_tsp`)
- **Approach:** Uses bitmask dynamic programming over subsets of visited locations. Let `dp[mask][u]` represent the minimum distance to start at `start_index`, visit all locations in bitmask `mask`, and finish at location `u`:
  $$\text{dp}[\text{mask} \cup \{v\}][v] = \min_{u \in \text{mask}} \left(\text{dp}[\text{mask}][u] + \text{dist}[u][v]\right)$$
  Parent pointers (`parent[mask][v] = u`) are stored to reconstruct the exact optimal visiting sequence after closing the tour back to `start_index`.
- **Time Complexity:** $O(n^2 \cdot 2^n)$
- **Space Complexity:** $O(n \cdot 2^n)$
- **Optimality:** Guaranteed **Exact Optimal** (dramatically faster than Brute Force as $n$ grows).

### C. Nearest Neighbour (`nearest_neighbour_tsp`)
- **Approach:** Greedy heuristic that begins at the starting location, repeatedly moves to the closest unvisited attraction, and returns to the starting point once all selected attractions have been visited.
- **Time Complexity:** $O(n^2)$
- **Space Complexity:** $O(n)$
- **Optimality:** **Heuristic / Approximate** (very fast, but can get trapped in suboptimal local choices).

### Sample Benchmark (All 8 Mysuru Locations, Start: Mysore Palace)

| Algorithm | Total Distance (Haversine) | Typical Execution Time | Optimality |
|-----------|----------------------------|------------------------|------------|
| **Brute Force** | **43.76 km** | ~1.5 – 2.5 ms | Exact Optimal |
| **Held-Karp (DP)** | **43.76 km** | ~0.4 – 0.8 ms | Exact Optimal |
| **Nearest Neighbour** | 47.24 km *(+7.97%)* | ~0.004 ms | Greedy Heuristic |

---

## 6. Project Structure

```text
tourist-route-optimizer/
│
├── app.py
├── algorithms.py
├── distance.py
├── locations.py
├── requirements.txt
├── templates/
│   └── index.html
├── static/
│   ├── style.css
│   └── script.js
├── README.md
└── .gitignore
```

---

## 7. Installation & Local Execution

### Prerequisites
- Python 3.9 or higher

### Step 1: Clone the Repository
```bash
git clone https://github.com/GV-Puneeth/tourist-route-optimizer.git
cd tourist-route-optimizer
```

### Step 2: Create and Activate a Virtual Environment
**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Application
```bash
python app.py
```

Open your browser and navigate to:
```text
http://127.0.0.1:5001
```
*(You can override the port if needed with `PORT=5000 python app.py`.)*

---

## 8. How to Use (Presentation Walkthrough)

1. **Select Locations:** Keep **Mysuru** as the city, pick a **Starting & Ending Location** from the dropdown (e.g., *Mysore Palace*), and select tourist attractions using the checkboxes (*Select All* or *Clear*).
2. **Generate Distance Matrix:** Click **Generate Distance Matrix** to inspect the symmetric $N \times N$ Haversine straight-line distance table (in km).
3. **Run TSP Algorithms:** Click **Run Brute Force**, **Run Held-Karp**, and **Run Nearest Neighbour** (or click **Run All 3 to Compare**).
4. **Analyze Results & Map:** View the numbered route sequence, leg distances, and route polyline on the interactive Leaflet map, and compare exact optimal vs. greedy heuristic trade-offs in the **Algorithm Comparison** table.
