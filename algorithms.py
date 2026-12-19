"""Travelling Salesman Problem (TSP) algorithms for Tourist Route Optimization.

Implements three approaches operating on the exact same distance matrix:
1. Brute Force (exact, O((n - 1)!) time, restricted to small datasets)
2. Held-Karp Dynamic Programming (exact, O(n^2 * 2^n) time using bitmask DP)
3. Nearest Neighbour (greedy heuristic, O(n^2) time)
"""

import itertools
import time

MAX_BRUTE_FORCE_LOCATIONS = 10
MAX_HELD_KARP_LOCATIONS = 20


def _validate_matrix(distance_matrix: list[list[float]], start_index: int) -> int:
    """Validate distance matrix dimensions and starting index."""
    n = len(distance_matrix)
    if n == 0:
        raise ValueError("Distance matrix cannot be empty.")
    for row in distance_matrix:
        if len(row) != n:
            raise ValueError("Distance matrix must be square (N x N).")
    if not (0 <= start_index < n):
        raise ValueError(f"start_index {start_index} out of bounds for N={n}.")
    return n


def brute_force_tsp(
    distance_matrix: list[list[float]],
    start_index: int = 0,
    max_locations: int = MAX_BRUTE_FORCE_LOCATIONS,
) -> dict:
    """Solve TSP exactly by evaluating all (n - 1)! visiting permutations."""
    n = _validate_matrix(distance_matrix, start_index)
    if n > max_locations:
        raise ValueError(
            f"Brute Force is restricted to at most {max_locations} locations "
            f"(received {n}) due to O((n - 1)!) factorial complexity."
        )

    t0 = time.perf_counter()

    if n == 1:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "algorithm_key": "brute_force",
            "algorithm_name": "Brute Force",
            "is_exact": True,
            "time_complexity": "O((n - 1)!)",
            "route_indices": [start_index, start_index],
            "total_distance": 0.0,
            "execution_time_ms": elapsed_ms,
        }

    other_nodes = [i for i in range(n) if i != start_index]
    min_distance = float("inf")
    best_permutation = None

    for perm in itertools.permutations(other_nodes):
        current_distance = distance_matrix[start_index][perm[0]]
        for i in range(len(perm) - 1):
            current_distance += distance_matrix[perm[i]][perm[i + 1]]
        current_distance += distance_matrix[perm[-1]][start_index]

        if current_distance < min_distance:
            min_distance = current_distance
            best_permutation = perm

    best_route = [start_index, *best_permutation, start_index]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "algorithm_key": "brute_force",
        "algorithm_name": "Brute Force",
        "is_exact": True,
        "time_complexity": "O((n - 1)!)",
        "route_indices": best_route,
        "total_distance": min_distance,
        "execution_time_ms": elapsed_ms,
    }


def held_karp_tsp(
    distance_matrix: list[list[float]],
    start_index: int = 0,
    max_locations: int = MAX_HELD_KARP_LOCATIONS,
) -> dict:
    """Solve TSP exactly using Held-Karp bitmask dynamic programming."""
    n = _validate_matrix(distance_matrix, start_index)
    if n > max_locations:
        raise ValueError(
            f"Held-Karp DP is restricted to at most {max_locations} locations "
            f"(received {n})."
        )

    t0 = time.perf_counter()

    if n == 1:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "algorithm_key": "held_karp",
            "algorithm_name": "Held-Karp (Dynamic Programming)",
            "is_exact": True,
            "time_complexity": "O(n² · 2ⁿ)",
            "route_indices": [start_index, start_index],
            "total_distance": 0.0,
            "execution_time_ms": elapsed_ms,
        }

    inf = float("inf")
    full_mask = (1 << n) - 1
    initial_mask = 1 << start_index

    # dp[mask][u] = minimum distance to start at start_index, visit subset `mask`, and end at `u`
    dp = [[inf] * n for _ in range(1 << n)]
    parent = [[-1] * n for _ in range(1 << n)]
    dp[initial_mask][start_index] = 0.0

    for mask in range(1, full_mask + 1):
        if not (mask & initial_mask):
            continue
        for u in range(n):
            if not (mask & (1 << u)):
                continue
            current_cost = dp[mask][u]
            if current_cost == inf:
                continue
            for nxt in range(n):
                if mask & (1 << nxt):
                    continue
                next_mask = mask | (1 << nxt)
                candidate_cost = current_cost + distance_matrix[u][nxt]
                if candidate_cost < dp[next_mask][nxt]:
                    dp[next_mask][nxt] = candidate_cost
                    parent[next_mask][nxt] = u

    # Close the tour back to start_index
    min_distance = inf
    last_node = -1
    for u in range(n):
        if u == start_index:
            continue
        tour_cost = dp[full_mask][u] + distance_matrix[u][start_index]
        if tour_cost < min_distance:
            min_distance = tour_cost
            last_node = u

    # Reconstruct optimal visiting sequence from parent pointers
    reversed_route = [start_index]
    curr_mask = full_mask
    curr_node = last_node
    while curr_node != -1:
        reversed_route.append(curr_node)
        prev_node = parent[curr_mask][curr_node]
        curr_mask ^= 1 << curr_node
        curr_node = prev_node

    optimal_route = list(reversed(reversed_route))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "algorithm_key": "held_karp",
        "algorithm_name": "Held-Karp (Dynamic Programming)",
        "is_exact": True,
        "time_complexity": "O(n² · 2ⁿ)",
        "route_indices": optimal_route,
        "total_distance": min_distance,
        "execution_time_ms": elapsed_ms,
    }


def nearest_neighbour_tsp(
    distance_matrix: list[list[float]],
    start_index: int = 0,
) -> dict:
    """Approximate TSP greedily by always visiting the nearest unvisited location."""
    n = _validate_matrix(distance_matrix, start_index)

    t0 = time.perf_counter()

    if n == 1:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "algorithm_key": "nearest_neighbour",
            "algorithm_name": "Nearest Neighbour",
            "is_exact": False,
            "time_complexity": "O(n²)",
            "route_indices": [start_index, start_index],
            "total_distance": 0.0,
            "execution_time_ms": elapsed_ms,
        }

    visited = [False] * n
    visited[start_index] = True
    route = [start_index]
    total_distance = 0.0
    current = start_index

    for _ in range(n - 1):
        nearest_node = -1
        nearest_dist = float("inf")
        for candidate in range(n):
            if not visited[candidate] and distance_matrix[current][candidate] < nearest_dist:
                nearest_dist = distance_matrix[current][candidate]
                nearest_node = candidate

        visited[nearest_node] = True
        route.append(nearest_node)
        total_distance += nearest_dist
        current = nearest_node

    # Return to the starting location
    total_distance += distance_matrix[current][start_index]
    route.append(start_index)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "algorithm_key": "nearest_neighbour",
        "algorithm_name": "Nearest Neighbour",
        "is_exact": False,
        "time_complexity": "O(n²)",
        "route_indices": route,
        "total_distance": total_distance,
        "execution_time_ms": elapsed_ms,
    }
