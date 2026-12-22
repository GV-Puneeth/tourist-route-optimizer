"""Operational Research Step-by-Step TSP Solver (Hungarian Assignment & No-Degeneracy Tour).

Demonstrates calculating the exact optimum TSP path directly from the N x N distance
matrix of the user's selected tourist locations:
1. Initial Cost Matrix with diagonal d_ii = ∞ (forbidding self-loops)
2. Row Reduction (subtracting row minima)
3. Column Reduction (subtracting column minima)
4. Hungarian Line-Covering & θ-Adjustment Iterations until N lines cover all zeros
5. Zero-Cost Assignment & Non-Degenerate Single-Cycle Verification
6. Sub-tour Elimination (Branch-and-Bound with ∞ penalties) when symmetric distances
   create sub-cycles for N >= 4, guaranteeing a single non-degenerate Hamiltonian tour.
"""

import heapq
import math
import time

INF = float("inf")
EPS = 1e-7


def _clone_matrix(mat: list[list[float]]) -> list[list[float]]:
    return [list(row) for row in mat]


def _extract_cycles(assignment: list[int]) -> list[list[int]]:
    """Decompose a permutation `assignment[u] = v` into disjoint directed cycles."""
    n = len(assignment)
    visited = [False] * n
    cycles = []
    for start in range(n):
        if visited[start]:
            continue
        cycle = []
        curr = start
        while not visited[curr]:
            visited[curr] = True
            cycle.append(curr)
            curr = assignment[curr]
        cycle.append(start)
        cycles.append(cycle)
    return cycles


def _max_zero_matching(mat: list[list[float]]) -> list[int]:
    """Find maximum bipartite matching on zero entries (|mat[i][j]| <= EPS).

    Returns `match_row[i] = j` (or -1 if unmatched).
    """
    n = len(mat)
    match_row = [-1] * n
    match_col = [-1] * n

    def dfs(u: int, seen_cols: list[bool]) -> bool:
        for v in range(n):
            if mat[u][v] < INF and abs(mat[u][v]) <= EPS and not seen_cols[v]:
                seen_cols[v] = True
                if match_col[v] == -1 or dfs(match_col[v], seen_cols):
                    match_row[u] = v
                    match_col[v] = u
                    return True
        return False

    for u in range(n):
        dfs(u, [False] * n)
    return match_row


def _minimum_line_cover(mat: list[list[float]], match_row: list[int]) -> tuple[list[int], list[int]]:
    """Compute minimum horizontal (row) & vertical (col) lines covering all zeros.

    Uses the standard Operational Research ticking algorithm (Kőnig's Theorem):
    1. Tick all unassigned rows.
    2. Tick columns containing zeros in ticked rows.
    3. Tick rows assigned to ticked columns.
    4. Draw lines through UNTICKED rows and TICKED columns.
    """
    n = len(mat)
    match_col = [-1] * n
    for r, c in enumerate(match_row):
        if c != -1:
            match_col[c] = r

    ticked_rows = [match_row[r] == -1 for r in range(n)]
    ticked_cols = [False] * n

    changed = True
    while changed:
        changed = False
        for r in range(n):
            if ticked_rows[r]:
                for c in range(n):
                    if not ticked_cols[c] and mat[r][c] < INF and abs(mat[r][c]) <= EPS:
                        ticked_cols[c] = True
                        changed = True
        for c in range(n):
            if ticked_cols[c] and match_col[c] != -1 and not ticked_rows[match_col[c]]:
                ticked_rows[match_col[c]] = True
                changed = True

    covered_rows = [r for r in range(n) if not ticked_rows[r]]
    covered_cols = [c for c in range(n) if ticked_cols[c]]
    return covered_rows, covered_cols


def _find_hamiltonian_zero_assignment(mat: list[list[float]]) -> list[int] | None:
    """Search if the zero entries of `mat` directly admit a single N-city Hamiltonian tour."""
    n = len(mat)
    zero_adj = [
        [j for j in range(n) if mat[i][j] < INF and abs(mat[i][j]) <= EPS]
        for i in range(n)
    ]
    if any(len(adj) == 0 for adj in zero_adj):
        return None

    assignment = [-1] * n
    visited = [False] * n
    visited[0] = True

    def backtrack(curr: int, count: int) -> bool:
        if count == n:
            if 0 in zero_adj[curr]:
                assignment[curr] = 0
                return True
            return False
        for nxt in zero_adj[curr]:
            if not visited[nxt]:
                visited[nxt] = True
                assignment[curr] = nxt
                if backtrack(nxt, count + 1):
                    return True
                assignment[curr] = -1
                visited[nxt] = False
        return False

    if backtrack(0, 1):
        return assignment
    return None


def run_hungarian_detailed(cost_matrix: list[list[float]]) -> dict | None:
    """Run the Hungarian Method and record every matrix reduction & θ-iteration table."""
    n = len(cost_matrix)
    mat = _clone_matrix(cost_matrix)

    # Step 1: Row Reduction
    row_minima = []
    for i in range(n):
        finite_vals = [mat[i][j] for j in range(n) if mat[i][j] < INF]
        if not finite_vals:
            return None
        r_min = min(finite_vals)
        row_minima.append(r_min)
        for j in range(n):
            if mat[i][j] < INF:
                mat[i][j] -= r_min
                if abs(mat[i][j]) <= EPS:
                    mat[i][j] = 0.0
    row_reduced = _clone_matrix(mat)

    # Step 2: Column Reduction
    col_minima = []
    for j in range(n):
        finite_vals = [mat[i][j] for i in range(n) if mat[i][j] < INF]
        if not finite_vals:
            return None
        c_min = min(finite_vals)
        col_minima.append(c_min)
        for i in range(n):
            if mat[i][j] < INF:
                mat[i][j] -= c_min
                if abs(mat[i][j]) <= EPS:
                    mat[i][j] = 0.0
    col_reduced = _clone_matrix(mat)

    total_reduction_bound = sum(row_minima) + sum(col_minima)

    # Step 3: Line covering & θ-modification loop
    iterations = []
    safety = 0
    while True:
        safety += 1
        if safety > n * n + 20:
            return None

        match_row = _max_zero_matching(mat)
        matched_count = sum(1 for c in match_row if c != -1)

        if matched_count == n:
            # Prefer a single full Hamiltonian cycle among tied zero assignments if one exists!
            ham_assign = _find_hamiltonian_zero_assignment(mat)
            final_assignment = ham_assign if ham_assign is not None else match_row
            covered_rows = list(range(n))
            covered_cols = []
            iterations.append(
                {
                    "step_num": len(iterations) + 1,
                    "matrix_before": _clone_matrix(mat),
                    "num_lines": n,
                    "is_optimal": True,
                    "covered_rows": covered_rows,
                    "covered_cols": covered_cols,
                    "theta": 0.0,
                    "matrix_after": _clone_matrix(mat),
                }
            )
            break

        covered_rows, covered_cols = _minimum_line_cover(mat, match_row)
        cov_r_set = set(covered_rows)
        cov_c_set = set(covered_cols)

        uncovered_vals = [
            mat[i][j]
            for i in range(n)
            if i not in cov_r_set
            for j in range(n)
            if j not in cov_c_set and mat[i][j] < INF
        ]
        if not uncovered_vals:
            return None

        theta = min(uncovered_vals)
        if theta <= EPS:
            return None

        before_mat = _clone_matrix(mat)
        total_reduction_bound += theta * (n - (len(covered_rows) + len(covered_cols)))

        for i in range(n):
            r_cov = i in cov_r_set
            for j in range(n):
                if mat[i][j] >= INF:
                    continue
                c_cov = j in cov_c_set
                if not r_cov and not c_cov:
                    mat[i][j] -= theta
                elif r_cov and c_cov:
                    mat[i][j] += theta
                if abs(mat[i][j]) <= EPS:
                    mat[i][j] = 0.0

        iterations.append(
            {
                "step_num": len(iterations) + 1,
                "matrix_before": before_mat,
                "num_lines": len(covered_rows) + len(covered_cols),
                "is_optimal": False,
                "covered_rows": covered_rows,
                "covered_cols": covered_cols,
                "theta": theta,
                "matrix_after": _clone_matrix(mat),
            }
        )

    assignment_cost = sum(cost_matrix[i][final_assignment[i]] for i in range(n))
    if assignment_cost >= INF:
        return None

    cycles = _extract_cycles(final_assignment)
    return {
        "initial_cost_matrix": _clone_matrix(cost_matrix),
        "row_minima": row_minima,
        "row_reduced_matrix": row_reduced,
        "col_minima": col_minima,
        "col_reduced_matrix": col_reduced,
        "reduction_lower_bound": total_reduction_bound,
        "iterations": iterations,
        "final_reduced_matrix": _clone_matrix(mat),
        "assignment": final_assignment,
        "assignment_cost": assignment_cost,
        "cycles": cycles,
        "is_single_tour": len(cycles) == 1,
    }


def solve_or_tsp_step_by_step(
    distance_matrix: list[list[float]],
    round_decimals: int | None = 2,
) -> dict:
    """Solve TSP using the Operational Research Hungarian Assignment & Sub-tour Elimination method.

    Returns a complete step-by-step trace suitable for academic OR demonstration:
    - Exact Row & Column Reduction tables on the selected places' matrix
    - Line-covering & θ-iterations
    - Direct non-degenerate solution if initial assignment forms a single cycle
    - Branch-and-Bound sub-tour elimination trace if symmetric sub-tours appear, yielding
      the final non-degenerate single-cycle assignment matrix and optimal TSP tour.
    """
    n = len(distance_matrix)
    if n < 2:
        raise ValueError("At least 2 locations are required for TSP matrix demonstration.")

    t0 = time.perf_counter()

    # Build OR Cost Matrix with ∞ on the diagonal (forbidding degenerate self-loops i -> i)
    base_cost = [[INF] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                val = distance_matrix[i][j]
                base_cost[i][j] = round(val, round_decimals) if round_decimals is not None else val

    initial_stage = run_hungarian_detailed(base_cost)
    if initial_stage is None:
        raise ValueError("Could not compute initial Hungarian assignment on distance matrix.")

    if initial_stage["is_single_tour"]:
        best_stage = initial_stage
        blocked_edges = []
        branch_nodes_explored = 1
        direct_non_degenerate = True
    else:
        direct_non_degenerate = False
        # Best-first Branch-and-Bound over Hungarian sub-tours to obtain a single non-degenerate tour
        pq = []
        counter = 0
        # Heap item: (assignment_cost, len_blocked, counter, blocked_edges_list, stage_dict)
        heapq.heappush(
            pq,
            (initial_stage["assignment_cost"], 0, counter, [], initial_stage),
        )

        best_cost = INF
        best_stage = None
        blocked_edges = []
        branch_nodes_explored = 0

        while pq:
            curr_cost, _, _, curr_blocked, curr_stage = heapq.heappop(pq)
            branch_nodes_explored += 1

            if curr_cost > best_cost + EPS:
                continue

            if curr_stage["is_single_tour"]:
                if curr_cost < best_cost - EPS:
                    best_cost = curr_cost
                    best_stage = curr_stage
                    blocked_edges = curr_blocked
                continue

            # Pick the shortest sub-tour to eliminate
            shortest_cycle = min(curr_stage["cycles"], key=len)
            for idx in range(len(shortest_cycle) - 1):
                u = shortest_cycle[idx]
                v = shortest_cycle[idx + 1]
                child_blocked = curr_blocked + [(u, v)]

                child_mat = _clone_matrix(base_cost)
                for bu, bv in child_blocked:
                    child_mat[bu][bv] = INF

                # Reject immediately if any row or column became completely ∞
                if any(all(child_mat[r][c] >= INF for c in range(n)) for r in range(n)):
                    continue
                if any(all(child_mat[r][c] >= INF for r in range(n)) for c in range(n)):
                    continue

                child_stage = run_hungarian_detailed(child_mat)
                if child_stage is not None and child_stage["assignment_cost"] <= best_cost + EPS:
                    counter += 1
                    heapq.heappush(
                        pq,
                        (
                            child_stage["assignment_cost"],
                            len(child_blocked),
                            counter,
                            child_blocked,
                            child_stage,
                        ),
                    )

    if best_stage is None:
        raise ValueError("No valid Hamiltonian tour found.")

    # Reconstruct ordered tour starting at index 0: 0 -> a[0] -> a[a[0]] -> ... -> 0
    final_assign = best_stage["assignment"]
    tour_indices = [0]
    curr = 0
    for _ in range(n):
        curr = final_assign[curr]
        tour_indices.append(curr)

    # Compute exact distance on original unrounded matrix as well as displayed matrix sum
    matrix_sum_km = sum(base_cost[tour_indices[k]][tour_indices[k + 1]] for k in range(n))
    exact_sum_km = sum(distance_matrix[tour_indices[k]][tour_indices[k + 1]] for k in range(n))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "n": n,
        "base_cost_matrix": base_cost,
        "direct_non_degenerate": direct_non_degenerate,
        "initial_hungarian": initial_stage,
        "final_non_degenerate_hungarian": best_stage,
        "blocked_subtour_edges": blocked_edges,
        "branch_nodes_explored": branch_nodes_explored,
        "route_indices": tour_indices,
        "total_distance_matrix_km": round(matrix_sum_km, 2),
        "total_distance_exact_km": exact_sum_km,
        "execution_time_ms": round(elapsed_ms, 4),
    }
