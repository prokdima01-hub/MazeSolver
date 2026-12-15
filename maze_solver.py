"""Căutarea unui drum fără dependențe de interfața grafică."""
from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush
from time import perf_counter

import numpy as np

ALGORITHMS = ("BFS", "DFS", "A*", "Dijkstra")


@dataclass
class Result:
    algorithm: str
    path: list
    visited: int
    ms: float


def solve(grid, start, finish, algorithm="BFS", report=None, cancelled=None):
    """Explorează celulele libere și trimite opțional loturi pentru animație."""
    if algorithm not in ALGORITHMS:
        raise ValueError("Unknown algorithm.")
    n, m = grid.shape
    for i, j in (start, finish):
        if not (0 <= i < n and 0 <= j < m) or grid[i, j]:
            raise ValueError("Choose points on open cells.")
    begin = perf_counter()
    # O margine de pereți elimină patru verificări la fiecare pas.
    width = m + 2
    walls = np.pad(grid, 1, constant_values=1).tobytes()

    def index(point):
        return (point[0]+1)*width + point[1]+1

    def coords(k):
        return k//width-1, k%width-1

    source, target = index(start), index(finish)
    dist = [-1] * len(walls)
    parent = [-1] * len(walls)
    dist[source] = 0
    priority = algorithm in ("A*", "Dijkstra")
    # Creez o coadă pentru memorarea pozițiilor de explorat.
    queue = [(0, 0, source)] if priority else deque([source])
    count, batch = 0, []
    while queue:
        if count % 256 == 0 and cancelled and cancelled():
            raise InterruptedError
        if priority:
            _, neg_cost, k = heappop(queue)
            if -neg_cost != dist[k]:
                continue
        else:
            k = queue.popleft() if algorithm == "BFS" else queue.pop()
        count += 1
        if report:
            batch.append(coords(k))
            if len(batch) == 256:
                report(batch)
                batch = []
        if k == target:
            break
        cost = dist[k] + 1
        for other in (k+1, k-1, k+width, k-width):
            if walls[other] or (dist[other] >= 0 and (not priority or dist[other] <= cost)):
                continue
            parent[other], dist[other] = k, cost
            if priority:
                h = 0
                if algorithm == "A*":
                    i, j = coords(other)
                    h = abs(i-finish[0]) + abs(j-finish[1])
                heappush(queue, (cost+h, -cost, other))
            else:
                queue.append(other)
                if algorithm == "BFS" and other == target:
                    queue.clear()
                    break
    if batch:
        report(batch)
    # Refacem drumul de la ieșire către intrare.
    path = []
    if dist[target] >= 0:
        k = target
        while k != -1:
            path.append(coords(k))
            k = parent[k]
        path.reverse()
    return Result(algorithm, path, count, (perf_counter()-begin)*1000)
