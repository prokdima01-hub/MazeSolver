"""Validarea matricei introduse de utilizator."""
import numpy as np


def parse(text):
    """Elimină spațiile dintre celule, dar păstrează liniile goale interne."""
    rows = ["".join(line.split()) for line in text.strip().splitlines()]
    if not rows:
        raise ValueError("Enter a maze first.")
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("All rows must have the same length.")
    if any(set(row) - set("#.") for row in rows):
        raise ValueError("Only # and . are allowed.")
    grid = np.array([list(row) for row in rows]) == "#"
    n, m = grid.shape
    # Detectarea deschiderilor labirintului și crearea poziției de start.
    gates = [(i, j) for i in range(n) for j in range(m)
             if (i in (0, n-1) or j in (0, m-1)) and not grid[i, j]]
    if len(gates) != 2:
        raise ValueError("Text mazes need exactly two open border cells.")
    return grid.astype("uint8"), gates
