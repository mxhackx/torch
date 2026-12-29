"""Cas matmul : produit de deux matrices n x n.

C : tensor_matmul. NumPy : a @ b. Matrix : a @ b (classe Python pure).
"""
import numpy as np

from matrix_py import Matrix

NAME = "matmul"
SIZES = [100, 200, 500, 1000]  # n : matrices n x n
MATRIX_MAX = 200  # Python pur en O(n^3) : au-delà, trop lent


def _grid(n):
    i = np.arange(n, dtype=np.int64)[:, None]
    j = np.arange(n, dtype=np.int64)[None, :]
    return (i * 31 + j * 17) % 11 - 5, (i * 7 + j * 13) % 11 - 5


def prepare(n, dtype):
    """Renvoie {version: (opération, contrôle)} ; l'opération seule est chronométrée."""
    dt = np.float64 if dtype == "float64" else np.int32
    a, b = (m.astype(dt) for m in _grid(n))
    out = {"numpy": (lambda: a @ b, lambda r: int(r.sum()))}
    if n <= MATRIX_MAX:
        cast = float if dtype == "float64" else int
        ma = Matrix([[cast(x) for x in row] for row in a.tolist()])
        mb = Matrix([[cast(x) for x in row] for row in b.tolist()])
        out["matrix"] = (lambda: ma @ mb, lambda r: int(sum(r.flatten())))
    return out
