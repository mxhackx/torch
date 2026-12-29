"""Cas dot : produit scalaire de deux vecteurs de n éléments.

C : tensor_dot. NumPy : np.dot. Matrix n'a pas de produit vecteur-vecteur : on
utilise Matrix([a]).dot(b), une matrice 1 x n multipliée par un vecteur, ce qui
donne le même nombre.
Python optimisé : listes natives, sum(map(mul, a, b)).
"""
from operator import mul

import numpy as np

from matrix_py import Matrix

NAME = "dot"
SIZES = [10_000, 100_000, 1_000_000, 10_000_000]  # n : longueur des vecteurs
MATRIX_MAX = 1_000_000
PYOPT_MAX = 10_000_000


def prepare(n, dtype):
    k = np.arange(n, dtype=np.int64)
    dt = np.float64 if dtype == "float64" else np.int32
    a = ((k * 31) % 11 - 5).astype(dt)
    b = ((k * 7 + 3) % 11 - 5).astype(dt)
    out = {"numpy": (lambda: np.dot(a, b), lambda r: int(r))}
    if n <= PYOPT_MAX:
        cast = float if dtype == "float64" else int
        la = [cast(x) for x in a.tolist()]
        lb2 = [cast(x) for x in b.tolist()]
        out["pyopt"] = (lambda: sum(map(mul, la, lb2)), lambda r: int(r))
    if n <= MATRIX_MAX:
        cast = float if dtype == "float64" else int
        ma = Matrix([[cast(x) for x in a.tolist()]])
        lb = [cast(x) for x in b.tolist()]
        out["matrix"] = (lambda: ma.dot(lb), lambda r: int(r.flatten()[0]))
    return out
