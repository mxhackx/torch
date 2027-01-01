#!/usr/bin/env python3
"""Compare libtorch (C), NumPy et la classe Matrix (Python pur), fonction par fonction.

Chaque dossier de bench/ (matmul/, dot/, add/...) contient :
  bench.c  programme C : ./bench n [f64] -> "ms=<temps> checksum=<contrôle>"
  case.py  NAME, SIZES, prepare(n, dtype) -> {"numpy" | "pyopt" | "matrix": (op, contrôle)}

Usage : python3 compare.py [fonction ...] [--dtypes int32 float64] [--repeat 3]
                           [--sizes N ...] [--out resultats.md]
Sans nom de fonction, tous les dossiers sont comparés. Les trois versions
calculent les mêmes données ; la colonne « contrôle » vérifie que le résultat
est identique.
"""
import argparse
import datetime
import platform
import importlib.util
import os
import statistics
import subprocess
import sys
import time

import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
API = os.path.join(HERE, "..", "api")
sys.path.insert(0, HERE)


def project_name():
    """Lit NAME dans project.mk, à la racine du dépôt."""
    with open(os.path.join(HERE, "..", "project.mk"), encoding="utf-8") as f:
        return re.search(r"^NAME\s*:?=\s*(\S+)", f.read(), re.M).group(1)


NAME = project_name()
LIB = "lib" + NAME


def load_cases(names):
    """Importe case.py de chaque dossier qui en possède un."""
    cases = []
    for name in sorted(os.listdir(HERE)):
        path = os.path.join(HERE, name, "case.py")
        if not os.path.isfile(path) or (names and name not in names):
            continue
        spec = importlib.util.spec_from_file_location(f"case_{name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.DIR = os.path.join(HERE, name)
        cases.append(module)
    return cases


def build_c(case):
    """Compile bench.c du dossier contre api/lib<NAME>.so (NAME est dans project.mk)."""
    exe = os.path.join(case.DIR, "bench")
    subprocess.run(["make", "-C", API], check=True, capture_output=True)
    subprocess.run(
        ["gcc", "-std=c11", "-O3", os.path.join(case.DIR, "bench.c"),
         "-I" + API, "-I" + os.path.join(API, "include"),
         "-I" + os.path.join(API, "src", "tensor", "include"),
         "-L" + API, "-l" + NAME, "-o", exe],
        check=True)
    return exe


def run_c(exe, n, dtype):
    env = dict(os.environ, LD_LIBRARY_PATH=API)
    args = [exe, str(n)] + (["f64"] if dtype == "float64" else [])
    out = subprocess.run(args, env=env, check=True, capture_output=True, text=True).stdout
    return float(out.split("ms=")[1].split()[0]), int(out.split("checksum=")[1])


def run_python(op, check, repeat):
    """Médiane de `repeat` mesures de op(), et contrôle du dernier résultat."""
    times, result = [], None
    for _ in range(repeat):
        start = time.perf_counter()
        result = op()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times), check(result)


def cpu_name():
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "inconnu"


def environment(args):
    """Décrit la machine et les réglages, pour savoir d'où viennent les mesures."""
    gcc = subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout
    return (f"- Date : {datetime.date.today()}\n"
            f"- Processeur : {cpu_name()} ({os.cpu_count()} cœurs logiques, un seul utilisé)\n"
            f"- Compilateur : {gcc.splitlines()[0]}, bibliothèque en `-O3` (Makefile de `api/`)\n"
            f"- Python {platform.python_version()}, NumPy {np.__version__}\n"
            f"- Mesures : médiane de {args.repeat} exécutions, chrono autour de l'opération seule\n")


def fmt(ms):
    return "-" if ms is None else f"{ms:,.2f}".replace(",", " ")


def ratio(other, c_ms):
    return "-" if other is None else f"{other / c_ms:.2f}x"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("functions", nargs="*", help="dossiers à comparer (défaut : tous)")
    p.add_argument("--sizes", type=int, nargs="+", help="remplace SIZES de chaque cas")
    p.add_argument("--dtypes", nargs="+", default=["int32", "float64"],
                   choices=["int32", "float64"])
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--out", help="écrit aussi le tableau dans ce fichier")
    args = p.parse_args()

    cases = load_cases(set(args.functions))
    if not cases:
        sys.exit("aucun cas trouvé")
    rows = ["| fonction | dtype | n | Matrix (ms) | Python optimisé (ms) | NumPy (ms) "
            "| " + LIB + " C (ms) | NumPy ÷ C | Python opt. ÷ C | Matrix ÷ C | contrôle |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"]
    for case in cases:
        exe = build_c(case)
        for dtype in args.dtypes:
            for n in args.sizes or case.SIZES:
                c_runs = [run_c(exe, n, dtype) for _ in range(args.repeat)]
                c_ms = statistics.median(ms for ms, _ in c_runs)
                sums = {c_runs[0][1]}
                times = {}
                for version, (op, check) in case.prepare(n, dtype).items():
                    times[version], total = run_python(op, check, args.repeat)
                    sums.add(total)
                np_ms, mx_ms, po_ms = (times.get("numpy"), times.get("matrix"),
                                       times.get("pyopt"))
                rows.append(
                    f"| {case.NAME} | {dtype} | {n:,} | {fmt(mx_ms)} | {fmt(po_ms)} "
                    f"| {fmt(np_ms)} | {fmt(c_ms)} | {ratio(np_ms, c_ms)} "
                    f"| {ratio(po_ms, c_ms)} | {ratio(mx_ms, c_ms)} "
                    f"| {'ok' if len(sums) == 1 else 'DIFFÈRENT'} |".replace(",", " "))
                print(rows[-1], file=sys.stderr, flush=True)

    note = (f"\nMédiane de {args.repeat} mesures, un seul cœur. « NumPy ÷ C », "
            "« Python opt. ÷ C » et « Matrix ÷ C » > 1 : le C est plus rapide. « - » : trop lent pour être "
            f"mesuré. NumPy {np.__version__}.\n")
    table = "\n".join(rows)
    print(table + "\n" + note)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("# Comparaison " + LIB + ", NumPy et Matrix\n\n"
                    "Généré par `make bench-save` (voir [README](README.md)).\n\n"
                    "## Environnement\n\n" + environment(args) + "\n"
                    "## Résultats\n\n" + table + "\n" + note)


if __name__ == "__main__":
    main()
