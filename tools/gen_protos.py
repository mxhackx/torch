#!/usr/bin/env python3
"""Génère PROTOTYPES.h à la racine : tous les prototypes, types et enums du projet.

Le fichier est obtenu en passant les main.h de chaque module (et ceux de cuddle)
dans le préprocesseur : les listes X-macro (.def) sont donc développées en vraies
déclarations. Les lignes venant de la libc sont écartées. Ce fichier sert de
référence à lire ; il n'est pas destiné à être inclus.

Usage : python3 tools/gen_protos.py [--cuddle ../cuddle] (depuis la racine)
"""
import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULES = ["storage", "tensor", "linalg", "stats", "random", "proba", "activation",
           "loss", "autograd", "optim", "layers", "cnn", "nn", "models"]
MARK = re.compile(r'^# (\d+) "([^"]*)"')


def preprocess(source, includes):
    """Renvoie la sortie de gcc -E (avec marqueurs) pour un fichier source."""
    cmd = ["gcc", "-E", "-std=gnu11"] + [f"-I{i}" for i in includes]
    with tempfile.NamedTemporaryFile("w", suffix=".c") as tmp:
        tmp.write(source)
        tmp.flush()
        out = subprocess.run(cmd + [tmp.name], capture_output=True, text=True)
    if out.returncode:
        sys.exit(out.stderr)
    return out.stdout


def project_lines(text, prefix):
    """Garde les lignes dont le fichier d'origine est sous `prefix`."""
    keep, inside, last, pending, shown = [], False, None, None, None
    for line in text.splitlines():
        m = MARK.match(line)
        if m:
            path = str(Path(m.group(2)).resolve()) if m.group(2).startswith("/") else m.group(2)
            inside = path.startswith(prefix) and not path.endswith(".c")
            pending = f"/* --- {Path(path).relative_to(prefix)} --- */" if inside else None
            last = path if inside else last
        elif inside and line.strip():
            at_end = not keep or keep[-1].rstrip().endswith((";", "}"))
            if pending and at_end:
                if pending != shown:
                    keep.append("\n" + pending)
                    shown = pending
                pending = None
            keep.append(line.rstrip())
    return keep


def format_block(lines):
    """Met en page les déclarations avec clang-format (une déclaration par ligne)."""
    text, blocks = [], []
    for raw in lines:
        if raw.startswith("\n/*"):
            text.append("\n" + raw.strip() + "\n")
        else:
            text.append(raw.strip().replace('__attribute__((visibility("default")))', "API"))
    style = "{BasedOnStyle: LLVM, ColumnLimit: 100, AllowShortFunctionsOnASingleLine: None}"
    res = subprocess.run(["clang-format", f"--style={style}"], input="\n".join(text),
                         capture_output=True, text=True)
    return res.stdout.rstrip().splitlines()


def section(title, lines):
    bar = "=" * 72
    return [f"/* {bar}\n * {title}\n * {bar} */"] + format_block(lines) + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuddle", default=str(ROOT.parent / "G-AIA-200-COT-2-1-cuddle-29"))
    args = ap.parse_args()
    api = ROOT / "api"
    out = ['/**', ' * @file', ' * @brief Tous les prototypes du projet, à lire : généré par tools/gen_protos.py.',
           ' *', ' * Ne pas modifier à la main et ne pas inclure. Les listes .def sont développées.',
           ' * Les modules non codés (layers, cnn, nn, models, optim) n\'ont que leurs prototypes.', ' */', '']
    for mod in MODULES:
        src = f'#include "src/{mod}/include/main.h"\n'
        text = preprocess('#include "include/main.h"\n' + src, [api, api / "include", api / "src"])
        out += section(f"Module {mod}", project_lines(text, str(api / "src" / mod)))
    out += section("Modules d'erreur et communs", project_lines(
        preprocess('#include "include/main.h"\n', [api, api / "include", api / "src"]), str(api / "include")))
    cud = Path(args.cuddle)
    if (cud / "include/cuddle.h").exists():
        text = preprocess('#include "cuddle.h"\n', [cud / "include", api / "include", api / "src"])
        out += section("cuddle (tables de données)", project_lines(text, str(cud / "include")))
    planned = (ROOT / "tools/protos_phases.txt").read_text()
    out += [planned, ""]
    (ROOT / "PROTOTYPES.h").write_text("\n".join(out))
    print("PROTOTYPES.h:", len(out), "lignes")


main()
