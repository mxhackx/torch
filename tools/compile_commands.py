#!/usr/bin/env python3
"""Génère api/compile_commands.json, lu par l'éditeur (VS Code, clangd).

Reprend les options du Makefile : chaque source de api/src/<module>/ voit
<module>/include avant api/include ; les tests voient en plus la définition
privée de tensor_t (-include src/tensor/include/main.h).

Usage : python3 tools/compile_commands.py   (ou make compile_commands dans api/)
"""
import json
import pathlib

API = pathlib.Path(__file__).resolve().parent.parent / "api"

def entry(source, extra):
    """Une entrée : le dossier include du module d'abord, puis api/include."""
    relative = str(source.relative_to(API))
    module_include = str((source.parent / "include").relative_to(API))
    args = ["gcc", "-std=c11", "-Wall", "-Wextra", f"-I{module_include}",
            "-I./include"] + extra + ["-c", relative]
    return {"directory": str(API), "arguments": args, "file": relative}


def main():
    entries = [entry(s, []) for s in sorted(API.glob("src/*/*.c"))]
    tests = ["-include", "src/tensor/include/main.h"]
    entries += [entry(s, tests) for s in sorted(API.glob("tests/src/*.c"))]
    (API / "compile_commands.json").write_text(json.dumps(entries, indent=2) + "\n")
    print(f"{len(entries)} entrées écrites dans api/compile_commands.json")


if __name__ == "__main__":
    main()
