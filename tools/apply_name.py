#!/usr/bin/env python3
"""Répercute le nom de project.mk (NAME) dans tout le texte du dépôt.

Le nom actuellement écrit dans les fichiers est lu sur la première ligne du
README ("# lib<nom>"). S'il diffère de NAME, chaque "lib<ancien>" et chaque
"-l<ancien>" devient "lib<NAME>" et "-l<NAME>" (README, CLAUDE.md, docs, bench...).
Les lignes qui racontent l'historique du nom ("s'appelait") et ISSUES.md sont
laissés tels quels.

Usage : python3 tools/apply_name.py [--also ../cuddle ...]   (appelé par make -C docs)
"""
import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP = {"ISSUES.md", "PROTOTYPES.h", "stats.pdf"}


def project_name():
    text = (ROOT / "project.mk").read_text(encoding="utf-8")
    return re.search(r"^NAME\s*:?=\s*(\S+)", text, re.M).group(1)


def written_name():
    first = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0]
    return re.match(r"#\s*lib(\S+)", first).group(1)


def tracked(base):
    out = subprocess.run(["git", "-C", str(base), "ls-files"], capture_output=True, text=True)
    return [base / name for name in out.stdout.split("\n") if name and Path(name).name not in SKIP]


def rewrite(path, old, new):
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return False
    pattern = re.compile(rf"(?<![\w-])(lib|-l){re.escape(old)}\b")
    lines = [l if "s'appelait" in l else pattern.sub(rf"\g<1>{new}", l)
             for l in text.split("\n")]
    result = "\n".join(lines)
    if result != text:
        path.write_text(result, encoding="utf-8")
    return result != text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--also", nargs="*", default=[], help="autres dépôts à mettre à jour")
    args = ap.parse_args()
    new, old = project_name(), written_name()
    if new == old:
        print(f"nom déjà appliqué : {new}")
        return
    changed = 0
    for base in [ROOT] + [Path(p).resolve() for p in args.also]:
        changed += sum(rewrite(f, old, new) for f in tracked(base))
    print(f"{old} -> {new} : {changed} fichiers modifiés")


main()
