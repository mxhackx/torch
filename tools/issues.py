#!/usr/bin/env python3
"""Prints the open problems of ISSUES.md as a table in the terminal."""
import re
import shutil
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def open_rows():
    text = (ROOT / "ISSUES.md").read_text(encoding="utf-8")
    section = text.split("## Ouverts", 1)[1].split("\n## ", 1)[0]
    lines = [line for line in section.split("\n") if line.startswith("|")]
    for line in lines[2:]:
        yield [c.strip().replace("\\|", "|")
               for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def broken_links(cell):
    """Links that no longer point to an existing line."""
    for target, number in re.findall(r"\]\(([^)#]+)#L(\d+)\)", cell):
        path = ROOT / target
        if not path.is_file() or int(number) > len(path.read_text().splitlines()):
            yield f"{target}:{number}"


def plain(cell):
    cell = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cell)
    return cell.replace("`", "")


def draw(rows):
    headers = ["N°", "Gravité", "Erreur", "Lignes", "Correctifs possibles"]
    total = max(shutil.get_terminal_size((110, 20)).columns, 80)
    rest = total - (2 + 10 + 16) - 3 * len(headers) - 1
    widths = [2, 10, rest // 2, 16, rest - rest // 2]
    rule = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells, tests=None):
        wrapped = [textwrap.wrap(c, w) or [""] for c, w in zip(cells, widths)]
        wrapped[3] = cells[3].split(", ")
        for n in range(max(map(len, wrapped))):
            print("| " + " | ".join(
                (c[n] if n < len(c) else "").ljust(w)
                for c, w in zip(wrapped, widths)) + " |")
        if tests:
            # Full-width line under the row, split between the columns' edges.
            inner = len(rule) - 4
            for text in textwrap.wrap("Tests : " + tests, inner,
                    break_on_hyphens=False):
                print("| " + text.ljust(inner) + " |")
        print(rule)

    print(rule)
    line(headers)
    for row in rows:
        cells = [plain(c) for c in row]
        line(cells[:5], cells[5])


def main():
    rows = list(open_rows())
    if not rows:
        print("Aucun problème ouvert.")
        return
    draw(rows)
    print(f"{len(rows)} problème(s) ouvert(s). Détail : ISSUES.md")
    for row in rows:
        for link in broken_links(row[3]):
            print(f"Attention, n° {row[0]} : ligne introuvable ({link})")


if __name__ == "__main__":
    main()
