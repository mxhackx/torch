#!/usr/bin/env python3
"""Mirrors ISSUES.md to GitHub issues, using the gh command line tool.

Open rows are created or updated, resolved rows are closed. Each issue holds a
hidden marker with its number, so running the script twice creates nothing new.

Usage: sync_issues.py [--dry-run]
Environment in GitHub Actions: GH_TOKEN, GITHUB_REPOSITORY, GITHUB_SHA.
"""
import json
import os
import re
import subprocess
import sys

from issues import ROOT, open_rows

LABEL = "suivi"
MARKER = "<!-- issues-md:{} -->"
REPO = os.environ.get("GITHUB_REPOSITORY", "mxhackx/torch")
REF = os.environ.get("GITHUB_SHA", "main")


def resolved_numbers():
    text = (ROOT / "ISSUES.md").read_text(encoding="utf-8")
    section = text.split("## Résolus", 1)[1].split("\n## ", 1)[0]
    return {int(n) for n in re.findall(r"^\| *(\d+) *\|", section, re.M)}


def absolute_links(cell):
    return re.sub(r"\]\((?!https?://)([^)]+)\)",
        lambda m: f"](https://github.com/{REPO}/blob/{REF}/{m[1]})", cell)


def wanted():
    """number -> (title, body, gravity label) for every open row."""
    result = {}
    for number, gravity, name, lines, fixes, tests in open_rows():
        title = f"[{number}] {name.replace('`', '')}"[:250]
        places = "\n".join(f"- {link}" for link in absolute_links(lines).split(", "))
        body = (f"{MARKER.format(number)}\n**Gravité :** {gravity}\n\n"
                f"{name}\n\n### Lignes\n{places}\n\n"
                f"### Correctifs possibles\n{fixes}\n\n### Tests\n{tests}\n\n"
                "---\n*Synchronisé depuis `ISSUES.md` : modifier ce fichier, "
                "pas cette description.*\n")
        result[int(number)] = (title, body, f"gravité: {gravity.lower()}")
    return result


def gh(*args, body=None):
    done = subprocess.run(["gh", *args], input=body, text=True,
        capture_output=True)
    if done.returncode != 0:
        sys.exit(f"gh {' '.join(args[:3])}: {done.stderr.strip()}")
    return done.stdout


def existing():
    """number -> issue already on GitHub, found by its marker."""
    listed = json.loads(gh("issue", "list", "--label", LABEL, "--state", "all",
        "--limit", "500", "--json", "number,title,body,state,labels"))
    found = {}
    for issue in listed:
        match = re.search(r"<!-- issues-md:(\d+) -->", issue["body"])
        if match:
            found[int(match[1])] = issue
    return found


def same_body(a, b):
    """Ignores the commit in the links and the line endings of GitHub."""
    def normal(text):
        text = re.sub(r"/blob/[0-9a-f]{40}/", "/blob/main/", text)
        return text.replace("\r\n", "\n").strip()
    return normal(a) == normal(b)


def update(issue, title, body, gravity):
    ref = str(issue["number"])
    if issue["state"] == "CLOSED":
        gh("issue", "reopen", ref)
        print(f"rouverte : #{ref} {title}")
    labels = {label["name"] for label in issue["labels"]}
    old = sorted(x for x in labels if x.startswith("gravité: ") and x != gravity)
    if (issue["title"] == title and same_body(issue["body"], body)
            and gravity in labels and not old):
        return
    args = ["issue", "edit", ref, "--title", title, "--body-file", "-",
            "--add-label", gravity]
    if old:
        args += ["--remove-label", ",".join(old)]
    gh(*args, body=body)
    print(f"mise à jour : #{ref} {title}")


def main():
    rows = wanted()
    if "--dry-run" in sys.argv:
        for number, (title, body, gravity) in sorted(rows.items()):
            print(f"=== {title}\nétiquettes : {LABEL}, {gravity}\n\n{body}")
        print(f"{len(rows)} issue(s) ouverte(s). Rien n'a été envoyé.")
        return
    found = existing()
    for label in sorted({LABEL} | {g for _, _, g in rows.values()}):
        gh("label", "create", label, "--force")
    for number, (title, body, gravity) in sorted(rows.items()):
        if number in found:
            update(found[number], title, body, gravity)
        else:
            gh("issue", "create", "--title", title, "--body-file", "-",
                "--label", f"{LABEL},{gravity}", body=body)
            print(f"créée : {title}")
    for number in sorted(resolved_numbers() - set(rows)):
        issue = found.get(number)
        if issue and issue["state"] == "OPEN":
            gh("issue", "close", str(issue["number"]), "--comment",
                "Marqué comme résolu dans `ISSUES.md`.")
            print(f"fermée : #{issue['number']} {issue['title']}")


if __name__ == "__main__":
    main()
