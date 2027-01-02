#!/usr/bin/env python3
"""Builds the static documentation site from the Markdown files (stdlib only).

Usage: SITE_URL=https://your.domain python3 build_site.py
"""
import html
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "build" / "site"
SITE_URL = os.environ.get("SITE_URL", "https://example.com").rstrip("/")


def project_name():
    """Lit NAME dans project.mk, à la racine du dépôt."""
    text = (ROOT.parent / "project.mk").read_text(encoding="utf-8")
    return re.search(r"^NAME\s*:?=\s*(\S+)", text, re.M).group(1)


SITE_NAME = "lib" + project_name()
# Dans les sources Markdown, "libfrost" désigne la bibliothèque : il est remplacé
# par SITE_NAME à la génération, pour qu'un renommage ne touche que project.mk.
LEGACY_NAME = "libfrost"

# Order of the navigation menu.
PAGES = [
    ("index.md", "Accueil"),
    ("api/index.md", "Démarrage"),
    ("api/operations.md", "Opérations"),
    ("api/linalg.md", "Algèbre linéaire"),
    ("api/random.md", "Aléatoire"),
    ("api/activation.md", "Activations"),
    ("api/proba.md", "Probabilités"),
    ("api/loss.md", "Pertes"),
    ("api/cuddle.md", "Tables de données"),
    ("api/reference.md", "Référence API"),
    ("api/erreurs.md", "Erreurs"),
    ("backend/architecture.md", "Architecture"),
    ("backend/tensor.md", "tensor"),
    ("backend/operations.md", "Opérations (backend)"),
    ("backend/linalg.md", "linalg"),
    ("backend/stats.md", "stats"),
    ("backend/random.md", "random"),
    ("backend/autograd.md", "autograd"),
    ("backend/activation.md", "activation"),
    ("backend/proba.md", "proba"),
    ("backend/loss.md", "loss"),
    ("backend/cuddle.md", "cuddle"),
    ("backend/storage.md", "storage"),
    ("backend/dtype.md", "dtype"),
    ("backend/error.md", "error"),
    ("langage.md", "Langage (vision)"),
]

CSS = """
:root{--bg:#fff;--fg:#1b1f24;--mute:#59636e;--line:#d8dee4;--code:#f6f8fa;--link:#0b5cad}
@media (prefers-color-scheme:dark){:root{--bg:#0f1318;--fg:#e6e9ec;--mute:#9aa4af;
--line:#2b323a;--code:#171d24;--link:#79b8ff}}
*{box-sizing:border-box}
body{margin:0 auto;max-width:46rem;padding:1rem;background:var(--bg);color:var(--fg);
font:1rem/1.6 system-ui,sans-serif}
a{color:var(--link)}
nav ul{display:flex;flex-wrap:wrap;gap:.25rem 1rem;padding:0 0 .75rem;list-style:none;
border-bottom:1px solid var(--line)}
nav a[aria-current]{font-weight:700;color:var(--fg)}
h1,h2{line-height:1.25}h2{margin-top:2rem}
code,pre{font-family:ui-monospace,monospace;font-size:.9em;background:var(--code)}
pre{padding:.75rem;overflow-x:auto;border-radius:6px}pre code{font-size:1em}
.table{overflow-x:auto}table{border-collapse:collapse;width:100%}
th,td{border:1px solid var(--line);padding:.35rem .6rem;text-align:left}
footer{margin-top:3rem;padding-top:.75rem;border-top:1px solid var(--line);color:var(--mute)}
"""


def slug(text):
    return re.sub(r"[^\w]+", "-", text.lower()).strip("-")


def inline(text):
    """Inline Markdown: code spans, bold and links."""
    codes = []

    def keep(match):
        codes.append(f"<code>{html.escape(match.group(1))}</code>")
        return f"\0{len(codes) - 1}\0"

    text = re.sub(r"`([^`]+)`", keep, text)
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)",
        lambda m: f'<a href="{m[2].replace(".md", ".html")}">{m[1]}</a>', text)
    return re.sub("\0(\\d+)\0", lambda m: codes[int(m[1])], text)


def table(rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head = "".join(f'<th scope="col">{inline(c)}</th>' for c in cells[0])
    body = "".join(
        "<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>"
        for row in cells[2:])
    return (f'<div class="table"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>")


def markdown(text):
    """The small Markdown subset used by these docs."""
    lines = text.split("\n")
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            end = lines.index("```", i + 1)
            code = html.escape("\n".join(lines[i + 1:end]))
            out.append(f"<pre><code>{code}</code></pre>")
            i = end + 1
        elif m := re.match(r"(#{1,3}) (.*)", line):
            level = len(m[1])
            out.append(f'<h{level} id="{slug(m[2])}">{inline(m[2])}</h{level}>')
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            out.append(table(rows))
        elif line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith(("- ", "  ")):
                if lines[i].startswith("- "):
                    items.append(lines[i][2:])
                else:
                    items[-1] += " " + lines[i].strip()
                i += 1
            out.append("<ul>" + "".join(f"<li>{inline(t)}</li>" for t in items) + "</ul>")
        elif line.strip():
            para = []
            while i < len(lines) and lines[i].strip() and not re.match(r"```|#|\||- ", lines[i]):
                para.append(lines[i])
                i += 1
            out.append(f"<p>{inline(' '.join(para))}</p>")
        else:
            i += 1
    return "\n".join(out)


def url_of(source):
    path = source.replace(".md", ".html")
    # "dir/index.html" is served as "dir/".
    return f"{SITE_URL}/{path.removesuffix('index.html')}"


def render(source, meta, body):
    up = "../" * source.count("/")
    target = source.replace(".md", ".html")
    nav = "".join(
        f'<li><a href="{up}{s.replace(".md", ".html")}"'
        f'{" aria-current=\"page\"" if s == source else ""}>{label}</a></li>'
        for s, label in PAGES)
    title = html.escape(meta["title"])
    desc = html.escape(meta["description"])
    url = url_of(source)
    crumbs = [("Accueil", url_of("index.md"))]
    if source != "index.md":
        crumbs.append((meta["title"], url))
    data = [
        {"@context": "https://schema.org", "@type": "TechArticle",
         "headline": meta["title"], "description": meta["description"],
         "inLanguage": "fr", "url": url},
        {"@context": "https://schema.org", "@type": "BreadcrumbList",
         "itemListElement": [
             {"@type": "ListItem", "position": n, "name": name, "item": item}
             for n, (name, item) in enumerate(crumbs, 1)]},
    ]
    ld = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    page = f"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<meta name="description" content="{desc}">
<link rel="canonical" href="{url}">
<link rel="icon" type="image/svg+xml" href="{up}assets/favicon.svg">
<meta property="og:type" content="article">
<meta property="og:site_name" content="{SITE_NAME}">
<meta property="og:locale" content="fr_FR">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{desc}">
<meta property="og:url" content="{url}">
<meta name="twitter:card" content="summary">
<script type="application/ld+json">{ld}</script>
<style>{CSS}</style>
</head>
<body>
<header><img src="{up}assets/logo.svg" alt="Logo {SITE_NAME}" width="56" height="56"><nav aria-label="Principale"><ul>{nav}</ul></nav></header>
<main>
{body}
</main>
<footer><p>Documentation de {SITE_NAME}</p></footer>
</body>
</html>
"""
    path = OUT / target
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


def main():
    urls = []
    for source, _ in PAGES:
        text = (ROOT / source).read_text(encoding="utf-8").replace(LEGACY_NAME, SITE_NAME)
        _, front, content = text.split("---\n", 2)
        meta = dict(line.split(": ", 1) for line in front.strip().split("\n"))
        render(source, meta, markdown(content))
        urls.append(url_of(source))
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    for asset in (ROOT / "assets").glob("*.svg"):
        (OUT / "assets" / asset.name).write_bytes(asset.read_bytes())
    entries = "".join(f"<url><loc>{u}</loc></url>\n" for u in urls)
    (OUT / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{entries}</urlset>\n", encoding="utf-8")
    (OUT / "robots.txt").write_text(
        f"User-agent: *\nAllow: /\nSitemap: {SITE_URL}/sitemap.xml\n",
        encoding="utf-8")
    print(f"{len(urls)} pages written to {OUT} (base URL: {SITE_URL})")


if __name__ == "__main__":
    main()
