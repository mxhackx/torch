# Documentation

| Contenu | Emplacement |
| --- | --- |
| Doc API (utilisation) | `api/*.md` |
| Doc backend (conception, une page par module) | `backend/*.md` |
| Configuration Doxygen | `Doxyfile` |
| Générateur du site | `build_site.py` |

```sh
make            # site et Doxygen
make site       # build/site/index.html
make doxygen    # build/doxygen/html/index.html
```

Avant de mettre le site en ligne, donner son adresse réelle, utilisée par les
URL canoniques, le sitemap et `robots.txt` :

```sh
SITE_URL=https://votre.domaine make site
```

Les pages Markdown sont la source du site. Chacune commence par `title` et
`description`. Une nouvelle page s'ajoute aussi dans `PAGES` (`build_site.py`).
