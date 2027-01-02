# CLAUDE.md

Ce fichier décrit le rôle de Claude sur ce projet.

## Projet

Bibliothèque de tenseurs en C (C11), construite en `libfrost.so` par `api/Makefile`.

```
torch/
├── api/
│   ├── include/        headers communs
│   ├── src/
│   │   ├── error/      gestion des erreurs (set_error, last_error, clear_error)
│   │   ├── storage/    mémoire et compteur de références
│   │   ├── tensor/     tenseurs et dtypes
│   │   ├── linalg/     algèbre linéaire
│   │   ├── stats/      statistiques
│   │   ├── random/     générateur aléatoire
│   │   ├── layers/     couches à la torch.nn (structure posée)
│   │   ├── cnn/        convolutions et pooling (structure posée)
│   │   ├── nn/         réseaux séquentiels et entraînement (structure posée)
│   │   ├── models/     20 modèles à la scikit-learn (structure posée)
│   │   ├── cuddle/     tables de données en colonnes typées (CSV, filtres, groupby, pont avec tensor)
│   │   ├── proba/      probabilités, combinatoire et lois (51 fonctions)
│   │   ├── activation/ fonctions d'activation et dérivées (9 activations)
│   │   ├── optim/      optimiseurs (structure posée, 30 prévus)
│   │   ├── loss/       fonctions de perte et gradients (29 pertes)
│   │   └── autograd/   graphe de calcul (nœuds, feuilles, opérations, activations et pertes fusionnées, rétropropagation)
│   │       (chaque module a son dossier include/)
│   ├── tests/src/      tests Criterion
│   └── Makefile
├── examples/           programmes d'exemple (cuddle_train.c)
├── bench/              comparaison C / NumPy / Matrix (compare.py, un dossier par fonction)
├── roadmap/            feuille de route du projet (roadmap.md)
├── docs/               documentation et site
├── project.mk          nom du projet (NAME), seul endroit à modifier pour le renommer
├── PROTOTYPES.h        tous les prototypes du projet, généré (tools/gen_protos.py)
├── tools/              scripts du projet (issues.py, compile_commands.py, gen_protos.py, apply_name.py)
├── ISSUES.md           problèmes connus
└── frontend/           environnement virtuel Python
```

## Rôle de Claude

L'auteur du projet est l'architecte : les choix de conception et le code des
fonctionnalités lui reviennent. Claude a quatre missions.

### 1. Tests unitaires

- Gérer **tous** les tests unitaires, avec **Criterion**.
- Les placer dans `api/tests/src/`, un fichier `test_<sujet>.c` par sujet.
- Les lancer avec `make tests_run` dans `api/` (AddressSanitizer et UBSan activés).
- Couvrir les cas normaux, les limites et les erreurs.
- Quand un test révèle un bug, le signaler avec le fichier et la ligne.

### 2. Messages d'erreur

- Mettre un message d'erreur clair dans **chaque fonction** qui peut échouer.
- Utiliser `set_error`, avec le nom de la fonction et la cause :
  `storage_copy_from: 6 bytes requested, storage holds 4`

### 3. Documentation

- **Doxygen** : suivre les fichiers (notamment `src/` et `include/`) et la
  structure du projet.
- **Markdown par module** (`storage`, `tensor`, ...) : décrire les choix
  architecturaux.
- **Petit site optimisé SEO**, en deux parties :
  - *doc API* : comment un développeur utilise la bibliothèque ;
  - *doc backend* : comment elle est conçue en interne.

La documentation est dans `docs/` (voir `docs/README.md`) :

- `docs/api/*.md` et `docs/backend/*.md` : sources du site ;
- `docs/build_site.py` : générateur du site statique (Python, sans dépendance
  ni JavaScript) ;
- `docs/Doxyfile` : configuration Doxygen ;
- `docs/assets/` : logo et favicon (SVG) du README, du site et de Doxygen ;
- `make` dans `docs/` génère le tout dans `docs/build/`.

Quand le code change, mettre à jour les pages concernées.

### 4. Découpage des fichiers

- Au plus **5 fonctions non statiques** et **5 fonctions statiques** par fichier
  `.c` de `api/src/`.
- Quand un fichier dépasse, le découper par thème, sans changer le contenu des
  fonctions, puis relancer les tests.
- Une « fonction dieu » (plus de **60 lignes**) est seule dans son fichier.
- Les fonctions primordiales (`new`, `get`, `set`) sont seules dans leur
  fichier, avec uniquement les fonctions `static` qui les servent.

### Commentaires Doxygen

- Chaque fichier de `api/include/` et `api/src/` commence par un bloc `@file`
  avec `@brief`.
- Chaque fonction est commentée avec `@brief`, `@param`, `@return`, et `@note`
  si besoin.

## À tenir à jour au fil du projet

Après chaque changement du code, vérifier :

| Fichier ou dossier | Quand le modifier |
| --- | --- |
| `ISSUES.md` | Problème trouvé, corrigé, ou lignes déplacées (`make issues`) ; source des issues GitHub (`tools/sync_issues.py`) |
| `api/tests/src/` | Fonction ajoutée ou modifiée |
| `README.md` | Fonctionnalité ajoutée ou retirée, problème majeur corrigé |
| `docs/api/`, `docs/backend/` | Comportement, signature ou fichier modifié |
| `docs/build_site.py` (`PAGES`) | Page ajoutée au site |
| `docs/Doxyfile` | Nouveau dossier de sources |
| `.github/workflows/docs.yml` | Changement de la génération du site |
| `PROTOTYPES.h` | Prototype ajouté, retiré ou modifié : `python3 tools/gen_protos.py` |
| `project.mk` | Renommage du projet : changer `NAME`, puis `python3 tools/apply_name.py` (répercute dans README, CLAUDE.md, docs, bench ; les Makefile le lisent seuls) |
| `.gitignore` | Nouveau type de fichier généré (ex. `api/compile_commands.json`) |
| `CLAUDE.md` | Nouvelle règle ou nouvelle structure |

## Règles de travail

- Les structures d'un module vont dans son `include/struct.h`. `tensor_t` est opaque : sa définition est dans `api/src/tensor/include/private.h`, jamais incluse par un `proto.h` ni un `struct.h` (seulement par les `main.h` de module).
- Les macros-fonctions et les fonctions `static inline` du module tensor vont dans
  `api/src/tensor/include/macros.h`, pas dans `main.h`.
- **Headers : sans permission explicite**, ne créer aucun fichier `.h` ni dossier
  `include/`, et n'ajouter aucun `#include` dans un `.h`. Demander d'abord, même
  quand un découpage de fichiers semble l'exiger.
- Hors de ces trois missions, ne pas modifier le code sans demande explicite.
- Corriger un bug dans le code source demande l'accord de l'auteur.
- Seules les fonctions destinées à l'extérieur de la bibliothèque portent `API`.
  `storage_*` et `dtype_*` restent internes.
- Commits : ne jamais mentionner Claude (ni auteur associé, ni ligne `Co-Authored-By`,
  ni « Generated with »).
- Échanger en français.

