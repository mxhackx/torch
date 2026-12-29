---
title: Langage tensoriel : vision et feuille de route
description: Vision d'un langage tensoriel à formes vérifiées dont libtorch serait le runtime : objectifs, syntaxe proposée, état du backend et feuille de route.
---
# Langage tensoriel : vision, conception et feuille de route

*29 décembre 2026. Backend : https://github.com/mxhackx/torch (commit c4b40b4).*

> Un langage où les formes sont vérifiées et où l'entraînement se compile en un programme natif autonome.

**Statut :** ce document décrit une cible. La vitesse supérieure à PyTorch et la couverture matérielle plus large sont des **objectifs non mesurés**.

## 1. Objectifs

- Typage statique avec inférence
- Tenseurs comme types de base ; un scalaire est un tenseur de rang 0
- Dimensions statiques, dynamiques et symboliques
- Autograd, optimiseurs et pertes intégrés
- Fusion des opérations et optimisation natives
- Structures aussi légères qu'en C/C++
- Templates sur les types et les tailles
- Import direct de C, C++ et CUDA
- Compilation AOT et interprétation, avec la même sémantique

Principe : l'utilisateur décrit **quoi** calculer, le compilateur décide **comment**.

## 2. Apports par rapport aux approches habituelles

« Habituel » désigne PyTorch avec Python, ou du C++/CUDA écrit à la main. La colonne « Votre langage » suppose les objectifs atteints.

| Domaine | Habituel | Votre langage | Apport |
|---|---|---|---|
| Langage | Python, plus du C++ pour les parties critiques | Un seul langage, du modèle au kernel | Moins de code de liaison |
| Typage | Dynamique en Python | Statique, avec inférence | Erreurs détectées avant l'exécution |
| Formes | Surtout vérifiées à l'exécution | Dans le type | Couches incompatibles refusées à la compilation |
| Types numériques | `dtype` porté par l'objet | `dtype` connu du compilateur | Pas de conversion surprise, avec des règles strictes |
| Structures | Objets Python avec surcoût | Structures façon C | Moins de mémoire et d'indirections |
| Templates | Python peu vérifié, ou templates C++ complexes | Génériques sur types et tailles | Code réutilisable et spécialisé |
| Interfaces | Classes abstraites, protocoles | `interface`, `abstract`, `parameter` | Contrats vérifiés par le compilateur |
| Autograd | Intégré à PyTorch, absent du C++ ordinaire | Intégré au compilateur | Ni `backward()` ni `zero_grad()` |
| Entraînement | Boucle manuelle ou bibliothèque | `model.fit` | Moins de code répétitif |
| Optimiseurs, pertes | Fournis par PyTorch, à coder en C++ pur | Connus du compilateur | Mise à jour en place et fusionnable |
| Fusion | `torch.compile` ou kernels manuels | Native | Rapide sans annotation |
| Optimisation | Réglages, parfois réécriture | Vectorisation, parallélisme, choix des kernels | Moins d'expertise requise |
| Mémoire | Ramasse-miettes ou gestion manuelle | Durées de vie calculées à la compilation | Consommation prévisible |
| Matériel | Variable selon version et backend | Couverture plus large (objectif) | Portabilité |
| Précision mixte | À activer et configurer | Option de configuration | Plus simple |
| Code natif | Extensions à construire | `import` direct | Réutiliser l'existant |
| Contrôle de flux | Peut gêner la compilation | Compilé | Algorithmes personnalisés rapides |
| Exécution | Interpréteur Python au premier plan | AOT ou interprétation | Prototyper puis livrer le même code |
| Déploiement | Export du modèle, runtime à installer | Binaire autonome, entraînement compris | Embarqué, serveurs légers |
| Performances | Référence actuelle | Supérieures (objectif) | Calculs moins coûteux |

PyTorch sait déjà compiler des modèles exportés en bibliothèques utilisables depuis C++ ([AOTInductor](https://pytorch.org/docs/stable/torch.compiler_aot_inductor)). L'argument distinctif est : écrire, entraîner et déployer sans Python.

## 3. Exemple cible (syntaxe proposée)

```
template<int64_t FEATURES>
class LinearRegression extends Model<FEATURES, 1>:

    parameter Float32[FEATURES, 1] W
    parameter Float32[1] b

    void __init__():
        W = zeros(FEATURES, 1)
        b = zeros(1)

    Float32[dynamic, 1] predict(Float32[dynamic, FEATURES] X):
        return X @ W + b

const int64_t FEATURES = 3
const int64_t SAMPLES = 1000

Float32[SAMPLES, FEATURES] X = random(SAMPLES, FEATURES)
Float32[FEATURES, 1] true_W = [[2.0], [-1.0], [0.5]]
Float32[SAMPLES, 1] Y = X @ true_W + 0.3

LinearRegression<FEATURES> model

TrainingConfig config = TrainingConfig(
    epochs = 1000,
    batch_size = 32,
    optimizer = SGD(learning_rate = 0.01),
    loss = MSE()
)

model.fit(X, Y, config)
print(MSE()(model.predict(X), Y))
```

`Model` fournit `fit` à toutes ses sous-classes.

## 4. Règles à fixer (propositions)

| Sujet | Proposition |
|---|---|
| `Float32`, `String` | Types intégrés |
| Produit scalaire | `dot(a, b)` plutôt que `a . b` |
| Énumérations | Toujours préfixées : `DeviceType.CPU` |
| Membres | Accès implicite à `W`, sans `self.` |
| Diffusion | Règles écrites, erreur sinon |
| `**` | Puissance élément par élément |
| `softmax` | Axe obligatoire |
| Entropie croisée | Attend des logits |
| Conversions | Explicites quand il y a perte de précision |
| Device | Ajouté au type si on veut détecter les mélanges CPU/GPU |
| Réglages d'entraînement | Une seule source : `TrainingConfig` |
| Native | Chaque import déclare ses signatures |

Restent à définir : les opérations dérivables (boucles, conditions, code natif), `save`/`load`, et la liaison des dimensions symboliques.

## 5. État du backend

La bibliothèque compile et ses 434 tests passent (`-O3`, AddressSanitizer et UBSan).

| Langage | libtorch | Remarque |
|---|---|---|
| `A @ B` | `tensor_matmul` | 2 dimensions au plus |
| `*`, `-` | `tensor_mul`, `tensor_sub` | Formes identiques |
| `+ b` | `tensor_add_broadcast` | `tensor_add` ne diffuse pas |
| `A.T` | `tensor_transpose(A, 0, 1)` | |
| `dot` | `tensor_dot` | Résultat de rang 0 |
| `mean`, `sum` | `tensor_mean`, `tensor_sum` | Un axe à la fois |

- **Manquent :** autograd et pertes (types et prototypes seulement), `tensor_randn` (déclaré, non écrit : un appel échoue à l'édition de liens), `random_seed`, optimiseurs, sauvegarde.
- **Types disponibles :** `bool`, `uint8`, `int32`, `int64`, `float32`, `float64`.
- **Device :** CPU seulement.
- **À corriger avant le parallélisme :** compteur de références de `storage` non atomique.
- **Performances :** mesurées dans `bench/resultats.md`. `tensor_matmul` est 1,1 à 1,5 fois plus rapide que NumPy (sans BLAS) à partir de 200x200 ; `add` et `dot` sont 5 à 50 fois plus lents.
- **Nom :** `libtorch` est aussi le nom de la distribution C++ de PyTorch.

## 6. Architecture du frontend

Python : analyse syntaxique, vérification des types et formes, génération de C appelant libtorch.

```c
tensor_t *xw = tensor_matmul(X, W);
tensor_t *y = tensor_add_broadcast(xw, b);
tensor_release(xw);
```

Le code généré doit tester chaque `NULL`, afficher `last_error()` et libérer les temporaires.

## 7. Feuille de route

1. Régression linéaire avec gradient écrit à la main, `W` à zéro, `Float32`, CPU.
2. Vérificateur de formes et templates sur les tailles.
3. Autograd en C et SGD.
4. Réseau à deux couches qui apprend XOR, de bout en bout.
5. Kernels spécialisés et mesures face à NumPy et PyTorch.
6. Adam, fusion, `save`/`load`.
7. GPU, autres optimiseurs, interprétation.

## 8. Public visé

Ceux qui entraînent ou ajustent de petits modèles sur une machine contrainte (robot, capteur, boîtier industriel), et les développeurs C/C++ qui veulent éviter l'écosystème Python. À valider auprès d'utilisateurs réels.
