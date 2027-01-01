---
title: Langage tensoriel : vision et feuille de route
description: Vision d'un langage tensoriel à formes vérifiées dont libfrost serait le runtime : objectifs, syntaxe proposée, état du backend et feuille de route.
---
# Langage tensoriel : vision, conception et feuille de route

*29 décembre 2026. Backend : https://github.com/mxhackx/torch (commit c4b40b4).*

> Un langage où les formes sont vérifiées et où l'entraînement se compile en un programme natif autonome.

**Statut :** ce document décrit une cible. La vitesse supérieure à PyTorch et la couverture matérielle plus large sont des **objectifs non mesurés**.

## 1. Objectifs

- Typage statique ; seules les variables locales et globales peuvent s'écrire sans type
- Tenseurs comme types de base ; un scalaire est un tenseur de rang 0
- Dimensions statiques, dynamiques et symboliques
- Autograd, optimiseurs et pertes intégrés
- Fusion des opérations et optimisation natives
- Structures aussi légères qu'en C/C++
- Opérateurs de types à la place des templates : union `|`, intersection `&`, exclusion `^`
- Import direct de C, C++ et CUDA
- Compilation AOT et interprétation, avec la même sémantique

Principe : l'utilisateur décrit **quoi** calculer, le compilateur décide **comment**.

## 2. Apports par rapport aux approches habituelles

« Habituel » désigne PyTorch avec Python, ou du C++/CUDA écrit à la main. La colonne « Votre langage » suppose les objectifs atteints.

| Domaine | Habituel | Votre langage | Apport |
|---|---|---|---|
| Langage | Python, plus du C++ pour les parties critiques | Un seul langage, du modèle au kernel | Moins de code de liaison |
| Typage | Dynamique en Python | Statique ; type obligatoire dans les signatures et les `struct`, facultatif ailleurs | Erreurs détectées avant l'exécution |
| Formes | Surtout vérifiées à l'exécution | Dans le type | Couches incompatibles refusées à la compilation |
| Types numériques | `dtype` porté par l'objet | `dtype` connu du compilateur | Pas de conversion surprise, avec des règles strictes |
| Structures | Objets Python avec surcoût | Structures façon C | Moins de mémoire et d'indirections |
| Types polymorphes | Python peu vérifié, ou templates C++ complexes | Types union (`int64_t \| int32_t`), sans templates | Code réutilisable, sans la complexité des templates |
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

## 3. Programme de référence (syntaxe proposée)

```
# =====================================================================
# Programme complet de référence : Classification, Structures sur Pool,
# Entraînement AOT, Online Learning et Interopérabilité C / Python
# =====================================================================

# 0. Imports natifs et interopérabilité (C11 direct + pont Python optionnel)
import native "fast_norm.c":
    float32_t fast_norm(float32_t[dynamic] v);

import python "matplotlib.pyplot" as plt:
    void plot(float32_t[dynamic] x, float32_t[dynamic] y);
    void savefig(string_t path);

# 1. Constantes et types primitifs explicites (noms C + largeur arbitraire)
const int64_t FEATURES  = 4;
const int64_t CLASSES   = 3;
const int64_t SAMPLES   = 600;
const int64_t TRAIN     = 480;
const int64_t TEST      = 120;
const int64_t MAX_NODES = 64;
const int64_t NULL_NODE = -1;

float32_t lr      = 0.05;               # scalaire = tenseur de rang 0
float32_t epsilon = 1e-7;
int64_t   count   = 0;
int64_t   lo = 0; int64_t hi = 9;       # ; facultatif : plusieurs instructions sur une ligne
string_t  title   = "classification";
byte_t    sep     = ',';                # un octet : 0 à 255
uint9_t   pixel   = 300;                # 0 à 511, stocké dans un uint16_t C
int10_t   delta   = -300;               # -512 à 511, stocké dans un int16_t C
# uint9_t overflow = pixel + 250;       # ERREUR COMPILE : 550 dépasse uint9_t (max 511)

# 2. Algèbre de types : | union, & intersection, ^ exclusion
alias Integer  = int64_t | int32_t | uint8_t;
alias Signed   = int64_t | int32_t;
alias Unsigned = Integer ^ Signed;              # = uint8_t
alias Small    = Integer & (int32_t | uint8_t); # = int32_t | uint8_t

# Échappatoire dynamique bornée (vérifiée à l'exécution, interdite dans forward)
scratch = 0;

# 3. Structures 100 % statiques (disposition mémoire C prévisible)
struct Metrics:
    float32_t loss;
    float32_t accuracy;
    int64_t   epoch;

# Structure de données dynamique bâtie par l'utilisateur via un pool fixe
# (zéro malloc/free manuel, libération automatique à la sortie de portée)
struct TreeNode:
    int64_t | float32_t value;          # union : taille fixe
    int64_t left;
    int64_t right;

struct DecisionTree:
    TreeNode[MAX_NODES] pool;           # bloc contigu pré-alloué (cache-friendly)
    int64_t count;
    int64_t root;

int64_t tree_add_node(ptr_t[DecisionTree] tree, int64_t | float32_t val):
    if tree.count >= MAX_NODES:
        error("Capacité maximale de l'arbre atteinte");
    int64_t idx = tree.count;
    tree.pool[idx] = TreeNode(value = val, left = NULL_NODE, right = NULL_NODE);
    tree.count = tree.count + 1;
    return idx;

# 4. Classe de base des modèles : tenseurs membres entraînables par défaut
class BaseClassifier(Model):
    float32_t[FEATURES, CLASSES] W;
    float32_t[CLASSES] b;
    const float32_t[CLASSES] class_weights = ones(CLASSES); # figé (non entraîné)

    void __init__():
        self.W = random(FEATURES, CLASSES) * 0.01;
        self.b = zeros(CLASSES);

    float32_t[dynamic, CLASSES] forward(float32_t[dynamic, FEATURES] X):
        error("forward doit être redéfinie");

    float32_t[dynamic, CLASSES] predict_proba(float32_t[dynamic, FEATURES] X):
        return softmax(self.forward(X), axis = 1);     # axis obligatoire

    int64_t[dynamic] predict(float32_t[dynamic, FEATURES] X):
        return argmax(self.forward(X), axis = 1);

# 5. Héritage et modèles spécialisés
class SoftmaxClassifier(BaseClassifier):
    float32_t[dynamic, CLASSES] forward(float32_t[dynamic, FEATURES] X):
        return X @ self.W + self.b;               # diffusion explicite

class DeepClassifier(BaseClassifier):
    float32_t[FEATURES, 16] W1;
    float32_t[16] b1;
    float32_t[16, CLASSES] W2;

    void __init__():
        super().__init__();
        self.W1 = random(FEATURES, 16) * 0.1;
        self.b1 = zeros(16);
        self.W2 = random(16, CLASSES) * 0.1;

    float32_t[dynamic, CLASSES] forward(float32_t[dynamic, FEATURES] X):
        # Expression fusionnée par le compilateur (matmul + bias + relu en registres)
        float32_t[dynamic, 16] hidden = relu(X @ self.W1 + self.b1);
        return hidden @ self.W2 + self.b;

# 6. Fonctions libres et polymorphisme par union
float32_t l2_penalty(float32_t[dynamic, dynamic] M):
    return sum(M ** 2);

float32_t accuracy(Integer[dynamic] pred, Integer[dynamic] truth):
    return mean(float32_t(pred == truth));        # conversion bool -> float32_t explicite

Signed first_wrong(Integer[dynamic] pred, Integer[dynamic] truth):
    for int64_t i in range(len(pred)):
        if pred[i] != truth[i]:
            return i;
    return -1;

string_t describe(Metrics m):
    return title + sep + string_t(m.accuracy);

# 7. Perte personnalisée : lissage d'étiquettes (s = poids de la cible uniforme)
class LabelSmoothedCE(Loss):
    float32_t smoothing;

    void __init__(float32_t s = 0.05):
        self.smoothing = s;

    float32_t compute(float32_t[dynamic, CLASSES] logits, int64_t[dynamic] labels):
        # Le compilateur vérifie que `logits` n'est pas issu de `softmax`
        float32_t[dynamic, CLASSES] log_p = log_softmax(logits, axis = 1);
        return (1.0 - self.smoothing) * cross_entropy(logits, labels) - self.smoothing * mean(log_p);

# 8. Export ABI C + Wrapper Python Zero-Copy (génère .so, .h et .py)
export float32_t[dynamic, CLASSES] infer_batch(
    ptr_t[DeepClassifier] model,
    float32_t[dynamic, FEATURES] on DeviceType.CPU inputs
):
    return model.predict_proba(inputs);

# 9. Évaluation typée et construction d'un arbre de diagnostic sur pool
void evaluate(string_t name, BaseClassifier model,
              float32_t[TEST, FEATURES] X, int64_t[TEST] Y):
    int64_t[TEST] pred = model.predict(X);
    float32_t acc = accuracy(pred, Y);
    float32_t loss_val = LabelSmoothedCE()(model.forward(X), Y);

    Metrics m = Metrics(loss = loss_val, accuracy = acc, epoch = 200);
    print(name, "->", describe(m));

    # Construction d'un arbre local pour tracer la première erreur
    DecisionTree audit_tree = DecisionTree(count = 0, root = NULL_NODE);
    audit_tree.root = tree_add_node(addr(audit_tree), 0);

    Signed wrong = first_wrong(pred, Y);
    if wrong >= 0:
        int64_t err_node = tree_add_node(addr(audit_tree), wrong);
        audit_tree.pool[audit_tree.root].left = err_node;
        print("Première erreur enregistrée dans l'arbre à l'index :", wrong);
    # <-- Ici, `audit_tree` et ses 64 nœuds sont libérés automatiquement !

# 10. Pipeline principal : Données, Device, Entraînement AOT & Adaptation Live
void main():
    float32_t[SAMPLES, FEATURES] X = random(SAMPLES, FEATURES);
    float32_t[FEATURES, CLASSES] true_W = random(FEATURES, CLASSES);
    int64_t[SAMPLES] Y = argmax(X @ true_W, axis = 1);

    float64_t[SAMPLES, FEATURES] X64 = float64_t(X);
    # float32_t[SAMPLES, FEATURES] back = X64;   # ERREUR COMPILE : perte de précision

    float32_t[TRAIN, FEATURES] X_train, float32_t[TEST, FEATURES] X_test = split(X, [TRAIN, TEST], axis = 0);
    int64_t[TRAIN] Y_train, int64_t[TEST] Y_test = split(Y, [TRAIN, TEST], axis = 0);

    # Vérification stricte du périphérique dans le type
    float32_t[TRAIN, FEATURES] on DeviceType.CPU X_cpu = X_train;

    TrainingConfig config = TrainingConfig(
        epochs = 200,
        batch_size = 32,
        optimizer = Adam(learning_rate = lr, beta1 = 0.9, beta2 = 0.999),
        loss = LabelSmoothedCE(s = 0.05),
        device = DeviceType.CPU,
        precision = Precision.MIXED,
        strategy = ExecutionStrategy.COMPILED,
        optimization = OptimizationLevel.HIGH,
        seed = 42
    );

    SoftmaxClassifier linear;
    DeepClassifier deep;

    # Entraînement compilé (autograd et mises à jour en place générés en C11)
    linear.fit(X_cpu, Y_train, config);
    deep.fit(X_cpu, Y_train, config);

    evaluate("linear", linear, X_test, Y_test);
    evaluate("deep", deep, X_test, Y_test);

    # Adaptation sur le terrain (On-Device / Online Learning sur nouvelles données)
    float32_t[16, FEATURES] live_X = random(16, FEATURES);
    int64_t[16] live_Y = argmax(live_X @ true_W, axis = 1);
    TrainingConfig online_cfg = TrainingConfig(
        epochs = 5,
        batch_size = 16,
        optimizer = SGD(learning_rate = 0.01),
        loss = LabelSmoothedCE(s = 0.0),
        device = DeviceType.CPU,
        precision = Precision.FLOAT32,
        strategy = ExecutionStrategy.COMPILED,
        optimization = OptimizationLevel.HIGH,
        seed = 42
    );
    deep.fit(live_X, live_Y, online_cfg);

    # Appel natif C11 (fast_norm.c)
    float32_t[FEATURES] u = X_test[0];
    float32_t[FEATURES] v = X_test[1];
    float32_t similarity = dot(u, v) / (fast_norm(u) * fast_norm(v));
    print("Similarité cosinus :", similarity);

    # Visualisation via le pont Python optionnel
    float32_t[4] steps = [1.0, 2.0, 3.0, 4.0];
    float32_t[4] scores = [0.65, 0.78, 0.89, 0.94];
    plt.plot(steps, scores);
    plt.savefig("courbe_apprentissage.png");

    # Sauvegarde autonome (format Safetensors)
    deep.save("deep_classifier.safetensors");

# 11. Exemples garantis rejetés par le compilateur
# float32_t[3, 4] A = zeros(3, 4);
# float32_t[5, 2] B = zeros(5, 2);
# float32_t[3, 2] C = A @ B;                      # ERREUR : formes (3,4) et (5,2) incompatibles
# softmax(X_test);                                # ERREUR : `axis` obligatoire
# cross_entropy(softmax(X_test, axis = 1), Y_test); # ERREUR : attend des logits
# float32_t f = float64_t(1.5);                   # ERREUR : conversion explicite float32_t(...) requise
```

`Model` fournit `fit` à toutes ses sous-classes. L'héritage s'écrit comme en Python : `class Enfant(Parent):`.

## 4. Règles à fixer (propositions)

| Sujet | Proposition |
|---|---|
| `float32_t`, `string_t`, `byte_t` | Types intégrés ; ils portent tous des noms de type C (`int64_t`, `float32_t`…) |
| `byte_t` | Un caractère (`char`), un octet ; `string_t` est une suite de `byte_t` |
| Entiers non signés | `uint8_t`, `uint16_t`, `uint32_t`, `uint64_t`. Un `uint32_t` a le même intervalle positif qu'un `int32_t` : de 0 à 2 147 483 647 (et non 4 294 967 295). Règle à confirmer pour les autres largeurs. |
| Largeurs de N bits | `intN_t` et `uintN_t` pour N de 2 à 64. N est un contrat sur les valeurs, pas une taille mémoire : le compilateur choisit le stockage (8, 16, 32 ou 64 bits), dans le plus petit type C qui contient l'intervalle. `uintN_t` est la partie positive de `intN_t` : de 0 à 2^(N-1) - 1. Exemple : `uint9_t` va de 0 à 255 et se stocke dans le `uint8_t` de C. |
| Dépassement | Sortir de l'intervalle de N bits est une erreur (pas de rebouclage). Un indicateur de compilation signale les opérations qui peuvent dépasser N (comportement exact à définir). |
| Membres d'un `Model` | Les tenseurs membres sont les paramètres entraînables, sans mot-clé |
| Produit scalaire | `dot(a, b)` plutôt que `a . b` |
| Énumérations | Toujours préfixées : `DeviceType.CPU` |
| Membres | Accès par `self.` obligatoire : `self.W`, jamais `W` seul |
| Diffusion | Règles écrites, erreur sinon |
| `**` | Puissance élément par élément |
| `softmax` | Axe obligatoire |
| Entropie croisée | Attend des logits |
| Conversions | Explicites quand il y a perte de précision |
| Device | Ajouté au type si on veut détecter les mélanges CPU/GPU |
| Réglages d'entraînement | Une seule source : `TrainingConfig` |
| Native | Chaque import déclare ses signatures |
| Opérateurs de types | `A \| B` : l'un ou l'autre ; `A & B` : les deux à la fois (l'intersection des deux ensembles) ; `A ^ B` : l'un des deux, mais pas les deux |
| Pointeurs | `ptr_t[T][d1, d2, ...]` : pointeur vers un tenseur de `T` de forme `d1 x d2 x ...` (`ptr_t[float32_t][100, 100, 100] a;`). Le premier crochet donne le type des éléments, le second la forme. Sémantique (propriété, durée de vie, valeur nulle, déréférencement) à définir. |
| Sans type et `any_t` dans `forward` | Interdits : l'autograd et la vérification des formes ont besoin des types |
| Structures et pools | Une `struct` a une disposition mémoire fixe. Les structures de données dynamiques (arbres, listes) se bâtissent dans un tableau de taille fixe (pool), avec des indices à la place des pointeurs |
| Libération | Automatique à la sortie de portée : pas de `malloc` ni de `free` écrits par l'utilisateur |
| `ptr_t[S]` sur une structure | Pointeur vers une `struct` ou une classe ; `addr(x)` donne l'adresse ; l'accès à un champ déréférence automatiquement |
| `export` | Une fonction exportée est visible depuis C (ABI C) ; le compilateur génère le `.so`, le `.h` et un wrapper Python |
| `import python` | Pont optionnel vers Python : le binaire qui l'utilise a besoin de Python à l'exécution |
| Conteneurs (bibliothèque standard) | `list_t[T]`, `dict_t[K, V]`, `tuple_t[T1, T2, ...]`, `set_t[T]`. Génériques intégrés au compilateur (pas de templates écrits par l'utilisateur), éléments typés : `list_t[int64_t] a = [1, 2, 3];`. Un conteneur de types variés passe par une union : `list_t[int64_t \| string_t]`. |
| Compréhensions de listes | Le type de la variable est écrit : `list_t[int64_t] sq = [x * x for int64_t x in range(10) if x > 2];` |
| Lambdas | Paramètres et retour typés : `fn_t[int64_t -> int64_t] double = lambda (int64_t x): x * 2;` Règle de capture des variables à définir. |
| Contrôle de flux | `if` / `elif` / `else`, `while`, `for`, `break`, `continue`. |
| Exceptions | `error("message")` lève une exception de type `Error`. `try:` / `except Type as e:` / `finally:` les rattrapent ; une exception personnalisée hérite de `Exception` (`class ShapeError(Exception):`). Une erreur de libfrost (`last_error()`) devient une exception dans le code généré. |
| `with` | `with file_t f = open("a.txt"):` : l'objet fournit `__enter__` et `__exit__`, appelés à l'entrée et à la sortie du bloc, même en cas d'exception. |
| Décorateurs | `@nom` avant une fonction ou une classe, évalué à la compilation (le langage est compilé d'avance). |
| `self` | Obligatoire pour lire ou écrire un membre dans une méthode (`self.W`, `self.forward(X)`). Il n'est pas écrit dans la liste des paramètres : son type est la classe, connu du compilateur. Un nom nu désigne seulement une variable locale, un paramètre ou une constante globale. |
| Chaînes de formatage | `f"précision = {acc:.2f}"` : de type `string_t`. Le type de chaque expression entre accolades est connu à la compilation. |
| Entiers de taille arbitraire | Un type de la bibliothèque standard (nom à choisir, par exemple `bigint_t`) pour les entiers sans limite comme ceux de Python. Les `intN_t` gardent leur intervalle et lèvent une erreur au dépassement. |
| Reprendre du code Python | Les variables s'écrivent sans type ; les paramètres et les retours prennent `any_t` : `any_t f(any_t a, any_t b):`. Une valeur entière Python prend le type entier de taille arbitraire, un flottant prend `float64_t`, une chaîne `string_t`. Le code est dynamique : plus lent, hors `forward`, sans autograd. |
| Fin d'instruction | Le saut de ligne termine une instruction. Le `;` est facultatif : il permet deux instructions sur une ligne (`a = 1; b = 2`) et reste permis en fin de ligne. Une ligne continue tant qu'une parenthèse, un crochet ou une accolade est ouvert. |
| Variables | Le type est facultatif pour une variable locale ou globale. Avec un type, il est vérifié à la compilation ; sans type (`x = 0;`), la variable est dynamique. Pas d'inférence |
| Signatures et `struct` | Chaque paramètre, retour et champ a un type écrit |
| `any_t` | Accepte n'importe quelle valeur ; permis dans une signature, refusé dans une `struct`. Un type précis est préférable. Vérifié à l'exécution, non suivi par l'autograd et exclu de la vérification des formes |

Restent à définir : les opérations dérivables (boucles, conditions, code natif), `save`/`load`, et la liaison des dimensions symboliques.

**Points à décider**

- `uint9_t` : 0 à 255 (partie positive de `int9_t`, règle de la section 4) ou 0 à 511 (9 bits complets, comme dans le programme) ?
- `ptr_t[S]`, `addr` et le déréférencement automatique : à valider, ils ne couvrent pas encore les pointeurs vers des éléments.
- `import python` contre « sans Python » : à dire clairement dans la présentation du langage.
- Lambdas : capture des variables (par copie, par référence) et durée de vie des fonctions capturées, face à la libération automatique à la sortie de portée.
- Exceptions : mécanisme dans le C généré (codes de retour, ou `setjmp` / `longjmp`) et coût sur le chemin sans erreur.
- Conteneurs et `forward` : une `list_t` ou un `dict_t` est-il autorisé dans `forward` ? Il alloue, et l'autograd ne suit que les tenseurs.
- Conteneur de valeurs quelconques : `list_t[any_t]` ?

### Compatibilité Python : reste à faire

Syntaxe et sémantique non définies :

- **Opérateurs logiques et de test** : `and`, `or`, `not`, `in`, `not in`, `is`, ainsi que `None`, `True` et `False`.
- **Instructions** : `pass`, `assert`, `del`, `global`, `nonlocal`, `match`, l'opérateur `:=`, et le `else` sur une boucle ou un `try`.
- **Arguments** : valeurs par défaut (par exemple `float32_t s = 0.05`), arguments nommés, `*args` et `**kwargs`. Le programme de référence appelle `TrainingConfig(epochs = 200, ...)` avec des arguments nommés, mais la règle n'est pas écrite.
- **Découpage** : `a[1:3]`, `a[::-1]`.
- **Générateurs** : `yield`, et `async` / `await`.
- **Classes** : `@property`, méthodes statiques, héritage multiple, `__str__`, `__repr__`, `__len__` et les autres méthodes spéciales.
- **Exceptions standard** : `ValueError`, `KeyError`, `IndexError`, et `raise X from Y`.

Bibliothèque standard à écrire :

- **Fonctions intégrées** : `len`, `range`, `sorted`, `sum`, `min`, `max`, `enumerate`, `zip`, `map`, `filter`, `abs`, `round`, `isinstance`.
- **Méthodes de chaînes et de conteneurs** : `split`, `join`, `strip`, `append`, `keys`, `items`, `get`, `sort`.
- **Modules** : `math`, `os`, `sys`, `json`, `re`, `random`, `time`, `pathlib`.
- **Fichiers** : `open`, lecture et écriture.

## 5. État du backend

La bibliothèque compile et ses 434 tests passent (`-O3`, AddressSanitizer et UBSan).

| Langage | libfrost | Remarque |
|---|---|---|
| `A @ B` | `tensor_matmul` | 2 dimensions au plus |
| `*`, `-` | `tensor_mul`, `tensor_sub` | Formes identiques |
| `+ b` | `tensor_add_broadcast` | `tensor_add` ne diffuse pas |
| `A.T` | `tensor_transpose(A, 0, 1)` | |
| `dot` | `tensor_dot` | Résultat de rang 0 |
| `mean`, `sum` | `tensor_mean`, `tensor_sum` | Un axe à la fois |

- **Manquent :** autograd et pertes (types et prototypes seulement), optimiseurs, sauvegarde. Le module `random` est complet (`random_randn` remplace l'ancien `tensor_randn`, retiré).
- **Types disponibles :** `bool`, `uint8`, `int32`, `int64`, `float32`, `float64`.
- **Device :** CPU seulement.
- **À corriger avant le parallélisme :** compteur de références de `storage` non atomique.
- **Performances :** mesurées dans `bench/resultats.md`. `tensor_matmul` est 1,1 à 1,5 fois plus rapide que NumPy (sans BLAS) à partir de 200x200 ; `add` et `dot` sont 5 à 50 fois plus lents.
- **Nom :** le projet s'appelait `libtorch`, nom aussi utilisé par la distribution C++ de PyTorch ; il a été renommé `frost`.

## 6. Architecture du frontend

Python : analyse syntaxique, vérification des types et formes, génération de C appelant libfrost.

```c
tensor_t *xw = tensor_matmul(X, W);
tensor_t *y = tensor_add_broadcast(xw, b);
tensor_release(xw);
```

Le code généré doit tester chaque `NULL`, afficher `last_error()` et libérer les temporaires.

## 7. Feuille de route

1. Régression linéaire avec gradient écrit à la main, `W` à zéro, `float32_t`, CPU.
2. Vérificateur de formes et types union.
3. Autograd en C et SGD.
4. Réseau à deux couches qui apprend XOR, de bout en bout.
5. Kernels spécialisés et mesures face à NumPy et PyTorch.
6. Adam, fusion, `save`/`load`.
7. GPU, autres optimiseurs, interprétation.

## 8. Public visé

Ceux qui entraînent ou ajustent de petits modèles sur une machine contrainte (robot, capteur, boîtier industriel), et les développeurs C/C++ qui veulent éviter l'écosystème Python. À valider auprès d'utilisateurs réels.
