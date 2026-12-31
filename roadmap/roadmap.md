# Roadmap

## Étape 1 : Verrouiller le moteur CPU (libtorch C11)

- **Parallélisme sûr** : rendre le compteur de références de `storage` atomique (`stdatomic.h`) et ajouter le drapeau `owns_data` pour les vues externes sans copie.
- **Performance brute** : remplacer le dispatch générique lent sur `tensor_add`, `tensor_dot` et `tensor_matmul` par des fast paths contigus avec pointeurs `restrict`, alignement 64 octets, parallélisme multi-cœur (OpenMP / threads POSIX) et vectorisation SIMD (`-O3 -march=native`).
- **Cœur d'apprentissage** : implémenter l'autograd dynamique en C, les fonctions de perte (MSE, cross_entropy), les optimiseurs (SGD, Adam) et la sérialisation des poids (format Safetensors).

## Étape 2 : Construire le compilateur en C11 (v1 CPU)

- **Frontend** : arène mémoire dédiée au compilateur, Lexer (gestion de l'indentation) et Parser construisant l'AST complet de la syntaxe.
- **Analyseur sémantique** (la valeur ajoutée) : résolution de l'algèbre de types (`|`, `&`, `^`), vérification des intervalles (`uint9_t`, `int10_t`), vérification statique des formes (`[M, K] @ [K, N]`), du device (CPU/GPU) et des garde-fous métier (`axis` obligatoire, rejet de `softmax` dans `cross_entropy`).
- **Backend C11 et fusion** : fusion des chaînes d'opérations élémentaires (`X @ W + b`, `relu`), libération automatique des temporaires et des pools fixes (`TreeNode`) en fin de portée, génération du code `.c` propre et compilation via gcc/clang.
- **Validation de bout en bout** : compiler et exécuter le programme complet de classification (`DeepClassifier`) en un binaire autonome sans Python.

## Étape 3 : Ouvrir l'accélération matérielle (GPU, NPU, TPU)

- **Abstraction de périphérique (Device)** : étendre `storage` pour gérer la mémoire distante (VRAM) et les transferts explicites (CPU <-> GPU).
- **Backends spécialisés** : brancher les noyaux CUDA (NVIDIA) en priorité, puis ajouter les interfaces vers les accélérateurs (ROCm, Metal, NPU/TPU via API constructeurs ou MLIR/C++).

## Étape 4 : Déployer le pont Python (pip zero-copy)

- **Binding natif C** (`<Python.h>`) : exposer les tenseurs et les modèles compilés à Python via le Buffer Protocol (`__array_interface__`) et DLPack pour échanger des données avec NumPy et PyTorch sans copie mémoire.
- **Génération d'export** : permettre au compilateur de produire automatiquement un `.so`/`.dll`, un `.h` et un wrapper Python prêt à l'emploi.

## Étape 5 : Outiller l'écosystème et prouver la valeur (adoption)

- **Benchmarks publics** : comparer temps d'entraînement, consommation RAM et taille de binaire face à PyTorch et NumPy sur des cas réels (classification, petit LLM, embarqué).
- **Confort développeur (DX)** : serveur de langage (LSP) pour afficher les erreurs de formes directement dans VS Code, gestionnaire de modules simple et documentation complète.
