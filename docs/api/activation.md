---
title: Fonctions d'activation avec libfrost : valeur et dérivée en C
description: Appliquer en C des activations (ReLU, sigmoïde, tanh, GeLU, Leaky ReLU, ELU, softmax, log-softmax) à des tenseurs avec libfrost, avec leur dérivée ou leur produit jacobienne-vecteur.
---
# Fonctions d'activation

Le module `activation` applique des fonctions d'activation à un tenseur. Chaque
résultat est un **nouveau tenseur** à libérer avec `tensor_release`, de la forme de
l'entrée. Il est en `float32` si l'entrée l'est, sinon en `float64`. En cas
d'échec, la fonction retourne `NULL` et `last_error()` donne la cause.

## Élément par élément

| Activation | f(x) | f'(x) en 0 |
| --- | --- | --- |
| `activation_identity` | x | 1 |
| `activation_relu` | max(0, x) | 0 |
| `activation_sigmoid` | 1 / (1 + e^-x) | 0,25 |
| `activation_tanh` | tanh(x) | 1 |
| `activation_gelu` | x Φ(x) | 0,5 |
| `activation_leaky_relu(x, alpha)` | x si x ≥ 0, sinon alpha x | 1 |
| `activation_elu(x, alpha)` | x si x ≥ 0, sinon alpha (e^x − 1) | 1 |

Chaque activation a une jumelle `_grad` qui retourne **f'(x)**, élément par
élément, de la forme de `x`. Elle n'est pas multipliée par un gradient amont.
`alpha` doit être fini.

```c
uint64_t n = 3;
double v[3] = {-1.0, 0.0, 2.0};
tensor_t *x = tensor_from_data(v, sizeof(v), 1, &n, DT_FLOAT64);
tensor_t *y = activation_relu(x);       /* {0, 0, 2} */
tensor_t *d = activation_relu_grad(x);  /* {0, 0, 1} */
```

## Softmax et log-softmax

`activation_softmax` et `activation_log_softmax` agissent sur la **dernière
dimension** : chaque ligne est un échantillon, un tenseur de rang 1 est une seule
ligne. `x` doit être fini.

Leur dérivée est une matrice n × n par ligne. La bibliothèque ne la construit pas :
`activation_softmax_grad(x, upstream)` et `activation_log_softmax_grad(x, upstream)`
retournent directement le **produit jacobienne-vecteur**, dans un tenseur de la
forme de `x`. `upstream` a la forme de `x`. Pour obtenir une colonne de la
jacobienne, passer un vecteur one-hot.

## Erreurs

Les messages suivent `fonction: cause`, par exemple
`activation_elu: alpha must be finite, got inf`. Causes fréquentes : tenseur vide,
`alpha` non fini, `x` non fini pour softmax, `upstream` de forme différente.
