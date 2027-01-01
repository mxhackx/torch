/**
 * @file
 * @brief Pertes de classification sur des probabilités : entropie croisée creuse et Brier.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Vérifie qu'une ligne est une distribution de probabilités.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param row Les probabilités.
 * @param classes Nombre de classes.
 * @return true si chaque valeur est dans [0, 1] et la somme vaut 1, false sinon (set_error).
 */
static bool check_probabilities(const char *caller, const double *row, size_t classes)
{
    double sum = 0.0;

    for (size_t c = 0; c < classes; c++){
        if (!isfinite(row[c]) || row[c] < 0.0 || row[c] > 1.0){
            set_error("%s: probability %g must be in [0, 1]", caller, row[c]);
            return false;
        }
        sum += row[c];
    }
    if (fabs(sum - 1.0) > 1e-6){
        set_error("%s: the probabilities of a row must sum to 1, got %g", caller, sum);
        return false;
    }
    return true;
}

/**
 * @brief Entropie croisée d'une ligne de probabilités et d'une classe.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param row Les probabilités, de somme 1.
 * @param classes Nombre de classes.
 * @param label Classe attendue.
 * @param value Reçoit -log(probabilité de la classe attendue).
 * @param grad Reçoit -1/p pour la classe attendue, 0 ailleurs.
 * @return true si la ligne est valide et p > 0, false sinon (set_error).
 */
static bool sparse_cce_row(const char *caller, const double *row, size_t classes,
                           size_t label, double *value, double *grad)
{
    if (!check_probabilities(caller, row, classes))
        return false;
    if (!(row[label] > 0.0)){
        set_error("%s: the probability of class %zu must be positive", caller, label);
        return false;
    }
    for (size_t c = 0; c < classes; c++)
        grad[c] = 0.0;
    grad[label] = -1.0 / row[label];
    *value = -log(row[label]);
    return true;
}

/**
 * @brief Score de Brier d'une ligne : somme des carrés des écarts au one-hot.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param row Les probabilités, de somme 1.
 * @param classes Nombre de classes.
 * @param label Classe attendue.
 * @param value Reçoit la somme des (p - y)².
 * @param grad Reçoit 2 (p - y) pour chaque classe.
 * @return true si la ligne est valide, false sinon (set_error).
 */
static bool brier_row(const char *caller, const double *row, size_t classes,
                      size_t label, double *value, double *grad)
{
    double diff;

    if (!check_probabilities(caller, row, classes))
        return false;
    *value = 0.0;
    for (size_t c = 0; c < classes; c++){
        diff = row[c] - (c == label ? 1.0 : 0.0);
        *value += diff * diff;
        grad[c] = 2.0 * diff;
    }
    return true;
}

/**
 * @brief Entropie croisée entre des probabilités et des classes.
 * @param pred Probabilités (..., classes), chaque ligne de somme 1.
 * @param labels Indices de classe (...), entiers dans [0, classes[.
 * @param reduction Mode de réduction des lignes.
 * @return Un nouveau tenseur, ou NULL (set_error).
 * @note La probabilité de la classe attendue doit être strictement positive.
 */
tensor_t *loss_sparse_cce(const tensor_t *pred, const tensor_t *labels, reduction_t reduction)
{
    return loss_indexed("loss_sparse_cce", pred, labels, sparse_cce_row, reduction, false);
}

/**
 * @brief Gradient de loss_sparse_cce par rapport aux probabilités.
 * @param pred Probabilités (..., classes).
 * @param labels Indices de classe (...).
 * @param reduction Mode de réduction des lignes.
 * @return Un tenseur de la forme de pred : -1/p (divisé par le nombre de lignes pour la moyenne) sur la bonne classe, 0 ailleurs, ou NULL.
 */
tensor_t *loss_sparse_cce_grad(const tensor_t *pred, const tensor_t *labels,
                               reduction_t reduction)
{
    return loss_indexed("loss_sparse_cce_grad", pred, labels, sparse_cce_row, reduction, true);
}

/**
 * @brief Score de Brier entre des probabilités et des classes.
 * @param pred Probabilités (..., classes), chaque ligne de somme 1.
 * @param labels Indices de classe (...).
 * @param reduction Mode de réduction des lignes.
 * @return Un nouveau tenseur, ou NULL (set_error).
 */
tensor_t *loss_brier(const tensor_t *pred, const tensor_t *labels, reduction_t reduction)
{
    return loss_indexed("loss_brier", pred, labels, brier_row, reduction, false);
}

/**
 * @brief Gradient de loss_brier par rapport aux probabilités.
 * @param pred Probabilités (..., classes).
 * @param labels Indices de classe (...).
 * @param reduction Mode de réduction des lignes.
 * @return Un tenseur de la forme de pred : 2 (p - y), divisé par le nombre de lignes pour la moyenne, ou NULL.
 */
tensor_t *loss_brier_grad(const tensor_t *pred, const tensor_t *labels, reduction_t reduction)
{
    return loss_indexed("loss_brier_grad", pred, labels, brier_row, reduction, true);
}
