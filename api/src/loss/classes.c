/**
 * @file
 * @brief Pertes de classification sur des scores : entropie croisée et NLL.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Entropie croisée d'une ligne de scores bruts (logits).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param row Les scores, finis.
 * @param classes Nombre de classes.
 * @param label Classe attendue.
 * @param value Reçoit log(somme des exp) - score de la classe attendue.
 * @param grad Reçoit softmax - one-hot.
 * @return true si les scores sont finis, false sinon (set_error).
 * @note Calcul stable : le maximum est retiré avant les exponentielles.
 */
static bool cross_entropy_row(const char *caller, const double *row, size_t classes,
                              size_t label, double *value, double *grad)
{
    double max = row[0];
    double sum = 0.0;

    for (size_t c = 0; c < classes; c++){
        if (!isfinite(row[c])){
            set_error("%s: scores must be finite, got %g", caller, row[c]);
            return false;
        }
        max = row[c] > max ? row[c] : max;
    }
    for (size_t c = 0; c < classes; c++){
        grad[c] = exp(row[c] - max);
        sum += grad[c];
    }
    *value = log(sum) + max - row[label];
    for (size_t c = 0; c < classes; c++)
        grad[c] = grad[c] / sum - (c == label ? 1.0 : 0.0);
    return true;
}

/**
 * @brief Log-vraisemblance négative d'une ligne de log-probabilités.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param row Les log-probabilités, non positives.
 * @param classes Nombre de classes.
 * @param label Classe attendue.
 * @param value Reçoit l'opposé du score de la classe attendue.
 * @param grad Reçoit -1 pour la classe attendue, 0 ailleurs.
 * @return true si le score de la classe attendue est valide, false sinon (set_error).
 */
static bool nll_row(const char *caller, const double *row, size_t classes,
                    size_t label, double *value, double *grad)
{
    if (!(row[label] <= 0.0)){
        set_error("%s: log-probability %g must not be positive", caller, row[label]);
        return false;
    }
    for (size_t c = 0; c < classes; c++)
        grad[c] = 0.0;
    grad[label] = -1.0;
    *value = -row[label];
    return true;
}

/**
 * @brief Entropie croisée entre des scores bruts et des classes.
 * @param pred Scores (..., classes), non normalisés.
 * @param labels Indices de classe (...), entiers dans [0, classes[.
 * @param reduction Mode de réduction des lignes.
 * @return Un nouveau tenseur, ou NULL (set_error).
 * @note Un vecteur de scores est une seule ligne. Le calcul est stable pour de grands scores.
 */
tensor_t *loss_cross_entropy(const tensor_t *pred, const tensor_t *labels, reduction_t reduction)
{
    return loss_indexed("loss_cross_entropy", pred, labels, cross_entropy_row, reduction, false);
}

/**
 * @brief Gradient de loss_cross_entropy par rapport aux scores.
 * @param pred Scores (..., classes), non normalisés.
 * @param labels Indices de classe (...).
 * @param reduction Mode de réduction des lignes.
 * @return Un tenseur de la forme de pred (softmax - one-hot, divisé par le nombre de lignes pour la moyenne), ou NULL.
 */
tensor_t *loss_cross_entropy_grad(const tensor_t *pred, const tensor_t *labels,
                                  reduction_t reduction)
{
    return loss_indexed("loss_cross_entropy_grad", pred, labels, cross_entropy_row, reduction,
                        true);
}

/**
 * @brief Log-vraisemblance négative : l'opposé de la log-probabilité de la bonne classe.
 * @param pred Log-probabilités (..., classes), non positives.
 * @param labels Indices de classe (...).
 * @param reduction Mode de réduction des lignes.
 * @return Un nouveau tenseur, ou NULL (set_error).
 */
tensor_t *loss_nll(const tensor_t *pred, const tensor_t *labels, reduction_t reduction)
{
    return loss_indexed("loss_nll", pred, labels, nll_row, reduction, false);
}

/**
 * @brief Gradient de loss_nll par rapport aux log-probabilités.
 * @param pred Log-probabilités (..., classes).
 * @param labels Indices de classe (...).
 * @param reduction Mode de réduction des lignes.
 * @return Un tenseur de la forme de pred : -1 (ou -1/lignes pour la moyenne) sur la bonne classe, 0 ailleurs, ou NULL.
 */
tensor_t *loss_nll_grad(const tensor_t *pred, const tensor_t *labels, reduction_t reduction)
{
    return loss_indexed("loss_nll_grad", pred, labels, nll_row, reduction, true);
}
