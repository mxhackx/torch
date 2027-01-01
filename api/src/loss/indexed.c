/**
 * @file
 * @brief Moteur des pertes d'une ligne de scores et d'une classe entière.
 */
#include "main.h"
#include <string.h>

/**
 * @brief Vérifie les scores et les classes, et copie les classes en int64.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param pred Scores, au moins une dimension, la dernière est celle des classes.
 * @param labels Classes entières, de la forme de pred sans sa dernière dimension.
 * @param out Reçoit la copie des classes (à libérer), NULL en cas d'échec.
 * @return true si tout est valide, false sinon (set_error).
 */
static bool load_labels(const char *caller, const tensor_t *pred, const tensor_t *labels,
                        tensor_t **out)
{
    uint8_t ndim;

    *out = NULL;
    if (!tensor_usable(caller, pred) || !tensor_usable(caller, labels))
        return false;
    ndim = tensor_ndim(pred);
    if (ndim < 1 || tensor_numel(pred) == 0){
        set_error("%s: pred must be a non-empty tensor with at least one dimension", caller);
        return false;
    }
    if (tensor_ndim(labels) != ndim - 1
        || memcmp(tensor_shape(pred), tensor_shape(labels), (ndim - 1) * sizeof(uint64_t)) != 0){
        set_error("%s: labels must have the shape of pred without its last dimension", caller);
        return false;
    }
    if (dtype_is_float(tensor_dtype(labels))){
        set_error("%s: labels must be an integer tensor, not %s", caller,
                  dtype_name(tensor_dtype(labels)));
        return false;
    }
    *out = tensor_cast(labels, DT_INT64);
    return *out != NULL;
}

/**
 * @brief Applique la perte à chaque ligne.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param scores Scores float64 contigus, rows * classes valeurs.
 * @param labels Classes int64, rows valeurs.
 * @param fn Perte d'une ligne.
 * @param rows Nombre de lignes.
 * @param classes Nombre de classes.
 * @param values Reçoit la perte de chaque ligne.
 * @param grads Reçoit les dérivées, rows * classes valeurs.
 * @return true si toutes les lignes sont valides, false sinon (set_error).
 */
static bool run_rows(const char *caller, const double *scores, const int64_t *labels,
                     loss_row_fn fn, size_t rows, size_t classes, double *values, double *grads)
{
    for (size_t r = 0; r < rows; r++){
        if (labels[r] < 0 || (uint64_t)labels[r] >= classes){
            set_error("%s: class %lld out of range [0, %zu) at row %zu", caller,
                      (long long)labels[r], classes, r);
            return false;
        }
        if (!fn(caller, scores + r * classes, classes, (size_t)labels[r], &values[r],
                grads + r * classes))
            return false;
    }
    return true;
}

/**
 * @brief Construit le résultat d'une perte par ligne.
 * @param pred Scores d'origine : donnent la forme et le dtype.
 * @param values Perte de chaque ligne.
 * @param grads Dérivées, rows * classes valeurs ; modifié.
 * @param classes Nombre de classes.
 * @param reduction Mode de réduction des lignes.
 * @param want_grad true pour le gradient, false pour la valeur.
 * @return Le résultat, ou NULL (set_error).
 */
static tensor_t *indexed_finish(const tensor_t *pred, double *values, double *grads,
                                size_t classes, reduction_t reduction, bool want_grad)
{
    size_t rows = tensor_numel(pred) / classes;
    double scalar;

    if (want_grad){
        scalar = loss_scale(reduction, rows);
        for (size_t i = 0; i < rows * classes; i++)
            grads[i] *= scalar;
        return loss_make(tensor_dtype(pred), tensor_ndim(pred), tensor_shape(pred), grads);
    }
    if (reduction == REDUCTION_NONE)
        return loss_make(tensor_dtype(pred), tensor_ndim(pred) - 1, tensor_shape(pred), values);
    scalar = loss_fold(values, rows, reduction);
    return loss_make(tensor_dtype(pred), 0, NULL, &scalar);
}

/**
 * @brief Calcule une perte de classification par ligne, ou son gradient.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param pred Scores (..., classes).
 * @param labels Classes entières (...).
 * @param fn Perte d'une ligne.
 * @param reduction Mode de réduction des lignes.
 * @param want_grad true pour le gradient, false pour la valeur.
 * @return Un nouveau tenseur, ou NULL (set_error).
 * @note Un vecteur de scores est une seule ligne, et sa classe un tenseur de rang 0.
 */
tensor_t *loss_indexed(const char *caller, const tensor_t *pred, const tensor_t *labels,
                       loss_row_fn fn, reduction_t reduction, bool want_grad)
{
    tensor_t *lab = NULL;
    tensor_t *sc = NULL;
    tensor_t *out = NULL;
    double *buf;
    size_t classes;
    size_t rows;

    if (!loss_check_reduction(caller, reduction) || !load_labels(caller, pred, labels, &lab))
        return NULL;
    classes = tensor_shape(pred)[tensor_ndim(pred) - 1];
    rows = tensor_numel(pred) / classes;
    sc = tensor_cast(pred, DT_FLOAT64);
    buf = malloc((rows + rows * classes) * sizeof(*buf));
    if (!buf)
        set_error("%s: allocation failed", caller);
    else if (sc && run_rows(caller, tensor_data(sc), tensor_data(lab), fn, rows, classes,
                            buf, buf + rows))
        out = indexed_finish(pred, buf, buf + rows, classes, reduction, want_grad);
    free(buf);
    tensor_release(sc);
    tensor_release(lab);
    return out;
}
