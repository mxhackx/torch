/**
 * @file
 * @brief Pertes d'embeddings sur une paire de vecteurs : contrastive et cosinus.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Calcule la perte contrastive ou son gradient.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param pred Premier vecteur (tout le tenseur).
 * @param target Second vecteur, de la forme de pred.
 * @param label 1 pour une paire semblable, 0 pour une paire différente, ou entre les deux.
 * @param margin Marge, finie.
 * @param want_grad true pour le gradient, false pour la valeur.
 * @return Un nouveau tenseur, ou NULL (set_error).
 */
static tensor_t *contrastive(const char *caller, const tensor_t *pred, const tensor_t *target,
                             double label, double margin, bool want_grad)
{
    tensor_t *p;
    tensor_t *t;
    tensor_t *out = NULL;
    const double *pd;
    const double *td;
    double *grad;
    double dist = 0.0;
    double gap;
    double value;
    size_t n;

    if (!(label >= 0.0 && label <= 1.0) || !isfinite(margin)){
        set_error("%s: label must be in [0, 1] and margin finite, got %g and %g", caller, label, margin);
        return NULL;
    }
    if (!loss_load_pair(caller, pred, target, &p, &t))
        return NULL;
    n = tensor_numel(pred);
    pd = tensor_data(p);
    td = tensor_data(t);
    grad = malloc(n * sizeof(*grad));
    if (!grad)
        set_error("%s: allocation of %zu values failed", caller, n);
    for (size_t i = 0; grad && i < n; i++)
        dist += (pd[i] - td[i]) * (pd[i] - td[i]);
    dist = sqrt(dist);
    gap = margin > dist ? margin - dist : 0.0;
    for (size_t i = 0; grad && i < n; i++)
        grad[i] = 2.0 * label * (pd[i] - td[i])
                  - (dist > 0.0 ? 2.0 * (1.0 - label) * gap * (pd[i] - td[i]) / dist : 0.0);
    value = label * dist * dist + (1.0 - label) * gap * gap;
    if (grad)
        out = want_grad ? loss_make(tensor_dtype(pred), tensor_ndim(pred), tensor_shape(pred), grad)
                        : loss_make(tensor_dtype(pred), 0, NULL, &value);
    free(grad);
    tensor_release(p);
    tensor_release(t);
    return out;
}

/**
 * @brief Calcule le cosinus de deux vecteurs et sa dérivée par rapport au premier.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param n Nombre d'éléments.
 * @param a Premier vecteur.
 * @param b Second vecteur.
 * @param dcos Reçoit la dérivée du cosinus par rapport à a, n valeurs.
 * @return Le cosinus, ramené dans [-1, 1], ou NAN si un vecteur est nul (set_error).
 */
static double cosine(const char *caller, size_t n, const double *a, const double *b, double *dcos)
{
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    double cos;

    for (size_t i = 0; i < n; i++){
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na == 0.0 || nb == 0.0){
        set_error("%s: the cosine similarity is undefined for a zero vector", caller);
        return NAN;
    }
    cos = dot / (sqrt(na) * sqrt(nb));
    for (size_t i = 0; i < n; i++)
        dcos[i] = b[i] / (sqrt(na) * sqrt(nb)) - cos * a[i] / na;
    return cos > 1.0 ? 1.0 : (cos < -1.0 ? -1.0 : cos);
}

/**
 * @brief Calcule la perte cosinus ou son gradient.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param pred Premier vecteur (tout le tenseur).
 * @param target Second vecteur, de la forme de pred.
 * @param label 1 pour une paire semblable, -1 pour une paire différente.
 * @param margin Marge dans [-1, 1].
 * @param want_grad true pour le gradient, false pour la valeur.
 * @return Un nouveau tenseur, ou NULL (set_error).
 */
static tensor_t *cosine_embedding(const char *caller, const tensor_t *pred, const tensor_t *target,
                                  int label, double margin, bool want_grad)
{
    tensor_t *p;
    tensor_t *t;
    tensor_t *out = NULL;
    double *grad;
    double cos;
    double value;
    size_t n;

    if ((label != 1 && label != -1) || !(margin >= -1.0 && margin <= 1.0)){
        set_error("%s: label must be -1 or 1 and margin in [-1, 1], got %d and %g", caller, label, margin);
        return NULL;
    }
    if (!loss_load_pair(caller, pred, target, &p, &t))
        return NULL;
    n = tensor_numel(pred);
    grad = malloc(n * sizeof(*grad));
    if (!grad)
        set_error("%s: allocation of %zu values failed", caller, n);
    else if (!isnan(cos = cosine(caller, n, tensor_data(p), tensor_data(t), grad))){
        value = label == 1 ? 1.0 - cos : (cos > margin ? cos - margin : 0.0);
        for (size_t i = 0; i < n; i++)
            grad[i] = label == 1 ? -grad[i] : (cos > margin ? grad[i] : 0.0);
        out = want_grad ? loss_make(tensor_dtype(pred), tensor_ndim(pred), tensor_shape(pred), grad)
                        : loss_make(tensor_dtype(pred), 0, NULL, &value);
    }
    free(grad);
    tensor_release(p);
    tensor_release(t);
    return out;
}

/**
 * @brief Perte contrastive : label d² + (1 - label) max(0, margin - d)², d la distance.
 * @param pred Premier vecteur, tout le tenseur est un seul vecteur.
 * @param target Second vecteur, de la forme de pred.
 * @param label 1 pour une paire semblable, 0 pour une paire différente, ou entre les deux.
 * @param margin Marge, finie.
 * @return Un scalaire, ou NULL (set_error).
 */
tensor_t *loss_contrastive(const tensor_t *pred, const tensor_t *target, double label,
                           double margin)
{
    return contrastive("loss_contrastive", pred, target, label, margin, false);
}

/**
 * @brief Gradient de loss_contrastive par rapport à pred.
 * @param pred Premier vecteur.
 * @param target Second vecteur.
 * @param label Étiquette de la paire.
 * @param margin Marge.
 * @return Un tenseur de la forme de pred (zéro de la partie « différente » si les vecteurs sont égaux), ou NULL (set_error).
 */
tensor_t *loss_contrastive_grad(const tensor_t *pred, const tensor_t *target, double label,
                                double margin)
{
    return contrastive("loss_contrastive_grad", pred, target, label, margin, true);
}

/**
 * @brief Perte cosinus : 1 - cos si label vaut 1, max(0, cos - margin) si label vaut -1.
 * @param pred Premier vecteur, tout le tenseur est un seul vecteur.
 * @param target Second vecteur, de la forme de pred.
 * @param label 1 pour une paire semblable, -1 pour une paire différente.
 * @param margin Marge dans [-1, 1].
 * @return Un scalaire, ou NULL (set_error, par exemple pour un vecteur nul).
 */
tensor_t *loss_cosine_embedding(const tensor_t *pred, const tensor_t *target, int label,
                                double margin)
{
    return cosine_embedding("loss_cosine_embedding", pred, target, label, margin, false);
}

/**
 * @brief Gradient de loss_cosine_embedding par rapport à pred.
 * @param pred Premier vecteur.
 * @param target Second vecteur.
 * @param label 1 ou -1.
 * @param margin Marge dans [-1, 1].
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 */
tensor_t *loss_cosine_embedding_grad(const tensor_t *pred, const tensor_t *target, int label,
                                     double margin)
{
    return cosine_embedding("loss_cosine_embedding_grad", pred, target, label, margin, true);
}
