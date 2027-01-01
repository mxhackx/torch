/**
 * @file
 * @brief Outils communs : chargement, vérification de distribution, probabilité par comptage.
 */
#include "main.h"

/**
 * @brief Copie un tenseur non vide en float64 contigu.
 * @param caller Nom de la fonction appelante, pour l'erreur.
 * @param t Tenseur à copier.
 * @param n Reçoit son nombre d'éléments.
 * @return La copie (à libérer avec tensor_release), ou NULL (set_error).
 */
tensor_t *proba_load(const char *caller, const tensor_t *t, size_t *n)
{
    tensor_t *copy;

    if (!tensor_usable(caller, t))
        return NULL;
    if (tensor_numel(t) == 0){
        set_error("%s: the tensor must not be empty", caller);
        return NULL;
    }
    copy = tensor_cast(t, DT_FLOAT64);
    if (copy)
        *n = tensor_numel(copy);
    return copy;
}

/**
 * @brief Vérifie que des valeurs forment une distribution de probabilités.
 * @param caller Nom de la fonction appelante, pour l'erreur.
 * @param p Les probabilités.
 * @param n Leur nombre.
 * @return true si chacune est dans [0, 1] et la somme vaut 1 (à 1e-9), false sinon (set_error).
 */
bool proba_check_distribution(const char *caller, const double *p, size_t n)
{
    double sum = 0.0;

    for (size_t i = 0; i < n; i++){
        if (!(p[i] >= 0.0 && p[i] <= 1.0)){
            set_error("%s: probability %g at index %zu must be in [0, 1]", caller, p[i], i);
            return false;
        }
        sum += p[i];
    }
    if (fabs(sum - 1.0) > 1e-9){
        set_error("%s: the probabilities must sum to 1, got %g", caller, sum);
        return false;
    }
    return true;
}

/**
 * @brief Dit si une valeur appartient à un ensemble.
 * @param set Les éléments de l'ensemble.
 * @param n Leur nombre.
 * @param x La valeur cherchée.
 * @return true si x est égal à un élément.
 */
static bool contains(const double *set, size_t n, double x)
{
    for (size_t i = 0; i < n; i++)
        if (set[i] == x)
            return true;
    return false;
}

/**
 * @brief Charge les événements en float64.
 * @param caller Nom de la fonction appelante, pour l'erreur.
 * @param events Les événements.
 * @param count Leur nombre.
 * @param loaded Reçoit les copies (count pointeurs, NULL en cas d'échec).
 * @param sizes Reçoit leurs tailles.
 * @return true si tout est chargé, false sinon : rien n'est alors à libérer.
 */
static bool load_events(const char *caller, const tensor_t *const *events, size_t count,
                        tensor_t **loaded, size_t *sizes)
{
    for (size_t i = 0; i < count; i++){
        loaded[i] = proba_load(caller, events[i], &sizes[i]);
        if (loaded[i])
            continue;
        while (i > 0)
            tensor_release(loaded[--i]);
        return false;
    }
    return true;
}

/**
 * @brief Compte les résultats de l'espace qui sont dans tous les événements, ou dans au moins un.
 * @param loaded Les événements en float64.
 * @param sizes Leurs tailles.
 * @param count Nombre d'événements.
 * @param all true pour l'intersection, false pour la réunion.
 * @param space Les résultats de l'espace.
 * @param n Taille de l'espace.
 * @return La proportion de résultats retenus.
 */
static double tally(tensor_t *const *loaded, const size_t *sizes, size_t count, bool all,
                    const double *space, size_t n)
{
    size_t kept = 0;
    size_t hits;

    for (size_t i = 0; i < n; i++){
        hits = 0;
        for (size_t e = 0; e < count; e++)
            hits += contains(tensor_data(loaded[e]), sizes[e], space[i]);
        kept += all ? hits == count : hits > 0;
    }
    return (double)kept / (double)n;
}

/**
 * @brief Probabilité, par comptage, d'être dans tous les événements ou dans au moins un.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param space Les résultats de l'espace, supposés équiprobables (non vide).
 * @param events Les événements : chacun liste des résultats.
 * @param count Nombre d'événements, entre 1 et 64.
 * @param all true pour l'intersection, false pour la réunion.
 * @return La proportion de résultats de l'espace retenus, ou NaN (set_error).
 */
double proba_count(const char *caller, const tensor_t *space, const tensor_t *const *events,
                   size_t count, bool all)
{
    tensor_t *loaded[64];
    size_t sizes[64];
    tensor_t *s;
    size_t n = 0;
    double result;

    if (count == 0 || count > 64 || !events){
        set_error("%s: the number of events must be between 1 and 64, got %zu", caller, count);
        return NAN;
    }
    s = proba_load(caller, space, &n);
    if (!s)
        return NAN;
    if (!load_events(caller, events, count, loaded, sizes)){
        tensor_release(s);
        return NAN;
    }
    result = tally(loaded, sizes, count, all, tensor_data(s), n);
    for (size_t i = 0; i < count; i++)
        tensor_release(loaded[i]);
    tensor_release(s);
    return result;
}
