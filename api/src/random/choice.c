/**
 * @file
 * @brief Tirage d'éléments d'un tenseur, avec ou sans remise, pondéré ou non.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "main.h"

/**
 * @brief Lit les probabilités dans un tableau de double.
 *
 * @param probs Tenseur flottant à une dimension de n éléments, positifs ou nuls.
 * @param n Nombre d'éléments attendu.
 * @return Un tableau alloué (à libérer avec free), ou NULL en cas d'échec.
 * @note Les poids n'ont pas besoin de sommer à 1 : ils sont normalisés.
 */
static double *read_weights(const tensor_t *probs, uint64_t n)
{
    double *w;
    double total = 0;
    union { float f; double d; } v;

    if (!tensor_usable("random_choice", probs))
        return NULL;
    if (tensor_ndim(probs) != 1 || tensor_numel(probs) != n || !dtype_is_float(tensor_dtype(probs))){
        set_error("random_choice: probs must be a 1-D float tensor of %llu elements",
            (unsigned long long)n);
        return NULL;
    }
    w = malloc(n * sizeof(double));
    if (!w){
        set_error("random_choice: cannot allocate the weights");
        return NULL;
    }
    for (uint64_t i = 0; i < n; i++){
        int64_t idx = (int64_t)i;

        tensor_get(probs, &idx, 1, &v);
        w[i] = tensor_dtype(probs) == DT_FLOAT32 ? (double)v.f : v.d;
        total += w[i];
        if (!(w[i] >= 0) || !isfinite(w[i])){
            set_error("random_choice: probs[%llu] = %g is not a finite value >= 0",
                (unsigned long long)i, w[i]);
            free(w);
            return NULL;
        }
    }
    if (!(total > 0) || !isfinite(total)){
        set_error("random_choice: the probabilities sum to %g, expected a positive finite sum", total);
        free(w);
        return NULL;
    }
    return w;
}

/**
 * @brief Tire des indices sans remise, tous également probables.
 *
 * @param idx Sortie : count indices distincts.
 * @param n Nombre d'éléments.
 * @param count Nombre d'indices à tirer, au plus n.
 * @return true en cas de succès, false si l'allocation échoue.
 * @note Mélange de Fisher-Yates arrêté après count pas.
 */
static bool draw_without_replace(uint64_t *idx, uint64_t n, uint64_t count)
{
    uint64_t *pool = malloc(n * sizeof(uint64_t));

    if (!pool){
        set_error("random_choice: cannot allocate the index pool");
        return false;
    }
    for (uint64_t i = 0; i < n; i++)
        pool[i] = i;
    for (uint64_t i = 0; i < count; i++){
        uint64_t j = i + random_below(n - i);
        uint64_t tmp = pool[i];

        pool[i] = pool[j];
        pool[j] = tmp;
        idx[i] = pool[i];
    }
    free(pool);
    return true;
}

/**
 * @brief Tire des indices avec remise selon des poids.
 *
 * @param idx Sortie : count indices.
 * @param w Poids (modifiés : remplacés par leurs sommes cumulées).
 * @param n Nombre d'éléments.
 * @param count Nombre d'indices à tirer.
 */
static void draw_weighted_with_replace(uint64_t *idx, double *w, uint64_t n, uint64_t count)
{
    uint64_t lo;
    uint64_t hi;
    double target;

    for (uint64_t i = 1; i < n; i++)
        w[i] += w[i - 1];
    for (uint64_t k = 0; k < count; k++){
        target = random_next_double() * w[n - 1];
        lo = 0;
        hi = n - 1;
        while (lo < hi){
            uint64_t mid = lo + (hi - lo) / 2;

            if (w[mid] > target)
                hi = mid;
            else
                lo = mid + 1;
        }
        idx[k] = lo;
    }
}

/**
 * @brief Tire des indices sans remise selon des poids.
 *
 * @param idx Sortie : count indices distincts.
 * @param w Poids (modifiés : un poids tiré passe à 0).
 * @param n Nombre d'éléments.
 * @param count Nombre d'indices à tirer.
 * @return true en cas de succès, false s'il reste moins de count poids non nuls.
 */
static bool draw_weighted_without_replace(uint64_t *idx, double *w, uint64_t n, uint64_t count)
{
    double total;
    double target;
    double acc;
    uint64_t pick;

    for (uint64_t k = 0; k < count; k++){
        total = 0;
        for (uint64_t i = 0; i < n; i++)
            total += w[i];
        if (!(total > 0)){
            set_error("random_choice: only %llu probabilities are non-zero, %llu requested without replacement",
                (unsigned long long)k, (unsigned long long)count);
            return false;
        }
        target = random_next_double() * total;
        acc = 0;
        pick = n;
        for (uint64_t i = 0; i < n; i++){
            acc += w[i];
            if (w[i] > 0 && acc > target){
                pick = i;
                break;
            }
            pick = w[i] > 0 ? i : pick;
        }
        idx[k] = pick;
        w[pick] = 0;
    }
    return true;
}

/**
 * @brief Copie les éléments choisis dans un nouveau tenseur.
 *
 * @param source Tenseur à une dimension.
 * @param idx Indices des éléments à copier.
 * @param count Nombre d'indices.
 * @return Un nouveau tenseur de count éléments, ou NULL en cas d'échec.
 */
static tensor_t *gather(const tensor_t *source, const uint64_t *idx, uint64_t count)
{
    tensor_t *out = tensor_new(1, &count, tensor_dtype(source));
    size_t size;
    char *data;
    uint8_t buf[8];

    if (!out)
        return NULL;
    size = dtype_size(tensor_dtype(source));
    data = tensor_data(out);
    for (uint64_t i = 0; i < count; i++){
        int64_t at = (int64_t)idx[i];

        tensor_get(source, &at, 1, buf);
        memcpy(data + i * size, buf, size);
    }
    return out;
}

/**
 * @brief Tire des éléments d'un tenseur à une dimension.
 *
 * @param t Tenseur à une dimension, non vide.
 * @param count Nombre d'éléments à tirer.
 * @param replace true pour tirer avec remise ; sinon count ne dépasse pas la taille de t.
 * @param probs Probabilités de chaque élément (tenseur flottant à une dimension
 * de même taille), ou NULL pour des éléments également probables.
 * @return Un tenseur de count éléments de même dtype que t, ou NULL en cas d'échec.
 * @note Les probabilités sont normalisées : elles n'ont pas besoin de sommer à 1.
 */
tensor_t *random_choice(const tensor_t *t, uint64_t count, bool replace, const tensor_t *probs)
{
    uint64_t n;
    uint64_t *idx;
    double *w = NULL;
    bool ok;
    tensor_t *out = NULL;

    if (!tensor_usable("random_choice", t))
        return NULL;
    n = tensor_numel(t);
    if (tensor_ndim(t) != 1 || n == 0){
        set_error("random_choice: t must be a non-empty 1-D tensor (ndim %d, %llu elements)",
            tensor_ndim(t), (unsigned long long)n);
        return NULL;
    }
    if (!replace && count > n){
        set_error("random_choice: cannot take %llu elements without replacement from %llu",
            (unsigned long long)count, (unsigned long long)n);
        return NULL;
    }
    if (probs && !(w = read_weights(probs, n)))
        return NULL;
    idx = calloc(count ? count : 1, sizeof(uint64_t));
    if (!idx){
        set_error("random_choice: cannot allocate the indices");
        free(w);
        return NULL;
    }
    ok = true;
    if (!w && replace)
        for (uint64_t i = 0; i < count; i++)
            idx[i] = random_below(n);
    else if (!w)
        ok = draw_without_replace(idx, n, count);
    else if (replace)
        draw_weighted_with_replace(idx, w, n, count);
    else
        ok = draw_weighted_without_replace(idx, w, n, count);
    if (ok)
        out = gather(t, idx, count);
    free(idx);
    free(w);
    return out;
}
