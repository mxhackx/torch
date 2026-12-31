/**
 * @file
 * @brief Mélange en place des tranches d'un tenseur le long d'un axe.
 */
#include <string.h>
#include "main.h"

/**
 * @brief Passe à la position suivante dans les dimensions autres que axis.
 *
 * @param t Tenseur valide.
 * @param axis Dimension laissée de côté.
 * @param idx Indices courants, modifiés sur place.
 * @return true s'il reste une position, false après la dernière.
 */
static bool next_lane(const tensor_t *t, int axis, uint64_t *idx)
{
    for (int d = t->ndim - 1; d >= 0; d--){
        if (d == axis)
            continue;
        if (++idx[d] != t->shape[d])
            return true;
        idx[d] = 0;
    }
    return false;
}

/**
 * @brief Échange deux tranches d'un tenseur le long d'un axe.
 *
 * @param t Tenseur non vide.
 * @param axis Axe des tranches.
 * @param i Indice de la première tranche.
 * @param j Indice de la seconde tranche.
 * @note Les positions viennent des strides : une vue non contiguë convient.
 */
static void swap_slices(tensor_t *t, int axis, uint64_t i, uint64_t j)
{
    uint64_t idx[MAX_NDIM] = {0};
    char *base = storage_data(t->storage);
    size_t size = dtype_size(t->dtype);
    uint8_t tmp[8];
    char *a;
    char *b;

    do {
        idx[axis] = i;
        a = base + tensor_byte_offset(t, idx);
        idx[axis] = j;
        b = base + tensor_byte_offset(t, idx);
        memcpy(tmp, a, size);
        memcpy(a, b, size);
        memcpy(b, tmp, size);
    } while (next_lane(t, axis, idx));
}

/**
 * @brief Mélange les tranches d'un tenseur le long d'un axe, sur place.
 *
 * @param t Tenseur à mélanger.
 * @param axis Axe des tranches, négatif depuis la fin.
 * @return true en cas de succès, false si t ou axis est invalide.
 * @note Chaque tranche garde son contenu : seul leur ordre change (comme
 * numpy.random.shuffle). Mélange de Fisher-Yates. Une vue partage son storage :
 * mélanger une vue modifie aussi le tenseur d'origine.
 */
bool random_shuffle(tensor_t *t, int axis)
{
    uint64_t n;
    int given = axis;

    if (!tensor_usable("random_shuffle", t))
        return false;
    if (axis < 0)
        axis += t->ndim;
    if (axis < 0 || axis >= t->ndim){
        set_error("random_shuffle: axis %d is out of range for a tensor of %d dimensions",
            given, t->ndim);
        return false;
    }
    n = t->shape[axis];
    if (n < 2 || t->numel == 0)
        return true;
    for (uint64_t i = n - 1; i > 0; i--){
        uint64_t j = random_below(i + 1);

        if (j != i)
            swap_slices(t, axis, i, j);
    }
    return true;
}
