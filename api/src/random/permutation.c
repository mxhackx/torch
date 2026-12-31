/**
 * @file
 * @brief Permutation aléatoire des entiers de 0 à n - 1.
 */
#include "main.h"

/**
 * @brief Crée une permutation aléatoire de 0, 1, ..., n - 1.
 *
 * @param n Nombre d'éléments.
 * @return Un tenseur int64 à une dimension, ou NULL en cas d'échec.
 * @note Mélange de Fisher-Yates : chaque permutation a la même probabilité.
 */
tensor_t *random_permutation(uint64_t n)
{
    tensor_t *tensor = tensor_new(1, &n, DT_INT64);
    int64_t *data;

    if (!tensor)
        return NULL;
    data = tensor_data(tensor);
    for (uint64_t i = 0; i < n; i++)
        data[i] = (int64_t)i;
    for (uint64_t i = n; i > 1; i--){
        uint64_t j = random_below(i);
        int64_t tmp = data[i - 1];

        data[i - 1] = data[j];
        data[j] = tmp;
    }
    return tensor;
}
