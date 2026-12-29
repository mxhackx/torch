/**
 * @file
 * @brief Définition privée de tensor_t, réservée à la bibliothèque.
 */
#ifndef TENSOR_PRIVATE_H
    #define TENSOR_PRIVATE_H
    #include "struct.h"

/**
 * @brief Définition de tensor_t : vue typée sur un storage.
 *
 * @note Jamais incluse par les headers publics (api/include/) : un utilisateur
 * ne peut donc ni lire ni modifier ces champs, seulement passer par les
 * accesseurs. Les shape et strides ne changent pas après la création.
 */

struct tensor {
    storage_t *storage; /**< Données. */
    size_t offset; /**< Premier élément, en éléments. */
    uint64_t numel; /**< Nombre d'éléments, 0 si vide, fixé à la création. */
    dtype_t dtype; /**< Type des éléments. */
    uint8_t ndim; /**< Nombre de dimensions. */
    bool contiguous; /**< true si les éléments sont rangés d'un bloc, en ordre ligne ; fixé à la création. */
    uint64_t shape[MAX_NDIM]; /**< Taille de chaque dimension, ordre (z, y, x). */
    uint64_t strides[MAX_NDIM]; /**< Pas de chaque dimension, en éléments. */
};
#endif
