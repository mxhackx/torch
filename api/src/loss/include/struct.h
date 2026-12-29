/**
 * @file
 * @brief Types du module loss : mode de réduction d'une perte.
 */
#ifndef LOSS_STRUCT_H
    #define LOSS_STRUCT_H
    #include "../../tensor/include/proto.h"

/** @brief Façon de ramener une perte élément par élément à un résultat. */
typedef enum reduction {
    REDUCTION_NONE = 0, /**< Aucune : un tenseur de la forme des entrées. */
    REDUCTION_MEAN, /**< Moyenne de tous les éléments : un scalaire. */
    REDUCTION_SUM, /**< Somme de tous les éléments : un scalaire. */
    REDUCTION_COUNT /**< Nombre de modes : sert à valider. */
} reduction_t;

#endif
