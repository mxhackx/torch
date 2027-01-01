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

/**
 * @brief Terme d'une perte élément par élément : valeur et dérivée.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param pred Prédiction.
 * @param target Cible.
 * @param params Paramètres de la perte (delta, gamma...), NULL s'il n'y en a pas.
 * @param value Reçoit la valeur du terme.
 * @param grad Reçoit sa dérivée par rapport à pred.
 * @return true si le couple est valide, false sinon (set_error).
 */
typedef bool (*loss_term_fn)(const char *caller, double pred, double target,
                             const double *params, double *value, double *grad);

/**
 * @brief Perte d'une ligne de scores et d'une classe : valeur et gradient de la ligne.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param row Les scores des classes de la ligne.
 * @param classes Nombre de classes.
 * @param label Classe attendue, dans [0, classes[.
 * @param value Reçoit la perte de la ligne.
 * @param grad Reçoit la dérivée de la perte par rapport à chaque score (classes valeurs).
 * @return true si la ligne est valide, false sinon (set_error).
 */
typedef bool (*loss_row_fn)(const char *caller, const double *row, size_t classes,
                            size_t label, double *value, double *grad);

#endif
