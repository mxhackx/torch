/**
 * @file
 * @brief Types du module activation : terme élément par élément et fonction par ligne.
 */
#ifndef ACTIVATION_STRUCT_H
    #define ACTIVATION_STRUCT_H
    #include "../../tensor/include/proto.h"

/**
 * @brief Terme d'une activation élément par élément : valeur et dérivée.
 * @param x Entrée.
 * @param params Paramètres de l'activation (alpha...), NULL s'il n'y en a pas.
 * @param value Reçoit f(x).
 * @param grad Reçoit f'(x).
 */
typedef void (*activation_term_fn)(double x, const double *params, double *value, double *grad);

/**
 * @brief Fonction d'une activation appliquée à une ligne (dernière dimension).
 * @param row Les n valeurs de la ligne.
 * @param n Taille de la ligne, non nulle.
 * @param upstream Gradient venant de l'aval (n valeurs), NULL pour la valeur.
 * @param out Reçoit les n résultats.
 */
typedef void (*activation_row_fn)(const double *row, size_t n, const double *upstream,
                                  double *out);

#endif
