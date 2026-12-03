/**
 * @file
 * @brief Structure storage, réservée au module (et à ses tests).
 */
#ifndef STORAGE_STRUCT_H
    #define STORAGE_STRUCT_H
    #include "include.h"
/** @brief Zone d'octets partagée. */
typedef struct storage {
    void *data; /**< Octets, NULL si nbytes vaut 0. */
    size_t nbytes; /**< Taille en octets. */
    size_t refcount; /**< Nombre de références. */
} storage_t;

#endif
