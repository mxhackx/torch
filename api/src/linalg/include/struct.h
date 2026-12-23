/**
 * @file
 * @brief Types du module tensor : dtype et tenseur.
 */
#ifndef LINALG_STRUCT_H
    #define LINALG_STRUCT_H
    #include "../../tensor/include/proto.h"
typedef enum {
    NORM_FRO,   /* Frobenius */
    NORM_L1,
    NORM_L2,
    NORM_INF
} norm_type_t;
#endif
