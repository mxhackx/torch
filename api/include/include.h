/**
 * @file
 * @brief Headers standards et macros communes (API, PRINTF_FMT).
 */
#ifndef INCLUDE_H
    #define INCLUDE_H
    #include <stddef.h>
    #include <stdio.h>
    #include <stdint.h>
    #include <stdlib.h>
    #include <stdarg.h>
    #include <stdbool.h>
    #include <string.h>
    #include <inttypes.h>
    #include <math.h>
    #include <float.h>
/** @brief Exporte un symbole de la bibliothèque. */
    #define API __attribute__((visibility("default")))
/** @brief Fait vérifier un format printf par le compilateur. */
    #define PRINTF_FMT(f, a) __attribute__((format(printf, f, a)))
#endif
