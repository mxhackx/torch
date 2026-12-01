/**
 * @file
 * @brief Prototypes du module error.
 */
#ifndef ERROR_PROTO_H
    #define ERROR_PROTO_H
    #include "include.h"
void set_error(const char *fmt, ...) PRINTF_FMT(1, 2);
API const char *last_error(void);
API void clear_error(void);
#endif
