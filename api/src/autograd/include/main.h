/**
 * @file
 * @brief Point d'entrée du module autograd.
 */
#ifndef AUTOGRAD_MAIN_H
    #define AUTOGRAD_MAIN_H
    #include "proto.h"
    #include "../../tensor/include/main.h"

    static inline bool autograd_op_is_valid(const char *caller, int op){
        if (op >= 0 && op < AG_COUNT)
            return true;
        set_error("%s: %d op is invalid", caller ? caller : "autograd_op_is_valid", op);
        return false;
    }
#endif
