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

    /*
     * Chaînage des calculs d'une règle : chaque fonction prend en main (et libère)
     * son premier argument, et propage NULL, pour écrire une formule en une ligne
     * sans fuite si un calcul échoue.
     */
    static inline tensor_t *ag_consume_mul(tensor_t *own, const tensor_t *other){
        tensor_t *r = own ? tensor_mul_broadcast(own, other) : NULL;

        tensor_release(own);
        return r;
    }
    static inline tensor_t *ag_consume_div(tensor_t *own, const tensor_t *other){
        tensor_t *r = own ? tensor_div_broadcast(own, other) : NULL;

        tensor_release(own);
        return r;
    }
    static inline tensor_t *ag_consume_sub(tensor_t *own, const tensor_t *other){
        tensor_t *r = own ? tensor_sub_broadcast(own, other) : NULL;

        tensor_release(own);
        return r;
    }
    static inline tensor_t *ag_consume_neg(tensor_t *own){
        tensor_t *r = own ? tensor_neg(own) : NULL;

        tensor_release(own);
        return r;
    }
    static inline tensor_t *ag_consume_cast(tensor_t *own, dtype_t dtype){
        tensor_t *r = own ? tensor_cast(own, dtype) : NULL;

        tensor_release(own);
        return r;
    }
    /* x * c, dans un nouveau tenseur, avec c réel (NULL si x est NULL) */
    static inline tensor_t *ag_scaled(const tensor_t *x, double c){
        tensor_t *k = x ? autograd_scalar_like(x, c) : NULL;
        tensor_t *r = k ? tensor_mul_broadcast(x, k) : NULL;

        tensor_release(k);
        return r;
    }
#endif
