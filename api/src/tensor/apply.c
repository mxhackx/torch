/**
 * @file
 * @brief Application d'une opération à deux éléments, dans le dtype promu.
 */
#include "main.h"

/**
 * @brief Applique une opération à deux valeurs déjà lues, et écrit le résultat.
 *
 * Chaque côté arrive sous deux formes, entière et flottante ; le calcul utilise
 * celle qui correspond au dtype promu (APPLY_OP), puis le résultat est écrit
 * dans out.
 *
 * @param caller Nom de la fonction appelante, pour le message d'erreur.
 * @param vai Opérande de gauche, sous forme entière.
 * @param vaf Opérande de gauche, sous forme flottante.
 * @param vbi Opérande de droite, sous forme entière.
 * @param vbf Opérande de droite, sous forme flottante.
 * @param promoted Dtype dans lequel se fait le calcul.
 * @param op Opération (constante de tensor_op_t).
 * @param out Adresse où écrire le résultat.
 * @param out_dtype Dtype du résultat (bool pour une comparaison).
 * @param op_type Genre de l'opération : comparaison, unaire ou binaire.
 * @return 0 en cas de succès, -1 si le dtype promu est invalide.
 * @note Sert à tensor_scalar, qui choisit lui-même l'ordre des opérandes.
 */
int apply_scalar_op(const char *caller, int64_t vai, double vaf, int64_t vbi, double vbf, dtype_t promoted, tensor_op_t op, void *out, dtype_t out_dtype, op_kind_t op_type)
{
    switch (promoted){
        case DT_BOOL:
        case DT_UINT8: {
            uint8_t r = APPLY_OP(uint8_t, op_type, op, vai, vbi);
            tensor_store_value(out, out_dtype, r, r);
            return (0);
        }
        case DT_INT32: {
            int32_t r = APPLY_OP(int32_t, op_type, op, vai, vbi);
            tensor_store_value(out, out_dtype, r, r);
            return (0);
        }
        case DT_INT64: {
            int64_t r = APPLY_OP(int64_t, op_type, op, vai, vbi);
            tensor_store_value(out, out_dtype, r, r);
            return (0);
        }
        case DT_FLOAT32: {
            float r = APPLY_OP(float, op_type, op, vaf, vbf);
            tensor_store_value(out, out_dtype, to_int(r), r);
            return (0);
        }
        case DT_FLOAT64: {
            double r = APPLY_OP(double, op_type, op, vaf, vbf);
            tensor_store_value(out, out_dtype, to_int(r), r);
            return (0);
        }
        default:
            set_error("%s: invalid promoted dtype %d", caller, (int)promoted);
            return (-1);
    }
}

/**
 * @brief Applique une opération entre un élément du tenseur et un scalaire.
 *
 * L'élément est lu avec son dtype et converti vers le dtype promu ; il est
 * toujours l'opérande de gauche. Le scalaire est déjà lu (vi et vf).
 *
 * @param caller Nom de la fonction appelante, pour le message d'erreur.
 * @param va Adresse de l'élément du tenseur.
 * @param vi Scalaire, sous forme entière.
 * @param vf Scalaire, sous forme flottante.
 * @param da Dtype de l'élément.
 * @param promoted Dtype dans lequel se fait le calcul.
 * @param op Opération (constante de tensor_op_t).
 * @param out Adresse où écrire le résultat.
 * @param out_dtype Dtype du résultat (bool pour une comparaison).
 * @param op_type Genre de l'opération : comparaison, unaire ou binaire.
 * @return 0 en cas de succès, -1 si le dtype promu est invalide.
 * @note Aucune fonction ne l'appelle pour l'instant.
 */
int apply_bit_scalar_op(const char *caller, const void *va, int64_t vi, double vf, dtype_t da, dtype_t promoted, tensor_op_t op, void *out, dtype_t out_dtype, op_kind_t op_type)
{
    switch (promoted){
        case DT_BOOL:
        case DT_UINT8: {
            uint8_t x = READ_AS(uint8_t, va, da);
            uint8_t r = APPLY_OP(uint8_t, op_type, op, x, vi);
            tensor_store_value(out, out_dtype, r, r);
            return (0);
        }
        case DT_INT32: {
            int32_t x = READ_AS(int32_t, va, da);
            int32_t r = APPLY_OP(int32_t, op_type, op, x, vi);
            tensor_store_value(out, out_dtype, r, r);
            return (0);
        }
        case DT_INT64: {
            int64_t x = READ_AS(int64_t, va, da);
            int64_t r = APPLY_OP(int64_t, op_type, op, x, vi);
            tensor_store_value(out, out_dtype, r, r);
            return (0);
        }
        case DT_FLOAT32: {
            float x = READ_AS(float, va, da);
            float r = APPLY_OP(float, op_type, op, x, vf);
            tensor_store_value(out, out_dtype, to_int(r), r);
            return (0);
        }
        case DT_FLOAT64: {
            double x = READ_AS(double, va, da);
            double r = APPLY_OP(double, op_type, op, x, vf);
            tensor_store_value(out, out_dtype, to_int(r), r);
            return (0);
        }
        default:
            set_error("%s: invalid promoted dtype %d", caller, (int)promoted);
            return (-1);
    }
}

/**
 * @brief Applique une opération à deux éléments et écrit le résultat.
 *
 * Chaque élément est lu avec son propre dtype et converti vers le dtype promu ;
 * le calcul se fait dans ce type (APPLY_OP), puis le résultat est écrit dans out.
 *
 * @param caller Nom de la fonction appelante, pour le message d'erreur.
 * @param va Adresse du premier élément.
 * @param vb Adresse du second élément, ou NULL pour une opération unaire.
 * @param da Dtype du premier élément.
 * @param db Dtype du second élément.
 * @param promoted Dtype dans lequel se fait le calcul.
 * @param op Opération (constante de tensor_op_t).
 * @param out Adresse où écrire le résultat.
 * @param out_dtype Dtype du résultat (bool pour une comparaison).
 * @param op_type Genre de l'opération : comparaison, unaire ou binaire.
 * @return 0 en cas de succès, -1 si le dtype promu est invalide.
 */
int apply_op(const char *caller, const void *va, const void *vb, dtype_t da, dtype_t db, dtype_t promoted, tensor_op_t op, void *out, dtype_t out_dtype, op_kind_t op_type)
{
    switch (promoted){
        case DT_BOOL:
        case DT_UINT8: {
            uint8_t x = READ_AS(uint8_t, va, da);
            uint8_t y = READ_AS(uint8_t, vb, db);
            uint8_t r = APPLY_OP(uint8_t, op_type, op, x, y);
            tensor_store_value(out, out_dtype, r, r);
            return (0);
        }
        case DT_INT32: {
            int32_t x = READ_AS(int32_t, va, da);
            int32_t y = READ_AS(int32_t, vb, db);
            int32_t r = APPLY_OP(int32_t, op_type, op, x, y);
            tensor_store_value(out, out_dtype, r, r);
            return (0);
        }
        case DT_INT64: {
            int64_t x = READ_AS(int64_t, va, da);
            int64_t y = READ_AS(int64_t, vb, db);
            int64_t r = APPLY_OP(int64_t, op_type, op, x, y);
            tensor_store_value(out, out_dtype, r, r);
            return (0);
        }
        case DT_FLOAT32: {
            float x = READ_AS(float, va, da);
            float y = READ_AS(float, vb, db);
            float r = APPLY_OP(float, op_type, op, x, y);
            tensor_store_value(out, out_dtype, to_int(r), r);
            return (0);
        }
        case DT_FLOAT64: {
            double x = READ_AS(double, va, da);
            double y = READ_AS(double, vb, db);
            double r = APPLY_OP(double, op_type, op, x, y);
            tensor_store_value(out, out_dtype, to_int(r), r);
            return (0);
        }
        default:
            set_error("%s: invalid promoted dtype %d", caller, (int)promoted);
            return (-1);
    }
}
