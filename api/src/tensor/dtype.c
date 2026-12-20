/**
 * @file
 * @brief Tailles, noms et promotion des dtypes.
 */
#include "main.h"

/** @brief Taille de chaque dtype. */
const size_t dt_sizes[DT_COUNT] = {
    #define X(enu, type, name, kind) [enu] = sizeof(type),
    #include "dtype_list.def"
    #undef X
};

/** @brief Nom de chaque dtype. */
char *const dt_names[DT_COUNT] = {
    #define X(enu, type, name, kind) #name,
    #include "dtype_list.def"
    #undef X
};

/** @brief Table de promotion. */
const dtype_t dt_promo[DT_COUNT][DT_COUNT] = {
    {DT_BOOL, DT_UINT8, DT_INT32, DT_INT64, DT_FLOAT32, DT_FLOAT64},
    {DT_UINT8, DT_UINT8, DT_INT32, DT_INT64, DT_FLOAT32, DT_FLOAT64},
    {DT_INT32, DT_INT32, DT_INT32, DT_INT64, DT_FLOAT32, DT_FLOAT64},
    {DT_INT64, DT_INT64, DT_INT64, DT_INT64, DT_FLOAT32, DT_FLOAT64},
    {DT_FLOAT32, DT_FLOAT32, DT_FLOAT32, DT_FLOAT32, DT_FLOAT32, DT_FLOAT64},
    {DT_FLOAT64, DT_FLOAT64, DT_FLOAT64, DT_FLOAT64, DT_FLOAT64, DT_FLOAT64}
};

/**
 * @brief Retourne la taille d'un élément.
 *
 * @param d Valeur d'un dtype.
 * @return La taille en octets, ou 0 si le dtype est invalide.
 */
size_t dtype_size(int d)
{
    if (!dtype_is_valid("dtype_size", d))
        return 0;
    return dt_sizes[d];
}

/**
 * @brief Retourne le nom d'un dtype.
 *
 * @param d Valeur d'un dtype.
 * @return Le nom, ou NULL si le dtype est invalide.
 */
const char *dtype_name(int d)
{
    if (!dtype_is_valid("dtype_name", d))
        return NULL;
    return dt_names[d];
}

/**
 * @brief Donne le type du résultat entre deux dtypes.
 *
 * @param a Premier dtype.
 * @param b Second dtype.
 * @return Le dtype promu, ou -1 si un dtype est invalide.
 */
int dtype_promote(int a, int b)
{
    if (!dtype_is_valid("dtype_promote", a) || !dtype_is_valid("dtype_promote", b))
        return -1;
    return dt_promo[a][b];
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
            tensor_store_value(out, out_dtype, (int64_t)r, r);
            return (0);
        }
        case DT_FLOAT64: {
            double x = READ_AS(double, va, da);
            double y = READ_AS(double, vb, db);
            double r = APPLY_OP(double, op_type, op, x, y);
            tensor_store_value(out, out_dtype, (int64_t)r, r);
            return (0);
        }
        default:
            set_error("%s: invalid promoted dtype %d", caller, (int)promoted);
            return (-1);
    }
}

/**
 * @brief Indique si une conversion suit la promotion.
 *
 * @param from Dtype d'origine.
 * @param to Dtype visé.
 * @return Non nul si la conversion est permise.
 */
int dtype_can_cast(int from, int to){
    if (!dtype_is_valid("dtype_can_cast", from) || !dtype_is_valid("dtype_can_cast", to))
        return (0);
    return dtype_promote(from, to) == to;
}
