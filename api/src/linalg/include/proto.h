/**
 * @file
 * @brief Prototypes des tenseurs et des dtypes.
 */
#ifndef LINALG_PROTO_H
    #define LINALG_PROTO_H
    #include "struct.h"
/* Construction */
API tensor_t *linalg_eye(uint8_t ndim, const uint64_t *shape, dtype_t dtype);
API tensor_t *linalg_diag(const tensor_t *v, int64_t k);
API tensor_t *linalg_diagonal(const tensor_t *m, int64_t k);
API tensor_t *linalg_tril(const tensor_t *m, int64_t k);
API tensor_t *linalg_triu(const tensor_t *m, int64_t k);
API tensor_t *linalg_vander(const tensor_t *v, uint64_t n_cols, bool increasing);

/* Produits */
API tensor_t *linalg_outer(const tensor_t *a, const tensor_t *b);
API tensor_t *linalg_inner(const tensor_t *a, const tensor_t *b);
API tensor_t *linalg_cross(const tensor_t *a, const tensor_t *b);
API tensor_t *linalg_kron(const tensor_t *a, const tensor_t *b);
API tensor_t *linalg_matrix_power(const tensor_t *m, int64_t n);
API tensor_t *linalg_multi_dot(const tensor_t *const *mats, size_t count);
API tensor_t *linalg_tensordot(const tensor_t *a, const tensor_t *b,
                               const uint8_t *axes_a, const uint8_t *axes_b,
                               size_t n_axes);
API tensor_t *linalg_vecdot(const tensor_t *a, const tensor_t *b);

/* Normes et scalaires */
API tensor_t *linalg_trace(const tensor_t *m);
API tensor_t *linalg_norm(const tensor_t *t, norm_type_t type);
API tensor_t *linalg_vector_norm(const tensor_t *v, double ord);
API tensor_t *linalg_matrix_norm(const tensor_t *m, norm_type_t type);
API tensor_t *linalg_det(const tensor_t *m);
API bool linalg_slogdet(const tensor_t *m, tensor_t **sign, tensor_t **logabs);
API tensor_t *linalg_cond(const tensor_t *m, norm_type_t type);

/* Systèmes linéaires */
API tensor_t *linalg_gauss_jordan(const tensor_t *augmented);
API tensor_t *linalg_solve(const tensor_t *a, const tensor_t *b);
API tensor_t *linalg_inv(const tensor_t *m);
API int64_t linalg_rank(const tensor_t *m, double tol);
API tensor_t *linalg_solve_triangular(const tensor_t *a, const tensor_t *b,
                                      bool upper, bool unit_diag);
API tensor_t *linalg_lstsq(const tensor_t *a, const tensor_t *b);
API tensor_t *linalg_pinv(const tensor_t *m, double rcond);

/* Décompositions */
API bool linalg_lu(const tensor_t *m, tensor_t **p, tensor_t **l, tensor_t **u);
API tensor_t *linalg_lu_solve(const tensor_t *p, const tensor_t *l,
                              const tensor_t *u, const tensor_t *b);
API tensor_t *linalg_cholesky(const tensor_t *m);
API bool linalg_qr(const tensor_t *m, tensor_t **q, tensor_t **r);
API tensor_t *linalg_eigvals(const tensor_t *m);
API bool linalg_eigh(const tensor_t *m, tensor_t **values, tensor_t **vectors);
API bool linalg_svd(const tensor_t *m, uint64_t rank,
                    tensor_t **u, tensor_t **s, tensor_t **vt);

/* Prédicats et utilitaires */
API bool linalg_is_square(const tensor_t *m);
API bool linalg_is_symmetric(const tensor_t *m, double atol);
API bool linalg_is_diagonal(const tensor_t *m, double atol);
API bool linalg_is_orthogonal(const tensor_t *m, double atol);
API tensor_t *linalg_null_space(const tensor_t *m, double rcond);
#endif
