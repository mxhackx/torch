/**
 * @file
 * @brief Tous les prototypes du projet, à lire : généré par tools/gen_protos.py.
 *
 * Ne pas modifier à la main et ne pas inclure. Les listes .def sont développées.
 * Les modules non codés (layers, cnn, nn, models, optim) n'ont que leurs prototypes.
 */

/* ========================================================================
 * Module storage
 * ======================================================================== */

/* --- include/proto.h --- */

typedef struct storage storage_t;
storage_t *storage_new(size_t nbytes);
void storage_retain(storage_t *storage);
void storage_free(storage_t *storage);
void storage_release(storage_t *storage);
int storage_zero(storage_t *storage);
int storage_fill(storage_t *storage, unsigned char val);
void *storage_data(storage_t *storage);
const void *storage_const_data(storage_t *storage);
size_t storage_nbytes(const storage_t *storage);
size_t storage_refcount(const storage_t *storage);
_Bool storage_is_allocated(const storage_t *storage);
_Bool storage_is_empty(const storage_t *storage);
int storage_copy_from(storage_t *storage, const void *src, size_t nbytes);
int storage_copy_to(const storage_t *storage, void *dst, size_t nbytes);
int storage_copy(storage_t *dst, const storage_t *src);
storage_t *storage_clone(const storage_t *storage);
int storage_swap(storage_t *a, storage_t *b);
int storage_resize(storage_t *storage, size_t new_nbytes);
int storage_set(storage_t *storage, const void *val, size_t offset, size_t itemsize);
int storage_fill_value(storage_t *storage, const void *val, size_t offset, size_t itemsize);

/* ========================================================================
 * Module tensor
 * ======================================================================== */

/* --- include/struct.h --- */

typedef enum dtype_kind { KIND_BOOL, KIND_INT, KIND_FLOAT } dtype_kind_t;
typedef enum dtype {
  DT_BOOL,
  DT_UINT8,
  DT_INT32,
  DT_INT64,
  DT_FLOAT32,
  DT_FLOAT64,
  DT_COUNT
} dtype_t;
_Static_assert(sizeof(float) == 4, "float32 assumed");
_Static_assert(sizeof(double) == 8, "float64 assumed");
_Static_assert(DT_BOOL == 0 && DT_UINT8 == 1 && DT_INT32 == 2 && DT_INT64 == 3 && DT_FLOAT32 == 4 &&
                   DT_FLOAT64 == 5,
               "dtype_list.def order changed: fix dt_promo");
typedef struct tensor tensor_t;
typedef enum tensor_op {
  CMP_EQ,
  CMP_NE,
  CMP_GT,
  CMP_LT,
  CMP_GE,
  CMP_LE,
  OP_UNARY_FIRST,
  UOP_NEG,
  UOP_ABS,
  UOP_LOG,
  UOP_EXP,
  UOP_SQRT,
  UOP_SQUARE,
  UOP_SIGN,
  UOP_CUSTOM_UNARY,
  OP_BINARY_FIRST,
  OP_ADD,
  OP_SUB,
  OP_MUL,
  OP_DIV,
  OP_MOD,
  OP_POW,
  OP_MAXIMUM,
  OP_MINIMUM,
  OP_CUSTOM_BINARY,
  OP_COUNT
} tensor_op_t;
typedef enum op_kind { OPK_CMP, OPK_UNARY, OPK_BINARY, OPK_COUNT } op_kind_t;
typedef enum tensor_reduce {
  REDUCE_SUM,
  REDUCE_MEAN,
  REDUCE_MAX,
  REDUCE_MIN,
  REDUCE_ARGMAX,
  REDUCE_ARGMIN,
  REDUCE_PROD,
  REDUCE_ANY,
  REDUCE_ALL,
  REDUCE_EQUAL,
  REDUCE_NE,
  REDUCE_GREATER,
  REDUCE_LESS,
  REDUCE_COUNT
} tensor_reduce_t;
typedef struct binary_fns {
  int64_t (*i)(int64_t x, int64_t y);
  double (*f)(double x, double y);
} binary_fns_t;
typedef struct unary_fns {
  int64_t (*i)(int64_t x);
  double (*f)(double x);
} unary_fns_t;

/* --- include/proto.h --- */

void *free_and_return_null(void *data);
_Bool check_tensor_layout(const tensor_t *tensor);
int apply_op(const char *caller, const void *va, const void *vb, dtype_t da, dtype_t db,
             dtype_t promoted, tensor_op_t op, void *out, dtype_t out_dtype, op_kind_t op_type);
size_t tensor_byte_offset(const tensor_t *tensor, const uint64_t *indices);
void tensor_next_index(const tensor_t *tensor, uint64_t *indices);
void tensor_byte_range(const tensor_t *tensor, size_t *first, size_t *last);
void tensor_store_value(void *p, dtype_t dtype, int64_t i, double f);
int64_t op_int_div(int64_t x, int64_t y);
int64_t op_int_mod(int64_t x, int64_t y);
int64_t op_int_pow(int64_t base, int64_t exponent);
tensor_t *tensor_elementwise(const char *caller, const tensor_t *a, const tensor_t *b,
                             tensor_op_t op, const binary_fns_t *fns);
_Bool check_scalar_args(const char *caller, const tensor_t *tensor, const void *value,
                        dtype_t value_dtype, tensor_op_t op, const binary_fns_t *fns);
tensor_t *tensor_scalar(const char *caller, const tensor_t *a, const void *value,
                        dtype_t dtype_value, tensor_op_t op, const binary_fns_t *fns, _Bool rop);
tensor_t *tensor_broadcast_elementwise(const char *caller, const tensor_t *a, const tensor_t *b,
                                       tensor_op_t op, const binary_fns_t *fns);
tensor_t *tensor_unary(const char *caller, const tensor_t *tensor, tensor_op_t op,
                       const unary_fns_t *fns);
tensor_t *tensor_compare(const char *caller, const tensor_t *a, const tensor_t *b, tensor_op_t op);
dtype_t reduce_dtype(dtype_t dtype, tensor_reduce_t op);
_Bool check_reduce(const char *caller, const tensor_t *tensor, int *axis, tensor_reduce_t op);
tensor_t *tensor_reduce(const char *caller, const tensor_t *tensor, int axis, _Bool keepdim,
                        tensor_reduce_t op, double value);
int64_t to_int(double f);
_Bool check_shape_args(const char *caller, uint8_t ndim, const uint64_t *shape, dtype_t dtype);
_Bool tensor_position(const char *caller, const tensor_t *t, const int64_t *indices, size_t len,
                      size_t *byte_offset);
int apply_bit_scalar_op(const char *caller, const void *va, int64_t vi, double vf, dtype_t da,
                        dtype_t promoted, tensor_op_t op, void *out, dtype_t out_dtype,
                        op_kind_t op_type);
int apply_scalar_op(const char *caller, int64_t vai, double vaf, int64_t vbi, double vbf,
                    dtype_t promoted, tensor_op_t op, void *out, dtype_t out_dtype,
                    op_kind_t op_type);
API tensor_t *tensor_new(uint8_t ndim, const uint64_t *shape, dtype_t dtype);
API void tensor_release(tensor_t *tensor);
_Bool tensor_is_valid(const char *caller, const tensor_t *tensor);
API size_t tensor_numel(const tensor_t *tensor);
API const uint64_t *tensor_shape(const tensor_t *tensor);
API _Bool tensor_get(const tensor_t *tensor, const int64_t *indices, size_t indices_len, void *out);
API _Bool tensor_set(tensor_t *tensor, const int64_t *indices, size_t indices_len,
                     const void *value);
API void *tensor_data(tensor_t *tensor);
API uint8_t tensor_ndim(const tensor_t *tensor);
API const uint64_t *tensor_strides(const tensor_t *tensor);
API size_t tensor_nbytes(const tensor_t *tensor);
API size_t tensor_itemsize(const tensor_t *tensor);
API dtype_t tensor_dtype(const tensor_t *tensor);
API _Bool tensor_is_contiguous(const tensor_t *tensor);
API tensor_t *tensor_view(const tensor_t *tensor, uint8_t ndim, const uint64_t *shape,
                          const uint64_t *strides, size_t offset);
API tensor_t *tensor_clone(const tensor_t *tensor);
API _Bool tensor_copy(tensor_t *dst, const tensor_t *src);
API tensor_t *tensor_from_data(const void *data, size_t data_nbytes, uint8_t ndim,
                               const uint64_t *shape, dtype_t dtype);
API tensor_t *tensor_zeros(uint8_t ndim, const uint64_t *shape, dtype_t dtype);
API tensor_t *tensor_ones(uint8_t ndim, const uint64_t *shape, dtype_t dtype);
API tensor_t *tensor_full(uint8_t ndim, const uint64_t *shape, dtype_t dtype, const void *value);
API tensor_t *tensor_empty(uint8_t ndim, const uint64_t *shape, dtype_t dtype);
API uint64_t tensor_offset(const tensor_t *tensor);
API _Bool tensor_is_empty(const tensor_t *tensor);
API _Bool tensor_fill(tensor_t *tensor, const void *value);
API const void *tensor_const_data(const tensor_t *tensor);

/* --- include/binary_op_list.def --- */

API tensor_t *tensor_add(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_sub(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_mul(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_div(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_mod(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_pow(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_maximum(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_minimum(const tensor_t *a, const tensor_t *b);

/* --- include/proto.h --- */

API tensor_t *tensor_custom_binary_op(const tensor_t *a, const tensor_t *b,
                                      const binary_fns_t *fns);

/* --- include/unary_op_list.def --- */

API tensor_t *tensor_neg(const tensor_t *tensor);
API tensor_t *tensor_abs(const tensor_t *tensor);
API tensor_t *tensor_log(const tensor_t *tensor);
API tensor_t *tensor_exp(const tensor_t *tensor);
API tensor_t *tensor_sqrt(const tensor_t *tensor);
API tensor_t *tensor_square(const tensor_t *tensor);
API tensor_t *tensor_sign(const tensor_t *tensor);

/* --- include/proto.h --- */

API tensor_t *tensor_equal(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_not_equal(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_greater(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_less(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_greater_equal(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_less_equal(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_custom_unary_op(const tensor_t *tensor, const unary_fns_t *fns);
API _Bool tensor_zero(tensor_t *tensor);
API int64_t tensor_storage_offset(const tensor_t *tensor);
API _Bool tensor_is_view(const tensor_t *tensor);
API _Bool tensor_same_storage(const tensor_t *a, const tensor_t *b);
API _Bool tensor_aliases(const tensor_t *a, const tensor_t *b);
API _Bool tensor_equal_exact(const tensor_t *a, const tensor_t *b);
API void tensor_swap(tensor_t *a, tensor_t *b);
API void tensor_print(const tensor_t *tensor);
API tensor_t *tensor_reshape(const tensor_t *tensor, uint8_t ndim, const int64_t *shape);
API tensor_t *tensor_transpose(const tensor_t *tensor, uint8_t dim0, uint8_t dim1);
API tensor_t *tensor_permute(const tensor_t *tensor, const uint8_t *dims);
API tensor_t *tensor_unsqueeze(const tensor_t *tensor, uint8_t dim);
API tensor_t *tensor_squeeze(const tensor_t *tensor);
API tensor_t *tensor_slice(const tensor_t *tensor, uint8_t dim, int64_t start, int64_t stop,
                           int64_t step);
API tensor_t *tensor_narrow(const tensor_t *tensor, uint8_t dim, int64_t start, int64_t length);
API tensor_t *tensor_contiguous(const tensor_t *tensor);
API tensor_t *tensor_matmul(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_sum(const tensor_t *tensor, int axis, _Bool keepdim);
API tensor_t *tensor_expand(const tensor_t *tensor, uint8_t ndim, const uint64_t *shape);
API _Bool tensor_broadcast(const tensor_t *a, const tensor_t *b, tensor_t **out_a,
                           tensor_t **out_b);
API tensor_t *tensor_broadcast_to(const tensor_t *tensor, uint8_t ndim, const uint64_t *shape);
API _Bool tensor_broadcast_shape(uint8_t ndim_a, const uint64_t *shape_a, uint8_t ndim_b,
                                 const uint64_t *shape_b, uint8_t *out_ndim, uint64_t *out_shape);
API tensor_t *tensor_dot(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_mean(const tensor_t *tensor, int axis, _Bool keepdim);
API tensor_t *tensor_max(const tensor_t *tensor, int axis, _Bool keepdim);
API tensor_t *tensor_min(const tensor_t *tensor, int axis, _Bool keepdim);
API tensor_t *tensor_argmax(const tensor_t *tensor, int axis, _Bool keepdim);
API tensor_t *tensor_argmin(const tensor_t *tensor, int axis, _Bool keepdim);
API _Bool tensor_make_contiguous(tensor_t *tensor);
API _Bool tensor_allclose(const tensor_t *a, const tensor_t *b, double rtol, double atol);
API tensor_t *tensor_cast(const tensor_t *tensor, dtype_t dtype);

/* --- include/binary_op_list.def --- */

API tensor_t *tensor_add_scalar(const tensor_t *tensor, const void *value, dtype_t dtype);
API tensor_t *tensor_add_broadcast(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_sub_scalar(const tensor_t *tensor, const void *value, dtype_t dtype);
API tensor_t *tensor_sub_broadcast(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_mul_scalar(const tensor_t *tensor, const void *value, dtype_t dtype);
API tensor_t *tensor_mul_broadcast(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_div_scalar(const tensor_t *tensor, const void *value, dtype_t dtype);
API tensor_t *tensor_div_broadcast(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_mod_scalar(const tensor_t *tensor, const void *value, dtype_t dtype);
API tensor_t *tensor_mod_broadcast(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_pow_scalar(const tensor_t *tensor, const void *value, dtype_t dtype);
API tensor_t *tensor_pow_broadcast(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_maximum_scalar(const tensor_t *tensor, const void *value, dtype_t dtype);
API tensor_t *tensor_maximum_broadcast(const tensor_t *a, const tensor_t *b);
API tensor_t *tensor_minimum_scalar(const tensor_t *tensor, const void *value, dtype_t dtype);
API tensor_t *tensor_minimum_broadcast(const tensor_t *a, const tensor_t *b);

/* --- include/proto.h --- */

API tensor_t *tensor_clamp(const tensor_t *tensor, double min, double max);
API tensor_t *tensor_where(const tensor_t *cond, const tensor_t *a, const tensor_t *b);
API _Bool tensor_add_(tensor_t *dst, const tensor_t *src, double alpha);
API _Bool tensor_addcmul_(tensor_t *dst, const tensor_t *a, const tensor_t *b, double value);

/* --- include/private.h --- */

struct tensor {
  storage_t *storage;
  size_t offset;
  uint64_t numel;
  dtype_t dtype;
  uint8_t ndim;
  _Bool contiguous;
  uint64_t shape[8];
  uint64_t strides[8];
};

/* --- include/macros.h --- */

extern const dtype_kind_t dt_kinds[DT_COUNT];
extern const size_t dt_sizes[DT_COUNT];
extern char *const dt_names[DT_COUNT];
extern const dtype_t dt_promo[DT_COUNT][DT_COUNT];
static inline int dtype_is_valid(const char *caller, int d) {
  if (d < 0 || d >= DT_COUNT) {
    if (!caller) {
      set_error("dtype_is_valid: %d dtype is invalid", d);
      return (0);
    }
    set_error("%s: %d dtype is invalid", caller, d);
    return (0);
  }
  return (1);
}
static inline int dtype_is_float(int d) {
  return dtype_is_valid("dtype_is_float", d) && dt_kinds[d] == KIND_FLOAT;
}
static inline int dtype_is_int(int d) {
  return dtype_is_valid("dtype_is_int", d) && dt_kinds[d] == KIND_INT;
}
static inline int dtype_is_bool(int d) {
  return dtype_is_valid("dtype_is_bool", d) && dt_kinds[d] == KIND_BOOL;
}
static inline int dtype_kind(int d) {
  if (!dtype_is_valid("dtype_kind", d))
    return (-1);
  return dt_kinds[d];
}
static inline size_t dtype_size(int d) {
  if (!dtype_is_valid("dtype_size", d))
    return 0;
  return dt_sizes[d];
}
static inline const char *dtype_name(int d) {
  if (!dtype_is_valid("dtype_name", d))
    return ((void *)0);
  return dt_names[d];
}
static inline int dtype_promote(int a, int b) {
  if (!dtype_is_valid("dtype_promote", a) || !dtype_is_valid("dtype_promote", b))
    return -1;
  return dt_promo[a][b];
}
static inline int dtype_can_cast(int from, int to) {
  if (!dtype_is_valid("dtype_can_cast", from) || !dtype_is_valid("dtype_can_cast", to))
    return (0);
  return dtype_promote(from, to) == to;
}
static inline _Bool tensor_usable(const char *caller, const tensor_t *tensor) {
  if (!caller)
    caller = "tensor_usable";
  if (!tensor) {
    set_error("%s: tensor is NULL", caller);
    return 0;
  }
  return 1;
}
static inline op_kind_t op_kind(tensor_op_t op) {
  return op < OP_UNARY_FIRST ? OPK_CMP : op < OP_BINARY_FIRST ? OPK_UNARY : OPK_BINARY;
}
static inline int64_t binary_i(tensor_op_t op, int64_t x, int64_t y) {
  switch (op) {
  case OP_ADD: {
    return (int64_t)((uint64_t)x + (uint64_t)y);
  }

    /* --- include/binary_op_list.def --- */

  case OP_SUB: {
    return (int64_t)((uint64_t)x - (uint64_t)y);
  }
  case OP_MUL: {
    return (int64_t)((uint64_t)x * (uint64_t)y);
  }
  case OP_DIV: {
    return op_int_div(x, y);
  }
  case OP_MOD: {
    return op_int_mod(x, y);
  }
  case OP_POW: {
    return op_int_pow(x, y);
  }
  case OP_MAXIMUM: {
    return x > y ? x : y;
  }
  case OP_MINIMUM: {
    return x < y ? x : y;
  }

    /* --- include/macros.h --- */

  default:
    return 0;
  }
}
static inline double binary_f(tensor_op_t op, double x, double y) {
  switch (op) {
  case OP_ADD: {
    return x + y;
  }

    /* --- include/binary_op_list.def --- */

  case OP_SUB: {
    return x - y;
  }
  case OP_MUL: {
    return x * y;
  }
  case OP_DIV: {
    return x / y;
  }
  case OP_MOD: {
    return fmod(x, y);
  }
  case OP_POW: {
    return pow(x, y);
  }
  case OP_MAXIMUM: {
    return (x != x || y != y) ? (__builtin_nanf("")) : (x > y ? x : y);
  }
  case OP_MINIMUM: {
    return (x != x || y != y) ? (__builtin_nanf("")) : (x < y ? x : y);
  }

    /* --- include/macros.h --- */

  default:
    return 0;
  }
}
static inline int64_t unary_i(tensor_op_t op, int64_t x, int64_t y) {
  (void)y;
  switch (op) {
  case UOP_NEG: {
    return (int64_t)(0 - (uint64_t)x);
  }

    /* --- include/unary_op_list.def --- */

  case UOP_ABS: {
    return x < 0 ? (int64_t)(0 - (uint64_t)x) : x;
  }
  case UOP_LOG: {
    return 0;
  }
  case UOP_EXP: {
    return 0;
  }
  case UOP_SQRT: {
    return 0;
  }
  case UOP_SQUARE: {
    return (int64_t)((uint64_t)x * (uint64_t)x);
  }
  case UOP_SIGN: {
    return (int64_t)((x > 0) - (x < 0));
  }

    /* --- include/macros.h --- */

  default:
    return 0;
  }
}
static inline double unary_f(tensor_op_t op, double x, double y) {
  (void)y;
  switch (op) {
  case UOP_NEG: {
    return -x;
  }

    /* --- include/unary_op_list.def --- */

  case UOP_ABS: {
    return fabs(x);
  }
  case UOP_LOG: {
    return log(x);
  }
  case UOP_EXP: {
    return exp(x);
  }
  case UOP_SQRT: {
    return sqrt(x);
  }
  case UOP_SQUARE: {
    return x * x;
  }
  case UOP_SIGN: {
    return x > 0 ? 1.0 : (x < 0 ? -1.0 : x);
  }

    /* --- include/macros.h --- */

  default:
    return 0;
  }
}
static inline int64_t cmp_i(tensor_op_t op, int64_t x, int64_t y) {
  int c = x < y ? -1 : x == y ? 0 : 1;
  switch (op) {
  case CMP_EQ: {
    int x = c, y = 0;
    return x == y;
  }

    /* --- include/compare_list.def --- */

  case CMP_NE: {
    int x = c, y = 0;
    return x != y;
  }
  case CMP_GT: {
    int x = c, y = 0;
    return x > y;
  }
  case CMP_LT: {
    int x = c, y = 0;
    return x < y;
  }
  case CMP_GE: {
    int x = c, y = 0;
    return x >= y;
  }
  case CMP_LE: {
    int x = c, y = 0;
    return x <= y;
  }

    /* --- include/macros.h --- */

  default:
    return 0;
  }
}
static inline double cmp_f(tensor_op_t op, double x, double y) {
  int c;
  if (x != x || y != y)
    return op == CMP_NE;
  c = x < y ? -1 : x == y ? 0 : 1;
  switch (op) {
  case CMP_EQ: {
    int x = c, y = 0;
    return x == y;
  }

    /* --- include/compare_list.def --- */

  case CMP_NE: {
    int x = c, y = 0;
    return x != y;
  }
  case CMP_GT: {
    int x = c, y = 0;
    return x > y;
  }
  case CMP_LT: {
    int x = c, y = 0;
    return x < y;
  }
  case CMP_GE: {
    int x = c, y = 0;
    return x >= y;
  }
  case CMP_LE: {
    int x = c, y = 0;
    return x <= y;
  }

    /* --- include/macros.h --- */

  default:
    return 0;
  }
}

/* ========================================================================
 * Module linalg
 * ======================================================================== */

/* --- include/struct.h --- */

typedef enum { NORM_FRO, NORM_L1, NORM_L2, NORM_INF } norm_type_t;

/* --- include/proto.h --- */

API tensor_t *linalg_eye(uint8_t ndim, const uint64_t *shape, dtype_t dtype);
API tensor_t *linalg_diag(const tensor_t *v, int64_t k);
API tensor_t *linalg_diagonal(const tensor_t *m, int64_t k);
API tensor_t *linalg_tril(const tensor_t *m, int64_t k);
API tensor_t *linalg_triu(const tensor_t *m, int64_t k);
API tensor_t *linalg_vander(const tensor_t *v, uint64_t n_cols, _Bool increasing);
API tensor_t *linalg_outer(const tensor_t *a, const tensor_t *b);
API tensor_t *linalg_inner(const tensor_t *a, const tensor_t *b);
API tensor_t *linalg_cross(const tensor_t *a, const tensor_t *b);
API tensor_t *linalg_kron(const tensor_t *a, const tensor_t *b);
API tensor_t *linalg_matrix_power(const tensor_t *m, int64_t n);
API tensor_t *linalg_multi_dot(const tensor_t *const *mats, size_t count);
API tensor_t *linalg_tensordot(const tensor_t *a, const tensor_t *b, const uint8_t *axes_a,
                               const uint8_t *axes_b, size_t n_axes);
API tensor_t *linalg_vecdot(const tensor_t *a, const tensor_t *b);
API tensor_t *linalg_trace(const tensor_t *m);
API tensor_t *linalg_norm(const tensor_t *t, norm_type_t type);
API tensor_t *linalg_vector_norm(const tensor_t *v, double ord);
API tensor_t *linalg_matrix_norm(const tensor_t *m, norm_type_t type);
API tensor_t *linalg_det(const tensor_t *m);
API _Bool linalg_slogdet(const tensor_t *m, tensor_t **sign, tensor_t **logabs);
API tensor_t *linalg_cond(const tensor_t *m, norm_type_t type);
API tensor_t *linalg_gauss_jordan(const tensor_t *augmented);
API tensor_t *linalg_solve(const tensor_t *a, const tensor_t *b);
API tensor_t *linalg_inv(const tensor_t *m);
API int64_t linalg_rank(const tensor_t *m, double tol);
API tensor_t *linalg_solve_triangular(const tensor_t *a, const tensor_t *b, _Bool upper,
                                      _Bool unit_diag);
API tensor_t *linalg_lstsq(const tensor_t *a, const tensor_t *b);
API tensor_t *linalg_pinv(const tensor_t *m, double rcond);
API _Bool linalg_lu(const tensor_t *m, tensor_t **p, tensor_t **l, tensor_t **u);
API tensor_t *linalg_lu_solve(const tensor_t *p, const tensor_t *l, const tensor_t *u,
                              const tensor_t *b);
API tensor_t *linalg_cholesky(const tensor_t *m);
API _Bool linalg_qr(const tensor_t *m, tensor_t **q, tensor_t **r);
API tensor_t *linalg_eigvals(const tensor_t *m);
API _Bool linalg_eigh(const tensor_t *m, tensor_t **values, tensor_t **vectors);
API _Bool linalg_svd(const tensor_t *m, uint64_t rank, tensor_t **u, tensor_t **s, tensor_t **vt);
API _Bool linalg_is_square(const tensor_t *m);
API _Bool linalg_is_symmetric(const tensor_t *m, double atol);
API _Bool linalg_is_diagonal(const tensor_t *m, double atol);
API _Bool linalg_is_orthogonal(const tensor_t *m, double atol);
API tensor_t *linalg_null_space(const tensor_t *m, double rcond);

/* ========================================================================
 * Module stats
 * ======================================================================== */

/* --- include/struct.h --- */

typedef struct stats_test {
  double statistic;
  double critical;
  double p_value;
  double df;
  _Bool reject;
} stats_test_t;
typedef struct stats_pair {
  int64_t index;
  union {
    int64_t i;
    double f;
  } key;
} stats_pair_t;
typedef enum interp {
  INTERP_LINEAR,
  INTERP_LOWER,
  INTERP_HIGHER,
  INTERP_NEAREST,
  INTERP_MIDPOINT,
  INTERP_COUNT
} interp_t;
typedef enum center {
  CENTER_MEAN = 0,
  CENTER_MEDIAN,
  CENTER_MODE,
  CENTER_CUSTOM_VALUE,
  CENTER_COUNT
} center_t;
typedef enum cum { CUM_SUM = 0, CUM_PROD, CUM_MAX, CUM_MIN } cum_t;

/* --- include/proto.h --- */

int stats_cmp_i64(const void *a, const void *b);
int stats_cmp_f64(const void *a, const void *b);
int stats_cmp_pair_i(const void *a, const void *b);
int stats_cmp_pair_f(const void *a, const void *b);
tensor_t *stats_axis_last(const tensor_t *tensor, int axis);
tensor_t *stats_axis_back(const tensor_t *last, int axis);
tensor_t *stats_sub_center(const char *caller, const tensor_t *tensor, center_t center,
                           double value, int *axis);
_Bool stats_check_axis(const char *caller, const tensor_t *tensor, int *axis);
_Bool stats_weighted_sums(const char *caller, const tensor_t *tensor, const tensor_t *weights,
                          int axis, _Bool keepdim, tensor_t **num, tensor_t **den);
tensor_t *stats_weighted_mean(const char *caller, const tensor_t *tensor, const tensor_t *weights,
                              int axis, _Bool keepdim);
tensor_t *stats_to_float(tensor_t *tensor);
tensor_t *stats_moment_as(const char *caller, const tensor_t *tensor, const tensor_t *weights,
                          int64_t order, center_t center, double value, int axis, _Bool keepdim);
_Bool stats_has_zero(const tensor_t *tensor);
API tensor_t *stats_prod(const tensor_t *tensor, int axis, _Bool keepdim);
API tensor_t *stats_mean(const tensor_t *tensor, int axis, _Bool keepdim);
API tensor_t *stats_average(const tensor_t *tensor, const tensor_t *weights, int axis,
                            _Bool keepdim);
API tensor_t *stats_median(const tensor_t *tensor, int axis, _Bool keepdim);
API tensor_t *stats_mode(const tensor_t *tensor, int axis, _Bool keepdim);
API tensor_t *stats_any(const tensor_t *tensor, int axis, _Bool keepdim);
API tensor_t *stats_all(const tensor_t *tensor, int axis, _Bool keepdim);
API tensor_t *stats_quantile(const tensor_t *tensor, double q, int axis, _Bool keepdim,
                             interp_t method);
API tensor_t *stats_percentile(const char *caller, const tensor_t *tensor, double p, int axis,
                               _Bool keepdim, interp_t method);
API tensor_t *stats_quartile(const tensor_t *tensor, int n, int axis, _Bool keepdim,
                             interp_t method);
API tensor_t *stats_iqr(const tensor_t *tensor, int axis, _Bool keepdim, interp_t method);
API _Bool stats_outlier_bounds(const tensor_t *tensor, double tukey_factor, int axis,
                               tensor_t **lower, tensor_t **upper);
API tensor_t *stats_var(const char *caller, const tensor_t *tensor, int64_t ddof, int axis,
                        _Bool keepdim);
API tensor_t *stats_std(const tensor_t *tensor, int64_t ddof, int axis, _Bool keepdim);
API tensor_t *stats_squared_deviation(const char *caller, const tensor_t *tensor, int64_t ddof,
                                      center_t center, double value, int axis, _Bool keepdim);
API tensor_t *stats_mean_absolute_deviation(const tensor_t *tensor, center_t center, double value,
                                            int axis, _Bool keepdim);
API tensor_t *stats_median_absolute_deviation(const tensor_t *tensor, center_t center, double value,
                                              int axis, _Bool keepdim);
API tensor_t *stats_coefficient_of_variation(const tensor_t *tensor, int axis, _Bool keepdim);
API tensor_t *stats_sort(const tensor_t *tensor, int axis, _Bool descending);
API tensor_t *stats_argsort(const tensor_t *tensor, int axis, _Bool descending);
API tensor_t *stats_robust_scale(const tensor_t *tensor, int axis);
API double stats_fisher_z(double r);
API double stats_fisher_z_inverse(double z);
API double stats_se_mean(double std, uint64_t n, uint64_t population);
API double stats_se_freq(double p, uint64_t n, uint64_t population);
API tensor_t *stats_class_centers(const tensor_t *edges);
API tensor_t *stats_ptp(const tensor_t *tensor, int axis, _Bool keepdim);
API tensor_t *stats_count_nonzero(const tensor_t *tensor, int axis, _Bool keepdim);
API tensor_t *stats_zscore(const tensor_t *tensor, int64_t ddof, int axis);
API tensor_t *stats_zscore_value(const tensor_t *tensor, int64_t ddof, int axis,
                                 const tensor_t *value);
API tensor_t *stats_mean_scale(const tensor_t *tensor, int axis);
API tensor_t *stats_minmax_scale(const tensor_t *tensor, int axis);
API tensor_t *stats_gmean(const tensor_t *tensor, const tensor_t *weights, int axis, _Bool keepdim);
API tensor_t *stats_hmean(const tensor_t *tensor, const tensor_t *weights, int axis, _Bool keepdim);
API tensor_t *stats_qmean(const tensor_t *tensor, const tensor_t *weights, int axis, _Bool keepdim);
API tensor_t *stats_weighted_var(const tensor_t *tensor, const tensor_t *weights, int64_t ddof,
                                 int axis, _Bool keepdim);
API tensor_t *stats_moment(const tensor_t *tensor, const tensor_t *weights, int64_t order,
                           center_t center, double value, int axis, _Bool keepdim);
API tensor_t *stats_skew(const tensor_t *tensor, int axis, _Bool keepdim);
API tensor_t *stats_kurtosis(const tensor_t *tensor, int axis, _Bool keepdim);
API tensor_t *stats_cumsum(const tensor_t *tensor, int axis);
API tensor_t *stats_cumprod(const tensor_t *tensor, int axis);
API tensor_t *stats_cummax(const tensor_t *tensor, int axis);
API tensor_t *stats_cummin(const tensor_t *tensor, int axis);
API tensor_t *stats_cumsum_desc(const tensor_t *counts, int axis);
API tensor_t *stats_cov(const tensor_t *x, const tensor_t *y, int64_t ddof);
API tensor_t *stats_pearson(const tensor_t *x, const tensor_t *y);
API _Bool stats_linregress(const tensor_t *x, const tensor_t *y, double *slope, double *intercept);
API tensor_t *stats_normalize(const tensor_t *tensor, double p, int axis);
API tensor_t *stats_relative_freq(const tensor_t *counts, int axis);
API tensor_t *stats_density(const tensor_t *counts, const tensor_t *edges);
API tensor_t *stats_logsumexp(const tensor_t *tensor, int axis, _Bool keepdim);
API _Bool stats_topk(const tensor_t *tensor, int64_t k, int axis, _Bool largest, tensor_t **values,
                     tensor_t **indices);
API _Bool stats_unique(const tensor_t *tensor, tensor_t **values, tensor_t **counts);
API tensor_t *stats_searchsorted(const tensor_t *sorted, const tensor_t *values, _Bool right);
API tensor_t *stats_bincount(const tensor_t *tensor, const tensor_t *weights, uint64_t minlength);
API _Bool stats_histogram(const tensor_t *tensor, uint64_t bins, double min, double max,
                          tensor_t **counts, tensor_t **edges);
API tensor_t *stats_histogram_edges(const tensor_t *tensor, const tensor_t *edges);
API tensor_t *stats_ecdf(const tensor_t *sample, const tensor_t *x);
API double stats_grouped_quantile(const tensor_t *edges, const tensor_t *counts, double q);
API double stats_grouped_mode(const tensor_t *edges, const tensor_t *counts);
API tensor_t *stats_cov_matrix(const tensor_t *tensor, _Bool rowvar, int64_t ddof);
API tensor_t *stats_corrcoef(const tensor_t *tensor, _Bool rowvar);
API _Bool stats_crosstab(const tensor_t *x, const tensor_t *y, tensor_t **table,
                         tensor_t **x_values, tensor_t **y_values);
API _Bool stats_ci_mean(double mean, double std, uint64_t n, _Bool sigma_known, uint64_t population,
                        double confidence, double *low, double *high);
API _Bool stats_ci_freq(double freq, uint64_t n, uint64_t population, _Bool conservative,
                        double confidence, double *low, double *high);
API _Bool stats_test_mean(double mean, double std, uint64_t n, double mu0, _Bool sigma_known,
                          const char *alternative, double alpha, stats_test_t *out);
API _Bool stats_test_freq(double freq, uint64_t n, double p0, const char *alternative, double alpha,
                          stats_test_t *out);
API _Bool stats_test_two_means(double mean1, double std1, uint64_t n1, double mean2, double std2,
                               uint64_t n2, const char *alternative, double alpha,
                               stats_test_t *out);
API _Bool stats_test_two_freqs(double freq1, uint64_t n1, double freq2, uint64_t n2,
                               const char *alternative, double alpha, stats_test_t *out);
API _Bool stats_test_corr_zero(double r, uint64_t n, const char *alternative, double alpha,
                               stats_test_t *out);
API _Bool stats_test_corr(double r, uint64_t n, double rho0, const char *alternative, double alpha,
                          stats_test_t *out);
API _Bool stats_ci_corr(double r, uint64_t n, double confidence, double *low, double *high);
API double stats_critical_r(uint64_t n, double alpha);
API _Bool stats_chi2_fit(const tensor_t *observed, const tensor_t *expected,
                         uint64_t estimated_params, double alpha, stats_test_t *out);
API _Bool stats_chi2_homogeneity(const tensor_t *table, double alpha, stats_test_t *out);
API _Bool stats_merge_classes(const tensor_t *observed, const tensor_t *expected,
                              double min_expected, tensor_t **merged_observed,
                              tensor_t **merged_expected);

/* ========================================================================
 * Module random
 * ======================================================================== */

/* --- include/proto.h --- */

API void random_seed(uint64_t seed);
uint64_t random_next_u64(void);
double random_next_double(void);
uint64_t random_below(uint64_t range);
API tensor_t *random_rand(uint8_t ndim, const uint64_t *shape, dtype_t dtype);
API tensor_t *random_randn(uint8_t ndim, const uint64_t *shape, dtype_t dtype);
API tensor_t *random_randint(uint8_t ndim, const uint64_t *shape, int64_t low, int64_t high);
API tensor_t *random_uniform(uint8_t ndim, const uint64_t *shape, dtype_t dtype, double low,
                             double high);
API tensor_t *random_normal(uint8_t ndim, const uint64_t *shape, dtype_t dtype, double mean,
                            double std);
API tensor_t *random_bernoulli(uint8_t ndim, const uint64_t *shape, double p);
API tensor_t *random_binomial(uint8_t ndim, const uint64_t *shape, int64_t n, double p);
API tensor_t *random_poisson(uint8_t ndim, const uint64_t *shape, double lambda);
API tensor_t *random_cauchy(uint8_t ndim, const uint64_t *shape, dtype_t dtype, double x0,
                            double gamma);
API tensor_t *random_choice(const tensor_t *t, uint64_t count, _Bool replace,
                            const tensor_t *probs);
API tensor_t *random_permutation(uint64_t n);
API _Bool random_shuffle(tensor_t *t, int axis);

/* ========================================================================
 * Module proba
 * ======================================================================== */

/* --- include/proto.h --- */

API double proba_probability(const tensor_t *data, double x);
API double proba_complement(const tensor_t *data, double x);
API double proba_intersection(const tensor_t *space, const tensor_t *a, const tensor_t *b);
API double proba_union(const tensor_t *space, const tensor_t *a, const tensor_t *b);
API double proba_conditional(const tensor_t *space, const tensor_t *a, const tensor_t *b);
API double proba_bayes(const tensor_t *space, const tensor_t *a, const tensor_t *b);
API _Bool proba_is_independent(const tensor_t *space, const tensor_t *a, const tensor_t *b,
                               _Bool *result);
API double proba_factorial(int64_t n);
API double proba_arrangement(int64_t n, int64_t k);
API double proba_combination(int64_t n, int64_t k);
API double proba_arrangement_repeat(int64_t n, int64_t k);
API double proba_permutation_circular(int64_t n);
API double proba_permutation_repeat(const tensor_t *counts);
API double proba_combination_repeat(int64_t n, int64_t k);
API tensor_t *proba_pascal_triangle(uint64_t n);
API double proba_symmetric_difference(const tensor_t *space, const tensor_t *a, const tensor_t *b);
API _Bool proba_is_disjoint(const tensor_t *space, const tensor_t *a, const tensor_t *b,
                            _Bool *result);
API double proba_union_many(const tensor_t *space, const tensor_t *const *events, size_t count);
API double proba_intersection_many(const tensor_t *space, const tensor_t *const *events,
                                   size_t count);
API _Bool proba_is_mutually_independent(const tensor_t *space, const tensor_t *const *events,
                                        size_t count, _Bool *result);
API double proba_total(const tensor_t *priors, const tensor_t *likelihoods);
API tensor_t *proba_bayes_partition(const tensor_t *priors, const tensor_t *likelihoods);
API double proba_buffon(double length, double spacing);
API double proba_expectation(const tensor_t *values, const tensor_t *probs);
API double proba_variance(const tensor_t *values, const tensor_t *probs);
API double proba_cdf(const tensor_t *values, const tensor_t *probs, double x);
API double proba_moment(const tensor_t *values, const tensor_t *probs, int64_t order,
                        double center);
API double proba_bernoulli_pmf(double p, int64_t x);
API double proba_binomial_pmf(double p, int64_t n, int64_t k);
API double proba_poisson_pmf(double lambda, int64_t k);
API double proba_uniform_pdf(double x, double a, double b);
API double proba_normal_pdf(double x, double mu, double sigma);
API double proba_normal_cdf(double x, double mu, double sigma);
API double proba_binomial_cdf(double p, int64_t n, int64_t k);
API double proba_poisson_cdf(double lambda, int64_t k);
API double proba_hypergeometric_pmf(int64_t total, int64_t marked, int64_t draws, int64_t k);
API double proba_hypergeometric_cdf(int64_t total, int64_t marked, int64_t draws, int64_t k);
API double proba_uniform_cdf(double x, double a, double b);
API double proba_cauchy_pdf(double x, double x0, double gamma);
API double proba_cauchy_cdf(double x, double x0, double gamma);
API double proba_normal_ppf(double p, double mu, double sigma);
API double proba_student_pdf(double t, double df);
API double proba_student_cdf(double t, double df);
API double proba_student_ppf(double p, double df);
API double proba_chi2_pdf(double x, double df);
API double proba_chi2_cdf(double x, double df);
API double proba_chi2_ppf(double p, double df);
API double proba_chebyshev_bound(double std, double epsilon);
API _Bool proba_fit_binomial(const tensor_t *values, const tensor_t *counts, int64_t n, double *p,
                             tensor_t **expected);
API _Bool proba_fit_poisson(const tensor_t *values, const tensor_t *counts, double *lambda,
                            tensor_t **expected);
API _Bool proba_fit_normal(const tensor_t *edges, const tensor_t *counts, double *mu, double *sigma,
                           tensor_t **expected);
double proba_gamma_inc(double a, double x);
double proba_beta_inc(double a, double b, double x);
double proba_invert(double (*f)(double x, double param), double param, double target,
                    _Bool decreasing);
tensor_t *proba_load(const char *caller, const tensor_t *t, size_t *n);
_Bool proba_check_distribution(const char *caller, const double *p, size_t n);
double proba_count(const char *caller, const tensor_t *space, const tensor_t *const *events,
                   size_t count, _Bool all);

/* ========================================================================
 * Module activation
 * ======================================================================== */

/* --- include/struct.h --- */

typedef void (*activation_term_fn)(double x, const double *params, double *value, double *grad);
typedef void (*activation_row_fn)(const double *row, size_t n, const double *upstream, double *out);

/* --- include/activation_op_list.def --- */

API tensor_t *activation_identity(const tensor_t *x);
API tensor_t *activation_identity_grad(const tensor_t *x);
API tensor_t *activation_relu(const tensor_t *x);
API tensor_t *activation_relu_grad(const tensor_t *x);
API tensor_t *activation_sigmoid(const tensor_t *x);
API tensor_t *activation_sigmoid_grad(const tensor_t *x);
API tensor_t *activation_tanh(const tensor_t *x);
API tensor_t *activation_tanh_grad(const tensor_t *x);
API tensor_t *activation_gelu(const tensor_t *x);
API tensor_t *activation_gelu_grad(const tensor_t *x);
API tensor_t *activation_leaky_relu(const tensor_t *x, double alpha);
API tensor_t *activation_leaky_relu_grad(const tensor_t *x, double alpha);
API tensor_t *activation_elu(const tensor_t *x, double alpha);
API tensor_t *activation_elu_grad(const tensor_t *x, double alpha);
API tensor_t *activation_softmax(const tensor_t *x);
API tensor_t *activation_softmax_grad(const tensor_t *x, const tensor_t *upstream);
API tensor_t *activation_log_softmax(const tensor_t *x);
API tensor_t *activation_log_softmax_grad(const tensor_t *x, const tensor_t *upstream);

/* --- include/proto.h --- */

_Bool activation_check_input(const char *caller, const tensor_t *x);
tensor_t *activation_make(dtype_t like, uint8_t ndim, const uint64_t *shape, const double *values);
double activation_sum_exp(const double *row, size_t n, double *max);
tensor_t *activation_elementwise(const char *caller, const tensor_t *x, activation_term_fn fn,
                                 const double *params, _Bool want_grad);
tensor_t *activation_rowwise(const char *caller, const tensor_t *x, const tensor_t *upstream,
                             activation_row_fn fn);

/* ========================================================================
 * Module loss
 * ======================================================================== */

/* --- include/struct.h --- */

typedef enum reduction {
  REDUCTION_NONE = 0,
  REDUCTION_MEAN,
  REDUCTION_SUM,
  REDUCTION_COUNT
} reduction_t;
typedef _Bool (*loss_term_fn)(const char *caller, double pred, double target, const double *params,
                              double *value, double *grad);
typedef _Bool (*loss_row_fn)(const char *caller, const double *row, size_t classes, size_t label,
                             double *value, double *grad);

/* --- include/loss_op_list.def --- */

API tensor_t *loss_mse(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_mse_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_mae(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_mae_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_log_cosh(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_log_cosh_grad(const tensor_t *pred, const tensor_t *target,
                                 reduction_t reduction);
API tensor_t *loss_poisson(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_poisson_grad(const tensor_t *pred, const tensor_t *target,
                                reduction_t reduction);
API tensor_t *loss_mape(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_mape_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_mspe(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_mspe_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_msle(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_msle_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_bce(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_bce_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_bce_with_logits(const tensor_t *pred, const tensor_t *target,
                                   reduction_t reduction);
API tensor_t *loss_bce_with_logits_grad(const tensor_t *pred, const tensor_t *target,
                                        reduction_t reduction);
API tensor_t *loss_hinge(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_hinge_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_squared_hinge(const tensor_t *pred, const tensor_t *target,
                                 reduction_t reduction);
API tensor_t *loss_squared_hinge_grad(const tensor_t *pred, const tensor_t *target,
                                      reduction_t reduction);
API tensor_t *loss_exponential(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_exponential_grad(const tensor_t *pred, const tensor_t *target,
                                    reduction_t reduction);
API tensor_t *loss_kl_div(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_kl_div_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_cce(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_cce_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_cross_entropy(const tensor_t *pred, const tensor_t *target,
                                 reduction_t reduction);
API tensor_t *loss_cross_entropy_grad(const tensor_t *pred, const tensor_t *target,
                                      reduction_t reduction);
API tensor_t *loss_nll(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_nll_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_sparse_cce(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_sparse_cce_grad(const tensor_t *pred, const tensor_t *target,
                                   reduction_t reduction);
API tensor_t *loss_brier(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_brier_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_huber(const tensor_t *pred, const tensor_t *target, double p,
                         reduction_t reduction);
API tensor_t *loss_huber_grad(const tensor_t *pred, const tensor_t *target, double p,
                              reduction_t reduction);
API tensor_t *loss_smooth_l1(const tensor_t *pred, const tensor_t *target, double p,
                             reduction_t reduction);
API tensor_t *loss_smooth_l1_grad(const tensor_t *pred, const tensor_t *target, double p,
                                  reduction_t reduction);
API tensor_t *loss_pinball(const tensor_t *pred, const tensor_t *target, double p,
                           reduction_t reduction);
API tensor_t *loss_pinball_grad(const tensor_t *pred, const tensor_t *target, double p,
                                reduction_t reduction);
API tensor_t *loss_focal(const tensor_t *pred, const tensor_t *target, double a, double b,
                         reduction_t reduction);
API tensor_t *loss_focal_grad(const tensor_t *pred, const tensor_t *target, double a, double b,
                              reduction_t reduction);
API tensor_t *loss_weighted_mse(const tensor_t *pred, const tensor_t *target,
                                const tensor_t *weight, reduction_t reduction);
API tensor_t *loss_weighted_mse_grad(const tensor_t *pred, const tensor_t *target,
                                     const tensor_t *weight, reduction_t reduction);
API tensor_t *loss_rmse(const tensor_t *pred, const tensor_t *target);
API tensor_t *loss_rmse_grad(const tensor_t *pred, const tensor_t *target);
API tensor_t *loss_wasserstein(const tensor_t *pred, const tensor_t *target);
API tensor_t *loss_wasserstein_grad(const tensor_t *pred, const tensor_t *target);
API tensor_t *loss_dice(const tensor_t *pred, const tensor_t *target, double p);
API tensor_t *loss_dice_grad(const tensor_t *pred, const tensor_t *target, double p);
API tensor_t *loss_contrastive(const tensor_t *pred, const tensor_t *target, double a, double b);
API tensor_t *loss_contrastive_grad(const tensor_t *pred, const tensor_t *target, double a,
                                    double b);
API tensor_t *loss_cosine_embedding(const tensor_t *pred, const tensor_t *target, int label,
                                    double margin);
API tensor_t *loss_cosine_embedding_grad(const tensor_t *pred, const tensor_t *target, int label,
                                         double margin);
API tensor_t *loss_triplet(const tensor_t *anchor, const tensor_t *positive,
                           const tensor_t *negative, double margin);
API tensor_t *loss_triplet_grad(const tensor_t *anchor, const tensor_t *positive,
                                const tensor_t *negative, double margin);

/* --- include/proto.h --- */

_Bool loss_check_pair(const char *caller, const tensor_t *pred, const tensor_t *target);
_Bool loss_check_reduction(const char *caller, reduction_t reduction);
double loss_fold(const double *values, size_t n, reduction_t reduction);
double loss_scale(reduction_t reduction, size_t n);
tensor_t *loss_make(dtype_t like, uint8_t ndim, const uint64_t *shape, const double *values);
_Bool loss_load_pair(const char *caller, const tensor_t *pred, const tensor_t *target, tensor_t **p,
                     tensor_t **t);
_Bool loss_fill_terms(const char *caller, size_t n, const double *pred, const double *target,
                      loss_term_fn fn, const double *params, _Bool want_grad, double *out);
tensor_t *loss_finish(const tensor_t *pred, double *buf, size_t n, reduction_t reduction,
                      _Bool want_grad);
tensor_t *loss_elementwise(const char *caller, const tensor_t *pred, const tensor_t *target,
                           loss_term_fn fn, const double *params, reduction_t reduction,
                           _Bool want_grad);
tensor_t *loss_rowwise(const char *caller, const tensor_t *pred, const tensor_t *target,
                       loss_term_fn fn, const double *params, reduction_t reduction,
                       _Bool want_grad);
tensor_t *loss_indexed(const char *caller, const tensor_t *pred, const tensor_t *labels,
                       loss_row_fn fn, reduction_t reduction, _Bool want_grad);

/* ========================================================================
 * Module autograd
 * ======================================================================== */

/* --- include/struct.h --- */

typedef enum autograd_op {
  AG_LEAF = 0,
  AG_ADD,
  AG_SUB,
  AG_MUL,
  AG_DIV,
  AG_MOD,
  AG_POW,
  AG_MAXIMUM,
  AG_MINIMUM,
  AG_NEG,
  AG_ABS,
  AG_LOG,
  AG_EXP,
  AG_SQRT,
  AG_SQUARE,
  AG_SIGN,
  AG_MATMUL,
  AG_DOT,
  AG_SUM,
  AG_MEAN,
  AG_MAX,
  AG_MIN,
  AG_TRANSPOSE,
  AG_UNSQUEEZE,
  AG_SQUEEZE,
  AG_EXPAND,
  AG_CONTIGUOUS,
  AG_CAST,
  AG_COUNT
} autograd_op_t;
typedef struct autograd_node {
  tensor_t *value;
  tensor_t *grad;
  uint64_t id;
  uint32_t refcount;
  autograd_op_t op;
  _Bool keepdim;
  _Bool requires_grad;
  uint8_t nparents;
  uint8_t naxes;
  uint8_t axes[4];
  struct autograd_node *parents[];
} autograd_node_t;
typedef tensor_t *(*autograd_binary_fn_t)(const tensor_t *, const tensor_t *);
typedef tensor_t *(*autograd_unary_fn_t)(const tensor_t *);
typedef tensor_t *(*autograd_reduce_fn_t)(const tensor_t *, int, _Bool);
typedef _Bool (*autograd_rule_t)(const struct autograd_node *node, size_t parent, tensor_t **out);

/* --- include/proto.h --- */

API autograd_node_t *autograd_leaf(tensor_t *value, _Bool requires_grad);
API autograd_node_t *autograd_constant(double value, dtype_t dtype);
API autograd_node_t *autograd_retain(autograd_node_t *node);
API void autograd_release(autograd_node_t *node);
API tensor_t *autograd_value(const autograd_node_t *node);
API tensor_t *autograd_grad(const autograd_node_t *node);
API _Bool autograd_set_grad_enabled(_Bool enabled);
API _Bool autograd_is_grad_enabled(void);

/* --- include/ag_base_op_list.def --- */

API autograd_node_t *autograd_add(autograd_node_t *a, autograd_node_t *b);
API autograd_node_t *autograd_sub(autograd_node_t *a, autograd_node_t *b);
API autograd_node_t *autograd_mul(autograd_node_t *a, autograd_node_t *b);
API autograd_node_t *autograd_div(autograd_node_t *a, autograd_node_t *b);
API autograd_node_t *autograd_mod(autograd_node_t *a, autograd_node_t *b);
API autograd_node_t *autograd_pow(autograd_node_t *a, autograd_node_t *b);
API autograd_node_t *autograd_maximum(autograd_node_t *a, autograd_node_t *b);
API autograd_node_t *autograd_minimum(autograd_node_t *a, autograd_node_t *b);
API autograd_node_t *autograd_neg(autograd_node_t *a);
API autograd_node_t *autograd_abs(autograd_node_t *a);
API autograd_node_t *autograd_log(autograd_node_t *a);
API autograd_node_t *autograd_exp(autograd_node_t *a);
API autograd_node_t *autograd_sqrt(autograd_node_t *a);
API autograd_node_t *autograd_square(autograd_node_t *a);
API autograd_node_t *autograd_sign(autograd_node_t *a);
API autograd_node_t *autograd_matmul(autograd_node_t *a, autograd_node_t *b);
API autograd_node_t *autograd_dot(autograd_node_t *a, autograd_node_t *b);
API autograd_node_t *autograd_sum(autograd_node_t *a, int axis, _Bool keepdim);
API autograd_node_t *autograd_mean(autograd_node_t *a, int axis, _Bool keepdim);
API autograd_node_t *autograd_max(autograd_node_t *a, int axis, _Bool keepdim);
API autograd_node_t *autograd_min(autograd_node_t *a, int axis, _Bool keepdim);
API autograd_node_t *autograd_transpose(autograd_node_t *a, uint8_t dim0, uint8_t dim1);
API autograd_node_t *autograd_unsqueeze(autograd_node_t *a, uint8_t dim);
API autograd_node_t *autograd_squeeze(autograd_node_t *a);
API autograd_node_t *autograd_expand(autograd_node_t *a, uint8_t ndim, const uint64_t *shape);
API autograd_node_t *autograd_contiguous(autograd_node_t *a);
API autograd_node_t *autograd_cast(autograd_node_t *a, dtype_t dtype);

/* --- include/proto.h --- */

API _Bool autograd_backward(autograd_node_t *root);
API void autograd_zero_grad(autograd_node_t *node);
autograd_node_t *autograd_node_new(autograd_op_t op, tensor_t *value, uint8_t nparents,
                                   autograd_node_t *const *parents);
autograd_node_t *autograd_record(autograd_op_t op, tensor_t *value, uint8_t nparents,
                                 autograd_node_t *const *parents);
autograd_node_t *autograd_binary_op(const char *caller, autograd_op_t op, autograd_binary_fn_t fn,
                                    autograd_node_t *a, autograd_node_t *b);
autograd_node_t *autograd_unary_op(const char *caller, autograd_op_t op, autograd_unary_fn_t fn,
                                   autograd_node_t *a);
autograd_node_t *autograd_reduce_op(const char *caller, autograd_op_t op, autograd_reduce_fn_t fn,
                                    autograd_node_t *a, int axis, _Bool keepdim);
uint64_t autograd_next_id(void);
autograd_node_t *autograd_fused(autograd_op_t op, tensor_t *value, uint8_t nnodes,
                                autograd_node_t *const *nodes, uint8_t nparams,
                                const double *params, int reduction);
_Bool autograd_check_operands(const char *caller, uint8_t n, autograd_node_t *const *nodes);
autograd_rule_t autograd_fused_rule(autograd_op_t op);
_Bool autograd_accumulate(autograd_node_t *node, const tensor_t *contribution);
tensor_t *autograd_unbroadcast(const tensor_t *grad, uint8_t ndim, const uint64_t *shape);
_Bool autograd_apply_rule(autograd_node_t *node);
autograd_node_t **autograd_collect(autograd_node_t *root, size_t *count);
_Bool autograd_rule_arith(const autograd_node_t *node, size_t parent, tensor_t **out);
_Bool autograd_rule_extrema(const autograd_node_t *node, size_t parent, tensor_t **out);
_Bool autograd_rule_unary(const autograd_node_t *node, size_t parent, tensor_t **out);
_Bool autograd_rule_product(const autograd_node_t *node, size_t parent, tensor_t **out);
_Bool autograd_rule_reduce(const autograd_node_t *node, size_t parent, tensor_t **out);
_Bool autograd_rule_shape(const autograd_node_t *node, size_t parent, tensor_t **out);
_Bool autograd_rule_copy(const autograd_node_t *node, size_t parent, tensor_t **out);
tensor_t *autograd_scalar_like(const tensor_t *like, double value);
tensor_t *autograd_reshape_like(const tensor_t *grad, const tensor_t *like);
_Bool autograd_rule_finish(const tensor_t *like, tensor_t *t, tensor_t **out);

/* --- include/main.h --- */

static inline _Bool autograd_op_is_valid(const char *caller, int op) {
  if (op >= 0 && op < AG_COUNT)
    return 1;
  set_error("%s: %d op is invalid", caller ? caller : "autograd_op_is_valid", op);
  return 0;
}
static inline tensor_t *ag_consume_mul(tensor_t *own, const tensor_t *other) {
  tensor_t *r = own ? tensor_mul_broadcast(own, other) : ((void *)0);
  tensor_release(own);
  return r;
}
static inline tensor_t *ag_consume_div(tensor_t *own, const tensor_t *other) {
  tensor_t *r = own ? tensor_div_broadcast(own, other) : ((void *)0);
  tensor_release(own);
  return r;
}
static inline tensor_t *ag_consume_sub(tensor_t *own, const tensor_t *other) {
  tensor_t *r = own ? tensor_sub_broadcast(own, other) : ((void *)0);
  tensor_release(own);
  return r;
}
static inline tensor_t *ag_consume_neg(tensor_t *own) {
  tensor_t *r = own ? tensor_neg(own) : ((void *)0);
  tensor_release(own);
  return r;
}
static inline tensor_t *ag_consume_cast(tensor_t *own, dtype_t dtype) {
  tensor_t *r = own ? tensor_cast(own, dtype) : ((void *)0);
  tensor_release(own);
  return r;
}
static inline tensor_t *ag_scaled(const tensor_t *x, double c) {
  tensor_t *k = x ? autograd_scalar_like(x, c) : ((void *)0);
  tensor_t *r = k ? tensor_mul_broadcast(x, k) : ((void *)0);
  tensor_release(k);
  return r;
}

/* ========================================================================
 * Module optim
 * ======================================================================== */

/* --- include/struct.h --- */

typedef enum optim_family { OPTIM_ELEMENT = 0, OPTIM_GLOBAL, OPTIM_MATRIX } optim_family_t;
typedef enum optim_kind {
  OPTIM_SGD,
  OPTIM_SGD_MOMENTUM,
  OPTIM_NAG,
  OPTIM_ADAGRAD,
  OPTIM_RMSPROP,
  OPTIM_ADADELTA,
  OPTIM_ADAM,
  OPTIM_ADAMW,
  OPTIM_AMSGRAD,
  OPTIM_NADAM,
  OPTIM_ADAMAX,
  OPTIM_RADAM,
  OPTIM_ADABELIEF,
  OPTIM_YOGI,
  OPTIM_ADAFACTOR,
  OPTIM_LION,
  OPTIM_ADAN,
  OPTIM_ADEMAMIX,
  OPTIM_ADOPT,
  OPTIM_PRODIGY,
  OPTIM_MUON,
  OPTIM_D_MUON,
  OPTIM_SOPHIA,
  OPTIM_SOAP,
  OPTIM_SHAMPOO,
  OPTIM_MARS,
  OPTIM_GALORE,
  OPTIM_KFAC,
  OPTIM_LAMB,
  OPTIM_LARS,
  OPTIM_COUNT
} optim_kind_t;
typedef struct optim {
  optim_kind_t kind;
  autograd_node_t **params;
  size_t nparams;
  tensor_t **state;
  double hyper[8];
  uint64_t step;
} optim_t;
typedef void (*optim_term_fn)(double *param, double grad, double *state, const double *hyper,
                              uint64_t step);

/* --- include/optim_op_list.def --- */

API optim_t *optim_sgd(autograd_node_t *const *params, size_t nparams, double lr,
                       double weight_decay);
API optim_t *optim_sgd_momentum(autograd_node_t *const *params, size_t nparams, double lr,
                                double momentum, double dampening, double weight_decay);
API optim_t *optim_nag(autograd_node_t *const *params, size_t nparams, double lr, double momentum,
                       double weight_decay);
API optim_t *optim_adagrad(autograd_node_t *const *params, size_t nparams, double lr,
                           double lr_decay, double eps, double weight_decay);
API optim_t *optim_rmsprop(autograd_node_t *const *params, size_t nparams, double lr, double alpha,
                           double eps, double weight_decay);
API optim_t *optim_adadelta(autograd_node_t *const *params, size_t nparams, double lr, double rho,
                            double eps, double weight_decay);
API optim_t *optim_adam(autograd_node_t *const *params, size_t nparams, double lr, double beta1,
                        double beta2, double eps, double weight_decay);
API optim_t *optim_adamw(autograd_node_t *const *params, size_t nparams, double lr, double beta1,
                         double beta2, double eps, double weight_decay);
API optim_t *optim_amsgrad(autograd_node_t *const *params, size_t nparams, double lr, double beta1,
                           double beta2, double eps, double weight_decay);
API optim_t *optim_nadam(autograd_node_t *const *params, size_t nparams, double lr, double beta1,
                         double beta2, double eps, double weight_decay);
API optim_t *optim_adamax(autograd_node_t *const *params, size_t nparams, double lr, double beta1,
                          double beta2, double eps, double weight_decay);
API optim_t *optim_radam(autograd_node_t *const *params, size_t nparams, double lr, double beta1,
                         double beta2, double eps, double weight_decay);
API optim_t *optim_adabelief(autograd_node_t *const *params, size_t nparams, double lr,
                             double beta1, double beta2, double eps, double weight_decay);
API optim_t *optim_yogi(autograd_node_t *const *params, size_t nparams, double lr, double beta1,
                        double beta2, double eps, double weight_decay);
API optim_t *optim_adafactor(autograd_node_t *const *params, size_t nparams, double lr,
                             double beta2_decay, double eps1, double eps2, double clip_threshold,
                             double weight_decay);
API optim_t *optim_lion(autograd_node_t *const *params, size_t nparams, double lr, double beta1,
                        double beta2, double weight_decay);
API optim_t *optim_adan(autograd_node_t *const *params, size_t nparams, double lr, double beta1,
                        double beta2, double beta3, double eps, double weight_decay);
API optim_t *optim_ademamix(autograd_node_t *const *params, size_t nparams, double lr, double beta1,
                            double beta2, double beta3, double alpha, double eps,
                            double weight_decay);
API optim_t *optim_adopt(autograd_node_t *const *params, size_t nparams, double lr, double beta1,
                         double beta2, double eps, double weight_decay);
API optim_t *optim_prodigy(autograd_node_t *const *params, size_t nparams, double lr, double beta1,
                           double beta2, double beta3, double eps, double weight_decay, double d0,
                           double d_coef);
API optim_t *optim_muon(autograd_node_t *const *params, size_t nparams, double lr, double momentum,
                        _Bool nesterov, int ns_steps, double weight_decay);
API optim_t *optim_d_muon(autograd_node_t *const *params, size_t nparams, double lr,
                          double momentum, _Bool nesterov, int ns_steps, double weight_decay);
API optim_t *optim_sophia(autograd_node_t *const *params, size_t nparams, double lr, double beta1,
                          double beta2, double rho, double eps, double weight_decay);
API optim_t *optim_soap(autograd_node_t *const *params, size_t nparams, double lr, double beta1,
                        double beta2, double eps, double weight_decay, int precondition_frequency);
API optim_t *optim_shampoo(autograd_node_t *const *params, size_t nparams, double lr,
                           double momentum, double eps, int update_frequency, double weight_decay);
API optim_t *optim_mars(autograd_node_t *const *params, size_t nparams, double lr, double beta1,
                        double beta2, double gamma, double eps, double weight_decay);
API optim_t *optim_galore(autograd_node_t *const *params, size_t nparams, double lr, double beta1,
                          double beta2, double eps, int rank, int update_frequency, double scale);
API optim_t *optim_kfac(autograd_node_t *const *params, size_t nparams, double lr, double damping,
                        double stat_decay, int update_frequency, double weight_decay);
API optim_t *optim_lamb(autograd_node_t *const *params, size_t nparams, double lr, double beta1,
                        double beta2, double eps, double weight_decay);
API optim_t *optim_lars(autograd_node_t *const *params, size_t nparams, double lr, double momentum,
                        double trust_coefficient, double eps, double weight_decay);

/* --- include/proto.h --- */

API _Bool optim_step(optim_t *opt);
API void optim_zero_grad(optim_t *opt);
API void optim_free(optim_t *opt);
optim_t *optim_new(const char *caller, optim_kind_t kind, autograd_node_t *const *params,
                   size_t nparams, const double *hyper, size_t nhyper);
_Bool optim_run_element(optim_t *opt, optim_term_fn fn, size_t nstate);

/* ========================================================================
 * Module layers
 * ======================================================================== */

/* --- include/struct.h --- */

typedef enum layer_family {
  LAYER_STATELESS = 0,
  LAYER_LEARNED,
  LAYER_NORM,
  LAYER_RECURRENT,
  LAYER_ATTENTION,
  LAYER_CONV,
  LAYER_POOL
} layer_family_t;
typedef enum layer_kind {
  LAYER_IDENTITY,
  LAYER_RELU,
  LAYER_SIGMOID,
  LAYER_TANH,
  LAYER_GELU,
  LAYER_LEAKY_RELU,
  LAYER_ELU,
  LAYER_SOFTMAX,
  LAYER_LOG_SOFTMAX,
  LAYER_FLATTEN,
  LAYER_DROPOUT,
  LAYER_LINEAR,
  LAYER_EMBEDDING,
  LAYER_BATCHNORM1D,
  LAYER_LAYERNORM,
  LAYER_GROUPNORM,
  LAYER_RNN,
  LAYER_LSTM,
  LAYER_GRU,
  LAYER_MULTIHEAD_ATTENTION,
  LAYER_COUNT
} layer_kind_t;
typedef struct layer {
  layer_kind_t kind;
  autograd_node_t **params;
  size_t nparams;
  tensor_t **buffers;
  size_t nbuffers;
  double hyper[8];
  _Bool training;
} layer_t;

/* --- include/layer_op_list.def --- */

API layer_t *layer_identity(void);
API layer_t *layer_relu(void);
API layer_t *layer_sigmoid(void);
API layer_t *layer_tanh(void);
API layer_t *layer_gelu(void);
API layer_t *layer_leaky_relu(double alpha);
API layer_t *layer_elu(double alpha);
API layer_t *layer_softmax(int64_t axis);
API layer_t *layer_log_softmax(int64_t axis);
API layer_t *layer_flatten(int64_t start_dim, int64_t end_dim);
API layer_t *layer_dropout(double p);
API layer_t *layer_linear(uint64_t in_features, uint64_t out_features, _Bool bias);
API layer_t *layer_embedding(uint64_t num_embeddings, uint64_t dim);
API layer_t *layer_batchnorm1d(uint64_t features, double eps, double momentum);
API layer_t *layer_layernorm(uint64_t features, double eps);
API layer_t *layer_groupnorm(uint64_t groups, uint64_t channels, double eps);
API layer_t *layer_rnn(uint64_t input_size, uint64_t hidden_size, _Bool bias);
API layer_t *layer_lstm(uint64_t input_size, uint64_t hidden_size, _Bool bias);
API layer_t *layer_gru(uint64_t input_size, uint64_t hidden_size, _Bool bias);
API layer_t *layer_multihead_attention(uint64_t embed_dim, uint64_t num_heads, _Bool bias);

/* --- include/proto.h --- */

API autograd_node_t *layer_forward(layer_t *layer, autograd_node_t *x);
API autograd_node_t *const *layer_params(const layer_t *layer, size_t *n);
API void layer_train(layer_t *layer, _Bool training);
API void layer_zero_grad(layer_t *layer);
API uint64_t layer_num_params(const layer_t *layer);
API void layer_free(layer_t *layer);
layer_t *layer_new(const char *caller, layer_kind_t kind, size_t nparams, size_t nbuffers,
                   const double *hyper, size_t nhyper);
autograd_node_t *layer_run_stateless(layer_t *layer, autograd_node_t *x);
autograd_node_t *layer_run_learned(layer_t *layer, autograd_node_t *x);
autograd_node_t *layer_run_norm(layer_t *layer, autograd_node_t *x);
autograd_node_t *layer_run_recurrent(layer_t *layer, autograd_node_t *x);
autograd_node_t *layer_run_attention(layer_t *layer, autograd_node_t *x);
_Bool layer_init_kaiming(const char *caller, tensor_t *weight, uint64_t fan_in);
_Bool layer_init_xavier(const char *caller, tensor_t *weight, uint64_t fan_in, uint64_t fan_out);

/* ========================================================================
 * Module cnn
 * ======================================================================== */

/* --- include/cnn_op_list.def --- */

LAYER_CONV1D, LAYER_CONV2D, LAYER_CONV_TRANSPOSE2D, LAYER_MAXPOOL2D, LAYER_AVGPOOL2D,
    LAYER_ADAPTIVE_AVGPOOL2D, LAYER_GLOBAL_AVGPOOL2D, LAYER_UPSAMPLE2D, LAYER_BATCHNORM2D,
    LAYER_DROPOUT2D, typedef struct cnn_geometry {
  uint64_t kernel_h;

  /* --- include/struct.h --- */

  uint64_t kernel_w;
  uint64_t stride_h;
  uint64_t stride_w;
  uint64_t pad_h;
  uint64_t pad_w;
} cnn_geometry_t;

/* --- include/cnn_op_list.def --- */

API layer_t *cnn_conv1d(uint64_t in_channels, uint64_t out_channels, uint64_t kernel,
                        uint64_t stride, uint64_t padding, _Bool bias);
API layer_t *cnn_conv2d(uint64_t in_channels, uint64_t out_channels, uint64_t kernel_h,
                        uint64_t kernel_w, uint64_t stride, uint64_t padding, _Bool bias);
API layer_t *cnn_conv_transpose2d(uint64_t in_channels, uint64_t out_channels, uint64_t kernel,
                                  uint64_t stride, uint64_t padding, _Bool bias);
API layer_t *cnn_maxpool2d(uint64_t kernel, uint64_t stride, uint64_t padding);
API layer_t *cnn_avgpool2d(uint64_t kernel, uint64_t stride, uint64_t padding);
API layer_t *cnn_adaptive_avgpool2d(uint64_t out_h, uint64_t out_w);
API layer_t *cnn_global_avgpool2d(void);
API layer_t *cnn_upsample2d(uint64_t scale_factor);
API layer_t *cnn_batchnorm2d(uint64_t channels, double eps, double momentum);
API layer_t *cnn_dropout2d(double p);

/* --- include/proto.h --- */

API autograd_node_t *cnn_f_conv2d(autograd_node_t *x, autograd_node_t *weight,
                                  autograd_node_t *bias, const cnn_geometry_t *geometry);
API autograd_node_t *cnn_f_conv1d(autograd_node_t *x, autograd_node_t *weight,
                                  autograd_node_t *bias, uint64_t stride, uint64_t padding);
API autograd_node_t *cnn_f_conv_transpose2d(autograd_node_t *x, autograd_node_t *weight,
                                            autograd_node_t *bias, const cnn_geometry_t *geometry);
API autograd_node_t *cnn_f_max_pool2d(autograd_node_t *x, const cnn_geometry_t *geometry);
API autograd_node_t *cnn_f_avg_pool2d(autograd_node_t *x, const cnn_geometry_t *geometry);
API autograd_node_t *cnn_f_adaptive_avg_pool2d(autograd_node_t *x, uint64_t out_h, uint64_t out_w);
API autograd_node_t *cnn_f_upsample2d(autograd_node_t *x, uint64_t scale_factor);
API uint64_t cnn_out_size(uint64_t in, uint64_t kernel, uint64_t stride, uint64_t padding);
API tensor_t *cnn_im2col(const tensor_t *x, const cnn_geometry_t *geometry);
API tensor_t *cnn_col2im(const tensor_t *cols, uint64_t batch, uint64_t channels, uint64_t height,
                         uint64_t width, const cnn_geometry_t *geometry);

/* ========================================================================
 * Module nn
 * ======================================================================== */

/* --- include/struct.h --- */

typedef struct nn {
  layer_t **layers;
  size_t nlayers;
  autograd_node_t **params;
  size_t nparams;
  _Bool training;
} nn_t;

/* --- include/proto.h --- */

API nn_t *nn_sequential(layer_t *const *layers, size_t nlayers);
API nn_t *nn_mlp(const uint64_t *sizes, size_t nsizes, layer_kind_t activation);
API void nn_free(nn_t *net);
API autograd_node_t *nn_forward(nn_t *net, autograd_node_t *x);
API tensor_t *nn_predict(nn_t *net, const tensor_t *x);
API void nn_train(nn_t *net, _Bool training);
API void nn_zero_grad(nn_t *net);
API uint64_t nn_num_params(const nn_t *net);
typedef autograd_node_t *(*nn_loss_fn)(autograd_node_t *pred, autograd_node_t *target,
                                       int reduction);
API double nn_train_step(nn_t *net, optim_t *opt, nn_loss_fn loss, const tensor_t *x,
                         const tensor_t *y);
API _Bool nn_fit(nn_t *net, optim_t *opt, nn_loss_fn loss, const tensor_t *x, const tensor_t *y,
                 uint64_t epochs, uint64_t batch_size, double *history);
API double nn_evaluate(nn_t *net, nn_loss_fn loss, const tensor_t *x, const tensor_t *y);
API _Bool nn_save(const nn_t *net, const char *path);
API _Bool nn_load(nn_t *net, const char *path);

/* ========================================================================
 * Module models
 * ======================================================================== */

/* --- include/struct.h --- */

typedef enum model_family {
  MODEL_REGRESSOR = 0,
  MODEL_CLASSIFIER,
  MODEL_CLUSTER,
  MODEL_TRANSFORM
} model_family_t;
typedef enum model_kind {
  MODEL_LINEAR_REGRESSION,
  MODEL_RIDGE,
  MODEL_LASSO,
  MODEL_ELASTIC_NET,
  MODEL_LOGISTIC_REGRESSION,
  MODEL_PERCEPTRON,
  MODEL_LINEAR_SVM,
  MODEL_SVM,
  MODEL_KNN,
  MODEL_GAUSSIAN_NB,
  MODEL_LDA,
  MODEL_DECISION_TREE,
  MODEL_RANDOM_FOREST,
  MODEL_GRADIENT_BOOSTING,
  MODEL_ADABOOST,
  MODEL_KMEANS,
  MODEL_DBSCAN,
  MODEL_GMM,
  MODEL_AGGLOMERATIVE,
  MODEL_PCA,
  MODEL_COUNT
} model_kind_t;
typedef struct model {
  model_kind_t kind;
  double hyper[8];
  tensor_t *attrs[8];
  size_t nattrs;
  uint64_t n_features;
  _Bool fitted;
} model_t;

/* --- include/model_op_list.def --- */

API model_t *model_linear_regression(_Bool fit_intercept);
API model_t *model_ridge(double alpha, _Bool fit_intercept);
API model_t *model_lasso(double alpha, uint64_t max_iter, double tol);
API model_t *model_elastic_net(double alpha, double l1_ratio, uint64_t max_iter, double tol);
API model_t *model_logistic_regression(double c, uint64_t max_iter, double tol);
API model_t *model_perceptron(double alpha, uint64_t max_iter, double tol);
API model_t *model_linear_svm(double c, uint64_t max_iter, double tol);
API model_t *model_svm(double c, int64_t kernel, double gamma, uint64_t degree, double tol);
API model_t *model_knn(uint64_t n_neighbors, _Bool distance_weighted);
API model_t *model_gaussian_nb(double var_smoothing);
API model_t *model_lda(double shrinkage);
API model_t *model_decision_tree(uint64_t max_depth, uint64_t min_samples_split,
                                 uint64_t min_samples_leaf);
API model_t *model_random_forest(uint64_t n_estimators, uint64_t max_depth,
                                 uint64_t min_samples_split, uint64_t seed);
API model_t *model_gradient_boosting(uint64_t n_estimators, double learning_rate,
                                     uint64_t max_depth);
API model_t *model_adaboost(uint64_t n_estimators, double learning_rate);
API model_t *model_kmeans(uint64_t n_clusters, uint64_t max_iter, double tol, uint64_t seed);
API model_t *model_dbscan(double eps, uint64_t min_samples);
API model_t *model_gmm(uint64_t n_components, uint64_t max_iter, double tol, uint64_t seed);
API model_t *model_agglomerative(uint64_t n_clusters, int64_t linkage);
API model_t *model_pca(uint64_t n_components, _Bool whiten);

/* --- include/proto.h --- */

API _Bool model_fit(model_t *model, const tensor_t *x, const tensor_t *y);
API tensor_t *model_predict(const model_t *model, const tensor_t *x);
API tensor_t *model_predict_proba(const model_t *model, const tensor_t *x);
API tensor_t *model_transform(const model_t *model, const tensor_t *x);
API tensor_t *model_inverse_transform(const model_t *model, const tensor_t *x);
API tensor_t *model_fit_predict(model_t *model, const tensor_t *x);
API double model_score(const model_t *model, const tensor_t *x, const tensor_t *y);
API const tensor_t *model_attr(const model_t *model, const char *name);
API model_family_t model_family(const model_t *model);
API void model_free(model_t *model);
model_t *model_new(const char *caller, model_kind_t kind, const double *hyper, size_t nhyper);
_Bool model_check_input(const char *caller, const model_t *model, const tensor_t *x);
_Bool model_set_attr(model_t *model, size_t index, tensor_t *value);

/* ========================================================================
 * Module cuddle
 * ======================================================================== */

/* --- include/struct.h --- */

typedef int col_type_t;
typedef enum cmp_op { DF_EQ, DF_NE, DF_LT, DF_LE, DF_GT, DF_GE, DF_CMP_COUNT } cmp_op_t;
typedef enum agg_kind { AGG_SUM = 0, AGG_MEAN, AGG_MIN, AGG_MAX, AGG_COUNT } agg_kind_t;
typedef struct column {
  char *name;
  col_type_t type;
  tensor_t *values;
  char **strings;
  uint8_t *valid;
} column_t;
typedef struct dataframe {
  size_t nrows;
  size_t ncols;
  column_t *cols;
} dataframe_t;

/* --- include/proto.h --- */

API dataframe_t *df_read_csv(const char *path, char sep);
API _Bool df_write_csv(const dataframe_t *df, const char *path, char sep);
API void df_free(dataframe_t *df);
API int df_column_index(const dataframe_t *df, const char *name);
API const tensor_t *df_column_tensor(const dataframe_t *df, const char *name);
API dataframe_t *df_copy(const dataframe_t *df);
API _Bool df_get_int(const dataframe_t *df, size_t row, const char *column, int64_t *out);
API _Bool df_get_float(const dataframe_t *df, size_t row, const char *column, double *out);
API const char *df_get_string(const dataframe_t *df, size_t row, const char *column);
API _Bool df_is_null(const dataframe_t *df, size_t row, const char *column);
API dataframe_t *df_head(const dataframe_t *df, size_t n);
API dataframe_t *df_tail(const dataframe_t *df, size_t n);
API dataframe_t *df_filter(const dataframe_t *df, const tensor_t *mask);
API dataframe_t *df_sort(const dataframe_t *df, const char *column, _Bool ascending);
API tensor_t *df_where_num(const dataframe_t *df, const char *column, cmp_op_t op, double value);
API tensor_t *df_where_str(const dataframe_t *df, const char *column, cmp_op_t op,
                           const char *value);
API tensor_t *df_mask_and(const tensor_t *a, const tensor_t *b);
API tensor_t *df_mask_or(const tensor_t *a, const tensor_t *b);
API tensor_t *df_mask_not(const tensor_t *a);
API dataframe_t *df_select(const dataframe_t *df, const char *const *names, size_t n);
API dataframe_t *df_drop(const dataframe_t *df, const char *const *names, size_t n);
API dataframe_t *df_with_column(const dataframe_t *df, const char *name, const tensor_t *values);
API dataframe_t *df_astype(const dataframe_t *df, const char *column, col_type_t type);
API dataframe_t *df_apply(const dataframe_t *df, const char *column, double (*f)(double));
API dataframe_t *df_dropna(const dataframe_t *df);
API dataframe_t *df_fillna_num(const dataframe_t *df, const char *column, double value);
API dataframe_t *df_fillna_str(const dataframe_t *df, const char *column, const char *value);
API dataframe_t *df_groupby(const dataframe_t *df, const char *key, const char *const *values,
                            size_t n, agg_kind_t agg);
API dataframe_t *df_unique(const dataframe_t *df, const char *column);
API dataframe_t *df_value_counts(const dataframe_t *df, const char *column);
API dataframe_t *df_describe(const dataframe_t *df);
API dataframe_t *df_corr(const dataframe_t *df);
API void df_info(const dataframe_t *df);
API void df_print(const dataframe_t *df, size_t n);
API tensor_t *df_to_tensor(const dataframe_t *df, const char *const *names, size_t n,
                           dtype_t dtype);
API dataframe_t *df_from_tensor(const tensor_t *t, const char *const *names);
API _Bool df_split_xy(const dataframe_t *df, const char *target, tensor_t **x, dtype_t x_dtype,
                      tensor_t **y, dtype_t y_dtype);
char *df_strdup(const char *s);
int text_casecmp(const char *a, const char *b);
size_t csv_split_line(char *line, char sep, char **fields, size_t max);
_Bool cell_is_null(const char *s);
_Bool cell_is_bool(const char *s);
_Bool cell_is_int(const char *s);
_Bool cell_is_float(const char *s);
col_type_t csv_infer_type(char *const *cells, size_t n);
_Bool column_init(column_t *c, const char *name, col_type_t type, size_t n);
void column_free(column_t *c);
_Bool column_set_null(column_t *c, size_t row, size_t nrows);
_Bool column_is_null(const column_t *c, size_t row);
_Bool column_copy_cell(column_t *dst, size_t i, const column_t *src, size_t j, size_t nrows);
dataframe_t *df_alloc(size_t ncols, size_t nrows);
dataframe_t *df_gather(const dataframe_t *df, const size_t *idx, size_t n);
column_t *df_find(const dataframe_t *df, const char *name);
double column_number(const column_t *c, size_t row);
void *column_data(const column_t *c);
int64_t column_int(const column_t *c, size_t row);
_Bool column_set_int(column_t *c, size_t row, int64_t value);
_Bool column_is_float(const column_t *c);
_Bool type_is_float(col_type_t type);
const char *column_type_name(col_type_t type);
void column_format(const column_t *c, size_t row, char *buf, size_t size, _Bool full);
_Bool is_numeric(const column_t *c);
size_t *sort_indices(const column_t *c, size_t n, _Bool asc);
size_t run_end(const column_t *c, const size_t *idx, size_t from, size_t n);
double agg_run(const column_t *c, const size_t *idx, size_t from, size_t to, agg_kind_t agg,
               _Bool *present);
_Bool column_missing(const column_t *c, size_t row);
_Bool column_set_number(column_t *c, size_t row, double value);
int column_compare(const column_t *c, size_t i, size_t j);

/* ========================================================================
 * Modules d'erreur et communs
 * ======================================================================== */

/* ========================================================================
 * PLANIFIÉ — Phase 3 : vision par ordinateur (module vision, pas encore codé)
 * Images : tenseurs float32 de forme (C, H, W) ou (N, C, H, W), valeurs dans [0, 1].
 * ======================================================================== */
typedef struct { float x1, y1, x2, y2, score; int label; } vision_box_t;

/* Filtres et convolution */
API tensor_t *vision_convolve(const tensor_t *img, const tensor_t *kernel, int stride, int padding);
API tensor_t *vision_sobel(const tensor_t *img, tensor_t **gx, tensor_t **gy); /* renvoie la magnitude */
API tensor_t *vision_gaussian_blur(const tensor_t *img, int size, double sigma);
API tensor_t *vision_grayscale(const tensor_t *img);
API tensor_t *vision_resize(const tensor_t *img, int height, int width);

/* Extraction de caractéristiques (manuelle) */
API tensor_t *vision_histogram(const tensor_t *img, int bins);
API tensor_t *vision_hog(const tensor_t *img, int cell, int bins);
API tensor_t *vision_features(const tensor_t *img); /* histogramme + HOG concaténés */

/* Augmentation */
API tensor_t *vision_flip(const tensor_t *img, bool horizontal);
API tensor_t *vision_rotate(const tensor_t *img, double degrees);
API tensor_t *vision_crop(const tensor_t *img, int top, int left, int height, int width);
API tensor_t *vision_adjust(const tensor_t *img, double brightness, double contrast);
API tensor_t *vision_augment(const tensor_t *img, uint64_t seed); /* pipeline aléatoire */

/* Classification (jeu de données simple, transfer learning) */
API tensor_t *vision_load_dataset(const char *dir, tensor_t **labels);
API nn_t *vision_classifier(int channels, int height, int width, int classes);
API int vision_transfer(nn_t *model, int freeze_layers); /* gèle les premières couches */
API tensor_t *vision_classify(nn_t *model, const tensor_t *img);

/* Détection d'objets */
API double vision_iou(const vision_box_t *a, const vision_box_t *b);
API size_t vision_nms(vision_box_t *boxes, size_t count, double iou_threshold);
API nn_t *vision_yolo_mini(int classes, int grid);
API size_t vision_detect(nn_t *model, const tensor_t *img, double score_threshold,
                         vision_box_t *out, size_t capacity);
API size_t vision_detect_faces(const tensor_t *img, vision_box_t *out, size_t capacity);

/* Webcam et API (nécessitent V4L2, hors C pur) */
API int vision_webcam_open(const char *device, int width, int height);
API tensor_t *vision_webcam_frame(int handle);
API void vision_webcam_close(int handle);
API int vision_api_serve(nn_t *model, int port);

/* ========================================================================
 * PLANIFIÉ — Phase 5 : NLP et transformers (module nlp, pas encore codé)
 * Les ids de tokens sont des tenseurs int64 de forme (N, T).
 * ======================================================================== */
typedef struct nlp_vocab nlp_vocab_t;

/* Prétraitement et tokenisation */
API char *nlp_normalize(const char *text); /* minuscules, ponctuation, espaces */
API size_t nlp_split_words(const char *text, char ***words);
API nlp_vocab_t *nlp_vocab_build(const char **texts, size_t count, size_t max_size);
API nlp_vocab_t *nlp_bpe_train(const char **texts, size_t count, size_t merges);
API tensor_t *nlp_encode(const nlp_vocab_t *vocab, const char *text, size_t max_len);
API char *nlp_decode(const nlp_vocab_t *vocab, const tensor_t *ids);
API void nlp_vocab_free(nlp_vocab_t *vocab);

/* Plongements (Word2Vec, skip-gram) */
API tensor_t *nlp_skipgram_pairs(const tensor_t *ids, int window);
API tensor_t *nlp_word2vec_train(const tensor_t *pairs, size_t vocab_size, int dim,
                                 int epochs, double lr);
API tensor_t *nlp_nearest(const tensor_t *embeddings, int64_t word_id, int k);

/* Attention et transformer */
API tensor_t *nlp_attention(const tensor_t *q, const tensor_t *k, const tensor_t *v,
                            const tensor_t *mask);
API tensor_t *nlp_self_attention(const tensor_t *x, const tensor_t *wq, const tensor_t *wk,
                                 const tensor_t *wv);
API tensor_t *nlp_positional_encoding(size_t length, size_t dim);
API layer_t *nlp_encoder_block(size_t dim, size_t heads, size_t hidden);
API layer_t *nlp_decoder_block(size_t dim, size_t heads, size_t hidden);

/* Mini GPT et applications */
API nn_t *nlp_gpt(size_t vocab, size_t dim, size_t heads, size_t layers, size_t context);
API size_t nlp_gpt_params(const nn_t *model); /* cible : environ 1 million */
API char *nlp_generate(nn_t *model, const nlp_vocab_t *vocab, const char *prompt,
                       size_t max_tokens, double temperature, int top_k);
API int nlp_finetune(nn_t *model, const tensor_t *ids, int epochs, double lr);
API int nlp_sentiment(nn_t *model, const nlp_vocab_t *vocab, const char *text);
API char *nlp_answer(nn_t *model, const nlp_vocab_t *vocab, const char *context,
                     const char *question);

/* Chatbot avec mémoire de contexte */
typedef struct nlp_chat nlp_chat_t;
API nlp_chat_t *nlp_chat_new(nn_t *model, const nlp_vocab_t *vocab, size_t memory_tokens);
API char *nlp_chat_say(nlp_chat_t *chat, const char *message);
API void nlp_chat_free(nlp_chat_t *chat);

