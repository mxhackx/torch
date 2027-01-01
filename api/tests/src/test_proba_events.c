/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** proba unit tests: sets, events, combinatorics, discrete variables, fits
*/
#include "main.h"
#include "../../src/proba/include/proto.h"
#include <criterion/criterion.h>
#include <math.h>
#include <string.h>

#define DATA(t) ((double *)tensor_data((tensor_t *)(t)))

static tensor_t *vec(const double *data, uint64_t n)
{
    tensor_t *t = tensor_from_data(data, n * sizeof(double), 1, &n, DT_FLOAT64);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

static const double SPACE[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
static const double EVEN[5] = {2, 4, 6, 8, 10};
static const double LOW[5] = {1, 2, 3, 4, 5};
static const double HALF[5] = {1, 2, 3, 4, 5};
static const double PAIR[2] = {1, 6};
static const double ONE[1] = {3};

Test(proba_sets, probability_and_complement)
{
    double d[6] = {1, 2, 2, 3, 3, 3};
    tensor_t *t = vec(d, 6);

    cr_assert_float_eq(proba_probability(t, 3), 0.5, 1e-15);
    cr_assert_float_eq(proba_probability(t, 9), 0.0, 1e-15);
    cr_assert_float_eq(proba_complement(t, 2), 2.0 / 3.0, 1e-15);
    tensor_release(t);
}

Test(proba_sets, probability_errors)
{
    cr_assert(isnan(proba_probability(NULL, 1)));
    cr_assert_not_null(strstr(last_error(), "proba_probability"));
}

Test(proba_sets, intersection_union_conditional_bayes)
{
    tensor_t *s = vec(SPACE, 10);
    tensor_t *a = vec(EVEN, 5);
    tensor_t *b = vec(LOW, 5);

    cr_assert_float_eq(proba_intersection(s, a, b), 0.2, 1e-15);
    cr_assert_float_eq(proba_union(s, a, b), 0.8, 1e-15);
    cr_assert_float_eq(proba_conditional(s, a, b), 0.4, 1e-15);
    cr_assert_float_eq(proba_bayes(s, a, b), 0.4, 1e-15);
    cr_assert_float_eq(proba_symmetric_difference(s, a, b), 0.6, 1e-15);
    tensor_release(s);
    tensor_release(a);
    tensor_release(b);
}

Test(proba_sets, independence_and_disjoint)
{
    tensor_t *s = vec(SPACE, 10);
    tensor_t *a = vec(HALF, 5);
    tensor_t *e = vec(PAIR, 2);
    tensor_t *even = vec(EVEN, 5);
    tensor_t *one = vec(ONE, 1);
    bool r = false;

    cr_assert(proba_is_independent(s, a, e, &r), "%s", last_error());
    cr_assert(r);
    cr_assert(proba_is_independent(s, a, even, &r));
    cr_assert_not(r);
    cr_assert(proba_is_disjoint(s, even, one, &r));
    cr_assert(r);
    cr_assert(proba_is_disjoint(s, a, one, &r));
    cr_assert_not(r);
    cr_assert_not(proba_is_disjoint(s, a, one, NULL));
    tensor_release(s);
    tensor_release(a);
    tensor_release(e);
    tensor_release(even);
    tensor_release(one);
}

Test(proba_sets, conditional_on_impossible_event_is_an_error)
{
    double none[1] = {99};
    tensor_t *s = vec(SPACE, 10);
    tensor_t *a = vec(EVEN, 5);
    tensor_t *b = vec(none, 1);

    cr_assert(isnan(proba_conditional(s, a, b)));
    cr_assert_not_null(strstr(last_error(), "P(B) is 0"));
    cr_assert(isnan(proba_bayes(s, a, b)));
    tensor_release(s);
    tensor_release(a);
    tensor_release(b);
}

Test(proba_sets, many_events)
{
    tensor_t *s = vec(SPACE, 10);
    tensor_t *a = vec(EVEN, 5);
    tensor_t *b = vec(LOW, 5);
    tensor_t *e = vec(PAIR, 2);
    const tensor_t *ev[3] = {a, b, e};

    cr_assert_float_eq(proba_intersection_many(s, ev, 3), 0.0, 1e-15);
    cr_assert_float_eq(proba_union_many(s, ev, 3), 0.8, 1e-15);
    cr_assert(isnan(proba_union_many(s, ev, 0)));
    tensor_release(s);
    tensor_release(a);
    tensor_release(b);
    tensor_release(e);
}

Test(proba_sets, mutual_independence)
{
    double c1[4] = {1, 2, 3, 4}, c2[4] = {1, 2, 5, 6}, c3[4] = {1, 3, 5, 7};
    double sp[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    tensor_t *s = vec(sp, 8);
    tensor_t *a = vec(c1, 4);
    tensor_t *b = vec(c2, 4);
    tensor_t *c = vec(c3, 4);
    const tensor_t *ev[3] = {a, b, c};
    bool r = false;

    cr_assert(proba_is_mutually_independent(s, ev, 3, &r), "%s", last_error());
    cr_assert(r);
    cr_assert(proba_is_mutually_independent(s, ev, 2, &r));
    cr_assert(r);
    cr_assert_not(proba_is_mutually_independent(s, ev, 1, &r));
    tensor_release(s);
    tensor_release(a);
    tensor_release(b);
    tensor_release(c);
}

Test(proba_sets, total_probability_and_posterior)
{
    double pri[3] = {0.5, 0.3, 0.2}, lik[3] = {0.01, 0.02, 0.05};
    tensor_t *p = vec(pri, 3);
    tensor_t *l = vec(lik, 3);
    tensor_t *post = proba_bayes_partition(p, l);

    cr_assert_float_eq(proba_total(p, l), 0.021, 1e-15);
    cr_assert_not_null(post, "%s", last_error());
    cr_assert_float_eq(DATA(post)[0], 0.005 / 0.021, 1e-12);
    cr_assert_float_eq(DATA(post)[2], 0.010 / 0.021, 1e-12);
    tensor_release(post);
    tensor_release(p);
    tensor_release(l);
}

Test(proba_sets, total_probability_errors)
{
    double bad[2] = {0.5, 0.2}, ok[2] = {0.5, 0.5}, three[3] = {0.1, 0.2, 0.3};
    tensor_t *b = vec(bad, 2);
    tensor_t *o = vec(ok, 2);
    tensor_t *t = vec(three, 3);

    cr_assert(isnan(proba_total(b, o)));
    cr_assert_not_null(strstr(last_error(), "sum to 1"));
    cr_assert(isnan(proba_total(o, t)));
    cr_assert_not_null(strstr(last_error(), "same size"));
    cr_assert_null(proba_bayes_partition(b, o));
    tensor_release(b);
    tensor_release(o);
    tensor_release(t);
}

Test(proba_sets, buffon)
{
    cr_assert_float_eq(proba_buffon(0.5, 1.0), 0.3183098861837907, 1e-15);
    cr_assert_float_eq(proba_buffon(2.0, 1.0), 0.5039150872249121, 1e-12);
    cr_assert_float_eq(proba_buffon(1.0, 1.0), 2.0 / 3.14159265358979323846, 1e-15);
    cr_assert(isnan(proba_buffon(0.0, 1.0)));
    cr_assert(isnan(proba_buffon(1.0, -1.0)));
}

Test(proba_combinatorics, factorial_arrangement_combination)
{
    cr_assert_float_eq(proba_factorial(0), 1.0, 0);
    cr_assert_float_eq(proba_factorial(10), 3628800.0, 0);
    cr_assert(isinf(proba_factorial(171)));
    cr_assert(isnan(proba_factorial(-1)));
    cr_assert_float_eq(proba_arrangement(10, 3), 720.0, 0);
    cr_assert_float_eq(proba_arrangement(5, 0), 1.0, 0);
    cr_assert_float_eq(proba_combination(10, 3), 120.0, 0);
    cr_assert_float_eq(proba_combination(52, 5), 2598960.0, 0);
    cr_assert_float_eq(proba_combination(7, 7), 1.0, 0);
    cr_assert(isnan(proba_combination(3, 5)));
    cr_assert_not_null(strstr(last_error(), "must not exceed n"));
    cr_assert(isnan(proba_arrangement(-1, 0)));
}

Test(proba_combinatorics, repeats_and_circular)
{
    double counts[3] = {2, 1, 1}, bad[2] = {1.5, 2}, zeros[2] = {0, 0};
    tensor_t *c = vec(counts, 3);
    tensor_t *b = vec(bad, 2);
    tensor_t *z = vec(zeros, 2);

    cr_assert_float_eq(proba_arrangement_repeat(3, 4), 81.0, 0);
    cr_assert_float_eq(proba_permutation_circular(5), 24.0, 0);
    cr_assert(isnan(proba_permutation_circular(0)));
    cr_assert_float_eq(proba_permutation_repeat(c), 12.0, 0);
    cr_assert(isnan(proba_permutation_repeat(b)));
    cr_assert_float_eq(proba_permutation_repeat(z), 1.0, 0);
    cr_assert_float_eq(proba_combination_repeat(3, 2), 6.0, 0);
    cr_assert_float_eq(proba_combination_repeat(0, 0), 1.0, 0);
    cr_assert_float_eq(proba_combination_repeat(0, 2), 0.0, 0);
    cr_assert(isnan(proba_combination_repeat(-1, 2)));
    tensor_release(c);
    tensor_release(b);
    tensor_release(z);
}

Test(proba_combinatorics, pascal_triangle)
{
    tensor_t *t = proba_pascal_triangle(5);

    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(tensor_numel(t), 36);
    cr_assert_float_eq(DATA(t)[5 * 6 + 2], 10.0, 0);
    cr_assert_float_eq(DATA(t)[4 * 6 + 0], 1.0, 0);
    cr_assert_float_eq(DATA(t)[1 * 6 + 3], 0.0, 0);
    for (size_t i = 0; i <= 5; i++){
        double sum = 0;
        for (size_t j = 0; j <= 5; j++)
            sum += DATA(t)[i * 6 + j];
        cr_assert_float_eq(sum, (double)(1u << i), 0);
    }
    tensor_release(t);
    cr_assert_null(proba_pascal_triangle(100000));
}

Test(proba_discrete, expectation_variance_cdf_moment)
{
    double v[3] = {0, 1, 2}, p[3] = {0.25, 0.5, 0.25};
    tensor_t *x = vec(v, 3);
    tensor_t *q = vec(p, 3);

    cr_assert_float_eq(proba_expectation(x, q), 1.0, 1e-15);
    cr_assert_float_eq(proba_variance(x, q), 0.5, 1e-15);
    cr_assert_float_eq(proba_cdf(x, q, 1.0), 0.75, 1e-15);
    cr_assert_float_eq(proba_cdf(x, q, -1.0), 0.0, 1e-15);
    cr_assert_float_eq(proba_cdf(x, q, 5.0), 1.0, 1e-15);
    cr_assert_float_eq(proba_moment(x, q, 2, 0.0), 1.5, 1e-15);
    cr_assert_float_eq(proba_moment(x, q, 2, 1.0), 0.5, 1e-15);
    cr_assert_float_eq(proba_moment(x, q, 0, 0.0), 1.0, 1e-15);
    cr_assert(isnan(proba_moment(x, q, -1, 0.0)));
    tensor_release(x);
    tensor_release(q);
}

Test(proba_discrete, errors)
{
    double v[3] = {0, 1, 2}, p[2] = {0.5, 0.5}, neg[3] = {-0.5, 1, 0.5};
    tensor_t *x = vec(v, 3);
    tensor_t *q = vec(p, 2);
    tensor_t *n = vec(neg, 3);

    cr_assert(isnan(proba_expectation(x, q)));
    cr_assert_not_null(strstr(last_error(), "same size"));
    cr_assert(isnan(proba_variance(x, n)));
    cr_assert_not_null(strstr(last_error(), "must be in [0, 1]"));
    cr_assert(isnan(proba_cdf(NULL, q, 0)));
    tensor_release(x);
    tensor_release(q);
    tensor_release(n);
}

Test(proba_fit, binomial_poisson_normal)
{
    double v[5] = {0, 1, 2, 3, 4}, c[5] = {10, 30, 35, 20, 5};
    double edges[5] = {0, 10, 20, 30, 40}, cn[4] = {5, 20, 50, 25};
    double ref_b[5] = {9.150625000000003, 29.947500000000023, 36.75375000000002,
                       20.047500000000003, 4.100625};
    double ref_p[5] = {16.529888822158654, 29.753799879885577, 26.77841989189702,
                       16.067051935138213, 7.230173370812193};
    double ref_n[4] = {3.4610363543933667, 25.222654877542627, 46.48552254851225,
                       22.010653039090265};
    tensor_t *x = vec(v, 5), *k = vec(c, 5), *e = vec(edges, 5), *g = vec(cn, 4);
    tensor_t *exp = NULL;
    double p, lambda, mu, sigma;

    cr_assert(proba_fit_binomial(x, k, 4, &p, &exp), "%s", last_error());
    cr_assert_float_eq(p, 0.45, 1e-15);
    for (int i = 0; i < 5; i++)
        cr_assert_float_eq(DATA(exp)[i], ref_b[i], 1e-10);
    tensor_release(exp);
    cr_assert(proba_fit_poisson(x, k, &lambda, &exp), "%s", last_error());
    cr_assert_float_eq(lambda, 1.8, 1e-15);
    for (int i = 0; i < 5; i++)
        cr_assert_float_eq(DATA(exp)[i], ref_p[i], 1e-10);
    tensor_release(exp);
    cr_assert(proba_fit_normal(e, g, &mu, &sigma, &exp), "%s", last_error());
    cr_assert_float_eq(mu, 24.5, 1e-12);
    cr_assert_float_eq(sigma, 8.04673846971554, 1e-10);
    for (int i = 0; i < 4; i++)
        cr_assert_float_eq(DATA(exp)[i], ref_n[i], 1e-8);
    tensor_release(exp);
    cr_assert(proba_fit_poisson(x, k, &lambda, NULL));
    tensor_release(x);
    tensor_release(k);
    tensor_release(e);
    tensor_release(g);
}

Test(proba_fit, errors)
{
    double v[3] = {0, 1, 2}, c[2] = {1, 1}, neg[3] = {1, -1, 2}, big[3] = {0, 5, 9};
    double ed[3] = {0, 5, 3}, cn[2] = {1, 1}, zero[3] = {0, 0, 0}, one[3] = {1, 1, 1};
    tensor_t *x = vec(v, 3), *k = vec(c, 2), *n = vec(neg, 3), *b = vec(big, 3);
    tensor_t *e = vec(ed, 3), *g = vec(cn, 2), *z = vec(zero, 3), *o = vec(one, 3);
    double p, s;

    cr_assert_not(proba_fit_binomial(x, k, 4, &p, NULL));
    cr_assert_not_null(strstr(last_error(), "same size"));
    cr_assert_not(proba_fit_poisson(x, n, &p, NULL));
    cr_assert_not_null(strstr(last_error(), "must not be negative"));
    cr_assert_not(proba_fit_poisson(x, z, &p, NULL));
    cr_assert_not_null(strstr(last_error(), "all be zero"));
    cr_assert_not(proba_fit_binomial(b, o, 4, &p, NULL));
    cr_assert_not_null(strstr(last_error(), "exceed n"));
    cr_assert_not(proba_fit_binomial(x, o, 0, &p, NULL));
    cr_assert_not(proba_fit_binomial(x, o, 4, NULL, NULL));
    cr_assert_not(proba_fit_normal(e, g, &p, &s, NULL));
    cr_assert_not_null(strstr(last_error(), "must increase"));
    cr_assert_not(proba_fit_normal(x, o, &p, &s, NULL));
    cr_assert_not_null(strstr(last_error(), "one more edge"));
    tensor_release(x); tensor_release(k); tensor_release(n); tensor_release(b);
    tensor_release(e); tensor_release(g); tensor_release(z); tensor_release(o);
}
