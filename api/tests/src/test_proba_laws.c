/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** proba unit tests: laws and special functions
*/
#include "main.h"
#include "../../src/proba/include/proto.h"
#include <criterion/criterion.h>
#include <math.h>
#include <string.h>

/* reference values: scipy 1.11.4 */

Test(proba_special, incomplete_gamma_and_beta)
{
    cr_assert_float_eq(proba_gamma_inc(2.5, 1.7), 0.36143007689620493, 1e-13);
    cr_assert_float_eq(proba_beta_inc(2.5, 1.5, 0.3), 0.0889437231706656, 1e-13);
    cr_assert_float_eq(proba_gamma_inc(1.0, 0.0), 0.0, 0);
    cr_assert_float_eq(proba_beta_inc(2.0, 3.0, 1.0), 1.0, 0);
    cr_assert(isnan(proba_gamma_inc(-1.0, 1.0)));
    cr_assert(isnan(proba_beta_inc(1.0, 1.0, 1.5)));
}

Test(proba_laws, discrete_pmf_and_cdf)
{
    cr_assert_float_eq(proba_bernoulli_pmf(0.3, 1), 0.3, 1e-15);
    cr_assert_float_eq(proba_bernoulli_pmf(0.3, 0), 0.7, 1e-15);
    cr_assert_float_eq(proba_bernoulli_pmf(0.3, 2), 0.0, 0);
    cr_assert_float_eq(proba_binomial_pmf(0.3, 10, 3), 0.26682793199999977, 1e-13);
    cr_assert_float_eq(proba_binomial_pmf(0.3, 10, 11), 0.0, 0);
    cr_assert_float_eq(proba_binomial_pmf(1.0, 4, 4), 1.0, 0);
    cr_assert_float_eq(proba_binomial_pmf(0.0, 4, 0), 1.0, 0);
    cr_assert_float_eq(proba_binomial_cdf(0.3, 10, 3), 0.6496107184000002, 1e-13);
    cr_assert_float_eq(proba_binomial_cdf(0.5, 100, 40), 0.028443966820490392, 1e-12);
    cr_assert_float_eq(proba_binomial_cdf(0.5, 10, -1), 0.0, 0);
    cr_assert_float_eq(proba_binomial_cdf(0.5, 10, 10), 1.0, 0);
    cr_assert_float_eq(proba_poisson_pmf(2.5, 4), 0.13360188578108528, 1e-13);
    cr_assert_float_eq(proba_poisson_cdf(2.5, 4), 0.8911780189141513, 1e-13);
    cr_assert_float_eq(proba_poisson_cdf(25.0, 30), 0.8633088691526637, 1e-12);
    cr_assert_float_eq(proba_poisson_pmf(0.0, 0), 1.0, 0);
}

Test(proba_laws, cdf_is_the_sum_of_the_pmf)
{
    double sb = 0.0, sp = 0.0, sh = 0.0;

    for (int k = 0; k <= 7; k++){
        sb += proba_binomial_pmf(0.37, 12, k);
        sp += proba_poisson_pmf(4.2, k);
        sh += proba_hypergeometric_pmf(30, 12, 9, k);
    }
    cr_assert_float_eq(sb, proba_binomial_cdf(0.37, 12, 7), 1e-12);
    cr_assert_float_eq(sp, proba_poisson_cdf(4.2, 7), 1e-12);
    cr_assert_float_eq(sh, proba_hypergeometric_cdf(30, 12, 9, 7), 1e-12);
}

Test(proba_laws, hypergeometric)
{
    cr_assert_float_eq(proba_hypergeometric_pmf(20, 7, 5, 2), 0.38738390092879255, 1e-13);
    cr_assert_float_eq(proba_hypergeometric_cdf(20, 7, 5, 2), 0.7932146542827657, 1e-13);
    cr_assert_float_eq(proba_hypergeometric_pmf(20, 7, 5, 6), 0.0, 0);
    cr_assert_float_eq(proba_hypergeometric_cdf(20, 7, 5, 100), 1.0, 1e-12);
    cr_assert(isnan(proba_hypergeometric_pmf(5, 7, 2, 1)));
    cr_assert_not_null(strstr(last_error(), "proba_hypergeometric_pmf"));
    cr_assert(isnan(proba_hypergeometric_cdf(5, 2, 9, 1)));
}

Test(proba_laws, discrete_errors)
{
    cr_assert(isnan(proba_bernoulli_pmf(1.5, 1)));
    cr_assert_not_null(strstr(last_error(), "p must be in [0, 1]"));
    cr_assert(isnan(proba_binomial_pmf(0.5, -1, 0)));
    cr_assert(isnan(proba_binomial_cdf(NAN, 5, 1)));
    cr_assert(isnan(proba_binomial_cdf(0.5, -2, 1)));
    cr_assert(isnan(proba_poisson_pmf(-1.0, 1)));
    cr_assert_not_null(strstr(last_error(), "lambda"));
    cr_assert(isnan(proba_poisson_cdf(INFINITY, 1)));
}

Test(proba_laws, uniform_cauchy_chebyshev)
{
    cr_assert_float_eq(proba_uniform_pdf(1.0, 0.0, 4.0), 0.25, 1e-15);
    cr_assert_float_eq(proba_uniform_pdf(5.0, 0.0, 4.0), 0.0, 0);
    cr_assert_float_eq(proba_uniform_cdf(1.0, 0.0, 4.0), 0.25, 1e-15);
    cr_assert_float_eq(proba_uniform_cdf(-1.0, 0.0, 4.0), 0.0, 0);
    cr_assert_float_eq(proba_uniform_cdf(9.0, 0.0, 4.0), 1.0, 0);
    cr_assert(isnan(proba_uniform_pdf(0.0, 2.0, 2.0)));
    cr_assert(isnan(proba_uniform_cdf(0.0, 3.0, 2.0)));
    cr_assert_float_eq(proba_cauchy_pdf(1.2, 0.3, 2.0), 0.13235338302860322, 1e-13);
    cr_assert_float_eq(proba_cauchy_cdf(1.2, 0.3, 2.0), 0.6345985850997453, 1e-13);
    cr_assert(isnan(proba_cauchy_pdf(0.0, 0.0, 0.0)));
    cr_assert(isnan(proba_cauchy_cdf(0.0, 0.0, -1.0)));
    cr_assert_float_eq(proba_chebyshev_bound(1.0, 2.0), 0.25, 1e-15);
    cr_assert_float_eq(proba_chebyshev_bound(3.0, 1.0), 1.0, 0);
    cr_assert(isnan(proba_chebyshev_bound(1.0, 0.0)));
    cr_assert(isnan(proba_chebyshev_bound(-1.0, 1.0)));
}

Test(proba_laws, normal)
{
    cr_assert_float_eq(proba_normal_pdf(1.3, 0.5, 2.0), 0.18413507015166167, 1e-13);
    cr_assert_float_eq(proba_normal_cdf(1.3, 0.5, 2.0), 0.6554217416103242, 1e-13);
    cr_assert_float_eq(proba_normal_ppf(0.975, 0.5, 2.0), 4.419927969080108, 1e-9);
    cr_assert_float_eq(proba_normal_ppf(0.001, 0.0, 1.0), -3.090232306167813, 1e-9);
    cr_assert_float_eq(proba_normal_ppf(0.9, 0.0, 1.0), 1.2815515655446004, 1e-9);
    cr_assert_float_eq(proba_normal_ppf(0.5, 7.0, 3.0), 7.0, 0);
    cr_assert(proba_normal_ppf(0.0, 0.0, 1.0) == -INFINITY);
    cr_assert(proba_normal_ppf(1.0, 0.0, 1.0) == INFINITY);
    cr_assert(isnan(proba_normal_ppf(1.5, 0.0, 1.0)));
    cr_assert(isnan(proba_normal_ppf(0.5, 0.0, 0.0)));
    cr_assert(isnan(proba_normal_pdf(0.0, 0.0, -1.0)));
    cr_assert(isnan(proba_normal_cdf(0.0, 0.0, 0.0)));
    cr_assert_not_null(strstr(last_error(), "sigma"));
}

Test(proba_laws, ppf_inverts_cdf)
{
    for (double x = -3.0; x <= 3.0; x += 0.75){
        cr_assert_float_eq(proba_normal_ppf(proba_normal_cdf(x, 1.0, 2.0), 1.0, 2.0), x, 1e-8);
        cr_assert_float_eq(proba_student_ppf(proba_student_cdf(x, 6.0), 6.0), x, 1e-8);
    }
    for (double x = 0.5; x <= 20.0; x += 3.5)
        cr_assert_float_eq(proba_chi2_ppf(proba_chi2_cdf(x, 5.0), 5.0), x, 1e-7);
}

Test(proba_laws, student)
{
    cr_assert_float_eq(proba_student_pdf(0.7, 5.0), 0.2867654575766979, 1e-13);
    cr_assert_float_eq(proba_student_cdf(0.7, 5.0), 0.7424255258425918, 1e-13);
    cr_assert_float_eq(proba_student_cdf(-2.3, 12.0), 0.020098786856730274, 1e-13);
    cr_assert_float_eq(proba_student_ppf(0.975, 10.0), 2.2281388519649385, 1e-9);
    cr_assert_float_eq(proba_student_ppf(0.1, 3.0), -1.63774435369621, 1e-9);
    cr_assert_float_eq(proba_student_ppf(0.5, 3.0), 0.0, 0);
    cr_assert_float_eq(proba_student_cdf(-INFINITY, 3.0), 0.0, 0);
    cr_assert_float_eq(proba_student_cdf(INFINITY, 3.0), 1.0, 0);
    cr_assert(proba_student_ppf(1.0, 3.0) == INFINITY);
    cr_assert(isnan(proba_student_pdf(0.0, 0.0)));
    cr_assert(isnan(proba_student_cdf(0.0, -2.0)));
    cr_assert(isnan(proba_student_ppf(2.0, 3.0)));
    cr_assert_not_null(strstr(last_error(), "proba_student_ppf"));
    cr_assert(isnan(proba_student_ppf(0.5, 0.0)));
}

Test(proba_laws, chi2)
{
    cr_assert_float_eq(proba_chi2_pdf(3.2, 4.0), 0.16151721439572433, 1e-13);
    cr_assert_float_eq(proba_chi2_cdf(3.2, 4.0), 0.47506905321389586, 1e-13);
    cr_assert_float_eq(proba_chi2_cdf(20.0, 7.5), 0.9923423259327011, 1e-12);
    cr_assert_float_eq(proba_chi2_ppf(0.95, 5.0), 11.070497693516351, 1e-8);
    cr_assert_float_eq(proba_chi2_ppf(0.05, 12.0), 5.226029488392639, 1e-8);
    cr_assert_float_eq(proba_chi2_pdf(-1.0, 3.0), 0.0, 0);
    cr_assert_float_eq(proba_chi2_pdf(0.0, 2.0), 0.5, 0);
    cr_assert(isinf(proba_chi2_pdf(0.0, 1.0)));
    cr_assert_float_eq(proba_chi2_ppf(0.0, 3.0), 0.0, 0);
    cr_assert(proba_chi2_ppf(1.0, 3.0) == INFINITY);
    cr_assert(isnan(proba_chi2_ppf(-0.1, 3.0)));
    cr_assert(isnan(proba_chi2_ppf(0.5, 0.0)));
    cr_assert(isnan(proba_chi2_pdf(1.0, -1.0)));
    cr_assert(isnan(proba_chi2_cdf(1.0, 0.0)));
}
