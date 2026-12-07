// Tests for
//   bool cb_inplace(Matrix<T,N,N>& A)
//   bool cb_solve_inplace(Matrix<T,N,N>& A, Vector<T,N>& b)
//
// Convention: A is symmetric positive definite (SPD). After a successful call, the lower
// triangle of A including the diagonal holds L with A = L L^T and L[i,i] > 0. The strictly
// upper triangle is neither read nor relied upon (whatever it contains afterwards is ignored).
// cb_inplace returns false if A is not positive definite (a radicand <= 0 occurs).
// After a successful cb_solve_inplace, b holds the solution x of A x = b; on failure b is
// left unchanged (A may be partly overwritten either way).
//
// Checks:
//   - SPD matrices: must succeed, positive diagonal, relative residual ||L L^T - A||_1 / ||A||_1
//   - a hand-computed example with an exact integer factor
//   - only the lower triangle of the input is read (the upper one is filled with NaN)
//   - matrices that are not positive definite must return false
//   - solve: backward error ||A x - b||_1 / (||A||_1 ||x||_1 + ||b||_1), a known exact
//     solution, and failure (with b unchanged) for matrices that are not PD
// Every random sample has its own generator (seed, index), so failures can be rerun alone.

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include "linalg/matrix.hpp"
#include "linalg/norms.hpp"
#include "linalg/decomposition/cholesky.hpp"    // adjust to where cb_inplace lives
#include "test_support/check.hpp"
#include "test_support/numeric.hpp"
#include "test_support/random.hpp"
using namespace linalg;

constexpr std::uint64_t seed = 42;

// L from the lower triangle of the result (upper triangle zero)
template<typename T, std::size_t N>
Matrix<T, N, N> lower_part(const Matrix<T, N, N>& result)
{
    Matrix<T, N, N> L{};
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j <= i; ++j) L[i, j] = result[i, j];
    return L;
}

// cb_inplace on a copy of an SPD matrix: must succeed with a positive diagonal and a small residual
template<typename T, std::size_t N>
void check_spd(test::Checker& c, const Matrix<T, N, N>& A_orig, const Matrix<T, N, N>& input, T tol,
               const std::string& id)
{
    Matrix<T, N, N> A = input;
    if (!c.check(cb_inplace(A), [&] { return id + ": cb_inplace returned false for an SPD matrix"; })) return;
    const auto L = lower_part(A);
    bool positive = true;
    for (std::size_t i = 0; i < N; ++i) positive = positive && L[i, i] > T(0);
    c.check(positive, [&] { return id + ": L has a non-positive diagonal entry"; });
    const T err = test::relative_difference(L * transpose(L), A_orig);
    c.track("max relative residual", double(err));
    c.check(err <= tol, [&] { return test::format("%s: relative residual %g > %g", id.c_str(), double(err), double(tol)); });
}

template<typename T, std::size_t N>
void check_spd(test::Checker& c, const Matrix<T, N, N>& A, T tol, const std::string& id)
{
    check_spd(c, A, A, tol, id);
}

// cb_inplace on a copy of a matrix that is not PD: must return false
template<typename T, std::size_t N>
void check_not_pd(test::Checker& c, const Matrix<T, N, N>& A_orig, const std::string& id)
{
    Matrix<T, N, N> A = A_orig;
    c.check(!cb_inplace(A), [&] { return id + ": cb_inplace returned true for a matrix that is not PD"; });
}

// cb_solve_inplace on an SPD matrix: must succeed with a small backward error
template<typename T, std::size_t N>
void check_solve_spd(test::Checker& c, const Matrix<T, N, N>& A_orig, const Vector<T, N>& b, T tol,
                     const std::string& id)
{
    Matrix<T, N, N> A = A_orig;
    Vector<T, N> x = b;
    if (!c.check(cb_solve_inplace(A, x), [&] { return id + ": cb_solve_inplace returned false for an SPD matrix"; }))
        return;
    const T err = test::backward_error(A_orig, x, b);
    c.track("max backward error", double(err));
    c.check(err <= tol, [&] { return test::format("%s: backward error %g > %g", id.c_str(), double(err), double(tol)); });
}

// cb_solve_inplace on a matrix that is not PD: must return false and leave b unchanged
template<typename T, std::size_t N>
void check_solve_not_pd(test::Checker& c, const Matrix<T, N, N>& A_orig, const Vector<T, N>& b, const std::string& id)
{
    Matrix<T, N, N> A = A_orig;
    Vector<T, N> x = b;
    c.check(!cb_solve_inplace(A, x), [&] { return id + ": cb_solve_inplace returned true for a matrix that is not PD"; });
    bool unchanged = true;
    for (std::size_t i = 0; i < N; ++i) unchanged = unchanged && x[i] == b[i];
    c.check(unchanged, [&] { return id + ": b was modified although the solve failed"; });
}

// Random SPD matrices; each is also checked with one diagonal entry negated (e_k^T A e_k < 0,
// so certainly not PD, at a varying position k), and with NaN in the upper triangle (which
// must not be read).
template<typename T, std::size_t N>
int test_random(int trials)
{
    test::Checker c(test::format("Cholesky random %zux%zu %s", N, N, sizeof(T) == 4 ? "float" : "double"));
    const T tol = test::tolerance<T>(N);
    for (int i = 0; i < trials; ++i) {
        test::Rng rng(seed, std::uint64_t(i));
        c.sample();
        const std::string id = test::format("sample %d", i);
        const auto A = rng.spd<T, N>();
        const auto b = rng.vector<T, N>();

        check_spd(c, A, tol, id);
        check_solve_spd(c, A, b, tol, id);

        auto upper_nan = A;
        for (std::size_t r = 0; r < N; ++r)
            for (std::size_t s = r + 1; s < N; ++s) upper_nan[r, s] = std::numeric_limits<T>::quiet_NaN();
        check_spd(c, A, upper_nan, tol, id + " (NaN in the upper triangle)");

        auto not_pd = A;
        const std::size_t k = rng.index(N);
        not_pd[k, k] = -not_pd[k, k];
        check_not_pd(c, not_pd, test::format("%s (diagonal entry %zu negated)", id.c_str(), k));
        check_solve_not_pd(c, not_pd, b, test::format("%s (diagonal entry %zu negated)", id.c_str(), k));
    }
    return c.summary();
}

int test_special()
{
    test::Checker c("Cholesky special cases");

    // Hand-computed example with an exact integer factor:
    //   A = [  4  12 -16 ]      L = [  2  0  0 ]
    //       [ 12  37 -43 ]          [  6  1  0 ]
    //       [-16 -43  98 ]          [ -8  5  3 ]
    const Matrix<double, 3, 3> A{{{{4.0, 12.0, -16.0}, {12.0, 37.0, -43.0}, {-16.0, -43.0, 98.0}}}};
    const Matrix<double, 3, 3> L_expected{{{{2.0, 0.0, 0.0}, {6.0, 1.0, 0.0}, {-8.0, 5.0, 3.0}}}};
    Matrix<double, 3, 3> F = A;
    c.check(cb_inplace(F) && test::relative_difference(lower_part(F), L_expected) == 0.0,
            "exact integer factor of the hand-computed example");

    Matrix<double, 4, 4> I = identity<double, 4>();
    c.check(cb_inplace(I) && test::relative_difference(lower_part(I), identity<double, 4>()) == 0.0,
            "identity: L = 1");

    Matrix<double, 1, 1> one{{{{9.0}}}};
    c.check(cb_inplace(one) && one[0, 0] == 3.0, "1x1: L = sqrt(a)");

    // Not positive definite
    const Matrix<double, 2, 2> indefinite{{{{1.0, 2.0}, {2.0, 1.0}}}};   // eigenvalues 3, -1; diagonal positive
    check_not_pd(c, indefinite, "indefinite, positive diagonal");
    check_not_pd(c, Matrix<double, 2, 2>{{{{1.0, 1.0}, {1.0, 1.0}}}}, "positive semidefinite, radicand exactly 0");
    check_not_pd(c, Matrix<double, 3, 3>{}, "zero matrix");
    check_not_pd(c, Matrix<double, 1, 1>{{{{-1.0}}}}, "negative 1x1");
    check_not_pd(c, Matrix<double, 1, 1>{{{{std::numeric_limits<double>::quiet_NaN()}}}}, "NaN");  // !(NaN > 0)

    // Solve with a known solution: x = (1, 2, 3); every intermediate value is an integer, so it is exact
    Matrix<double, 3, 3> A2 = A;
    Vector<double, 3> x{{-20.0, -43.0, 192.0}};                         // = A (1, 2, 3)^T
    c.check(cb_solve_inplace(A2, x) && x[0] == 1.0 && x[1] == 2.0 && x[2] == 3.0,
            [&] { return test::format("known solution (1, 2, 3): got (%g, %g, %g)", x[0], x[1], x[2]); });

    check_solve_not_pd(c, indefinite, Vector<double, 2>{{1.0, 1.0}}, "solve with an indefinite matrix");
    return c.summary();
}

int main()
{
    int failed = 0;
    failed += test_special();
    failed += test_random<double, 1>(100);
    failed += test_random<double, 2>(100);
    failed += test_random<double, 3>(100);
    failed += test_random<double, 6>(1000);
    failed += test_random<float, 6>(1000);
    failed += test_random<double, 16>(100);
    return failed == 0 ? 0 : 1;
}