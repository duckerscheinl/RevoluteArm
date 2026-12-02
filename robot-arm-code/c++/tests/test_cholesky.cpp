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

#ifdef NDEBUG
#error "Tests rely on assert(); build without NDEBUG (e.g. a Debug build)."
#endif

#include <cassert>     // note: an index like A[i, j] inside assert() needs extra parentheses,
                        // assert((A[i, j] > 0)), because the macro splits its argument at commas
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <random>
#include "linalg/matrix.hpp"
#include "linalg/decomposition/cholesky.hpp"    // adjust to where cb_inplace lives
using namespace linalg;

// The rounding error grows roughly with N times the machine epsilon; 100 N eps leaves margin.
template<typename T, std::size_t N>
constexpr T tolerance() { return T(100) * T(N) * std::numeric_limits<T>::epsilon(); }

// Extracts L from the lower triangle (upper triangle set to zero), checks its diagonal
// and returns ||L L^T - A||_1 / ||A||_1.
template<typename T, std::size_t N>
T reconstruction_error(const Matrix<T, N, N>& A_orig, const Matrix<T, N, N>& result)
{
    Matrix<T, N, N> L{}, Lt{};
    for (std::size_t i = 0; i < N; ++i) {
        assert((result[i, i] > T(0)));                // Cholesky factor has a positive diagonal
        for (std::size_t j = 0; j <= i; ++j) {
            L[i, j] = result[i, j];
            Lt[j, i] = result[i, j];
        }
    }
    return norm_1(L * Lt - A_orig) / norm_1(A_orig);
}

// Runs cb_inplace on a copy of an SPD matrix; it must succeed with a small residual.
template<typename T, std::size_t N>
void check_spd(const Matrix<T, N, N>& A_orig, T tol)
{
    Matrix<T, N, N> A = A_orig;
    bool ok = cb_inplace(A);
    if (!ok) {
        std::printf("N = %zu: cb_inplace returned false for an SPD matrix\n", N);
        std::fflush(stdout);
        assert(false);
    }
    T err = reconstruction_error(A_orig, A);
    if (!(err <= tol)) {
        std::printf("N = %zu: relative residual %g exceeds %g\n", N, double(err), double(tol));
        std::fflush(stdout);
        assert(false);
    }
}

// Runs cb_inplace on a copy of a matrix that is not positive definite; it must return false.
template<typename T, std::size_t N>
void check_not_pd(const Matrix<T, N, N>& A_orig, const char* what)
{
    Matrix<T, N, N> A = A_orig;
    if (cb_inplace(A)) {
        std::printf("N = %zu: cb_inplace returned true for a matrix that is not PD (%s)\n", N, what);
        std::fflush(stdout);
        assert(false);
    }
}

// Runs cb_solve_inplace on copies of an SPD matrix and a right-hand side; it must succeed,
// and the computed x must satisfy A x = b up to rounding. The backward error
// ||A x - b|| / (||A|| ||x|| + ||b||) is small for a stable solver, whatever the conditioning.
template<typename T, std::size_t N>
void check_solve_spd(const Matrix<T, N, N>& A_orig, const Vector<T, N>& b_orig, T tol)
{
    Matrix<T, N, N> A = A_orig;       // overwritten with L
    Vector<T, N> x = b_orig;          // overwritten with the solution
    if (!cb_solve_inplace(A, x)) {
        std::printf("N = %zu: cb_solve_inplace returned false for an SPD matrix\n", N);
        std::fflush(stdout);
        assert(false);
    }
    T residual = norm_1(A_orig * x - b_orig);
    T scale = norm_1(A_orig) * norm_1(x) + norm_1(b_orig);
    // b = 0 gives x = 0 and scale = 0; then the residual itself must be exactly zero
    T err = (scale > T(0)) ? residual / scale : residual;
    if (!(err <= tol)) {
        std::printf("N = %zu: backward error %g exceeds %g\n", N, double(err), double(tol));
        std::fflush(stdout);
        assert(false);
    }
}

// cb_solve_inplace on a matrix that is not PD: must return false and leave b unchanged.
template<typename T, std::size_t N>
void check_solve_not_pd(const Matrix<T, N, N>& A_orig, const Vector<T, N>& b_orig)
{
    Matrix<T, N, N> A = A_orig;
    Vector<T, N> b = b_orig;
    if (cb_solve_inplace(A, b)) {
        std::printf("N = %zu: cb_solve_inplace returned true for a matrix that is not PD\n", N);
        std::fflush(stdout);
        assert(false);
    }
    for (std::size_t i = 0; i < N; ++i)
        assert((b[i] == b_orig[i]));
}

// A = B^T B + N * 1 is SPD: B^T B is positive semidefinite, and the shift makes every
// eigenvalue at least N, so the matrix is also well conditioned.
template<typename T, std::size_t N>
Matrix<T, N, N> random_spd(std::mt19937& rng)
{
    std::uniform_real_distribution<T> dist(-1, 1);
    Matrix<T, N, N> B;
    for (auto& el : B) el = dist(rng);
    Matrix<T, N, N> Bt;
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < N; ++j)
            Bt[i, j] = B[j, i];
    Matrix<T, N, N> A = Bt * B;
    for (std::size_t i = 0; i < N; ++i)
        A[i, i] += T(N);
    return A;
}

template<typename T, std::size_t N>
void test_random_spd(std::mt19937& rng, int trials)
{
    for (int t = 0; t < trials; ++t)
        check_spd(random_spd<T, N>(rng), tolerance<T, N>());
    std::printf("  random SPD %zux%zu (%s): %d trials passed\n",
                N, N, sizeof(T) == 4 ? "float" : "double", trials);
}

// Random symmetric matrices with one negative diagonal entry: e_k^T A e_k < 0, so A is
// certainly not positive definite. The position k varies, so the failure has to be detected
// in different steps of the algorithm.
template<typename T, std::size_t N>
void test_random_not_pd(std::mt19937& rng, int trials)
{
    std::uniform_int_distribution<std::size_t> pos(0, N - 1);
    for (int t = 0; t < trials; ++t) {
        Matrix<T, N, N> A = random_spd<T, N>(rng);
        std::size_t k = pos(rng);
        A[k, k] = -A[k, k];
        check_not_pd(A, "negative diagonal entry");
    }
    std::printf("  random not-PD %zux%zu: %d trials passed\n", N, N, trials);
}

template<typename T, std::size_t N>
void test_random_solve(std::mt19937& rng, int trials)
{
    std::uniform_real_distribution<T> dist(-1, 1);
    std::uniform_int_distribution<std::size_t> pos(0, N - 1);
    for (int t = 0; t < trials; ++t) {
        Vector<T, N> b;
        for (auto& el : b) el = dist(rng);
        Matrix<T, N, N> A = random_spd<T, N>(rng);
        check_solve_spd(A, b, tolerance<T, N>());
        std::size_t k = pos(rng);
        A[k, k] = -A[k, k];                                  // now certainly not PD
        check_solve_not_pd(A, b);
    }
    std::printf("  random solve %zux%zu (%s): %d trials passed\n",
                N, N, sizeof(T) == 4 ? "float" : "double", trials);
}

// The lower triangle holds a valid SPD matrix, the upper triangle only NaN.
// If cb_inplace reads only the lower triangle, as the Banachiewicz loop does, it must succeed.
template<typename T, std::size_t N>
void test_reads_only_lower(std::mt19937& rng)
{
    Matrix<T, N, N> A_orig = random_spd<T, N>(rng);
    Matrix<T, N, N> A = A_orig;
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = i + 1; j < N; ++j)
            A[i, j] = std::numeric_limits<T>::quiet_NaN();
    assert(cb_inplace(A));
    T err = reconstruction_error(A_orig, A);                 // reads only the lower triangle
    assert((err <= tolerance<T, N>()));
    std::printf("  upper triangle is not read (%zux%zu)\n", N, N);
}

void test_special()
{
    // Hand-computed example with an exact integer factor:
    //   A = [  4  12 -16 ]      L = [  2  0  0 ]
    //       [ 12  37 -43 ]          [  6  1  0 ]
    //       [-16 -43  98 ]          [ -8  5  3 ]
    Matrix<double, 3, 3> A{{{{4.0, 12.0, -16.0}, {12.0, 37.0, -43.0}, {-16.0, -43.0, 98.0}}}};
    Matrix<double, 3, 3> L_expected{{{{2.0, 0.0, 0.0}, {6.0, 1.0, 0.0}, {-8.0, 5.0, 3.0}}}};
    assert(cb_inplace(A));
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j <= i; ++j)
            assert((A[i, j] == L_expected[i, j]));

    // Identity: L = 1
    Matrix<double, 4, 4> I = identity<double, 4>();
    assert(cb_inplace(I));
    for (std::size_t i = 0; i < 4; ++i)
        for (std::size_t j = 0; j <= i; ++j)
            assert((I[i, j] == (i == j ? 1.0 : 0.0)));

    // 1x1: L = sqrt(a)
    Matrix<double, 1, 1> one{{{{9.0}}}};
    assert((cb_inplace(one) && one[0, 0] == 3.0));

    // Not positive definite
    Matrix<double, 2, 2> indefinite{{{{1.0, 2.0}, {2.0, 1.0}}}};   // eigenvalues 3, -1; diagonal positive
    check_not_pd(indefinite, "indefinite, positive diagonal");
    Matrix<double, 2, 2> semidef{{{{1.0, 1.0}, {1.0, 1.0}}}};      // eigenvalues 2, 0: radicand exactly 0
    check_not_pd(semidef, "positive semidefinite, singular");
    Matrix<double, 3, 3> zero{};
    check_not_pd(zero, "zero matrix");
    Matrix<double, 1, 1> neg{{{{-1.0}}}};
    check_not_pd(neg, "negative 1x1");
    Matrix<double, 1, 1> nan{{{{std::numeric_limits<double>::quiet_NaN()}}}};
    check_not_pd(nan, "NaN");                                       // !(NaN > 0) must reject it

    // Solve with a known solution: x = (1, 2, 3) for the hand-computed example.
    // b = A (1, 2, 3)^T; every intermediate value is an integer, so the result is exact.
    Matrix<double, 3, 3> A2{{{{4.0, 12.0, -16.0}, {12.0, 37.0, -43.0}, {-16.0, -43.0, 98.0}}}};
    Vector<double, 3> b{{{{-20.0}, {-43.0}, {192.0}}}};
    assert(cb_solve_inplace(A2, b));
    assert((b[0] == 1.0 && b[1] == 2.0 && b[2] == 3.0));

    // Solve with a matrix that is not PD
    Vector<double, 2> b2{{{{1.0}, {1.0}}}};
    check_solve_not_pd(indefinite, b2);

    std::printf("  special cases passed\n");
}

int main()
{
    std::mt19937 rng(42);
    test_special();
    test_random_spd<double, 1>(rng, 100);
    test_random_spd<double, 2>(rng, 100);
    test_random_spd<double, 3>(rng, 100);
    test_random_spd<double, 6>(rng, 1000);
    test_random_spd<float, 6>(rng, 1000);
    test_random_spd<double, 16>(rng, 100);
    test_random_not_pd<double, 6>(rng, 1000);
    test_random_not_pd<float, 6>(rng, 1000);
    test_reads_only_lower<double, 6>(rng);
    test_random_solve<double, 1>(rng, 100);
    test_random_solve<double, 3>(rng, 100);
    test_random_solve<double, 6>(rng, 1000);
    test_random_solve<float, 6>(rng, 1000);
    test_random_solve<double, 16>(rng, 100);
    std::printf("All Cholesky tests passed.\n");
    return 0;
}