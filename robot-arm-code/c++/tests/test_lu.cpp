// Tests for
//   bool lu_inplace(Matrix<T,N,N>& A, std::array<std::size_t,N>& swap_seq)
//   bool lu_solve_inplace(Matrix<T,N,N>& A, Vector<T,N>& b)
//
// Convention: after a successful lu_inplace, A holds L strictly below the diagonal (unit
// diagonal implied) and U on and above it. In step k, row k was swapped with row
// swap_seq[k] >= k. Replaying these swaps on the original matrix gives P A, and P A = L U.
// Both functions return false if they meet a zero pivot, i.e. if A is singular.
// After a successful lu_solve_inplace, b holds the solution x of A x = b.
//
// Checks:
//   - decomposition: relative residual ||P A - L U||_1 / ||A||_1 and |L[i,k]| <= 1
//   - solve: backward error ||A x - b||_1 / (||A||_1 ||x||_1 + ||b||_1)
//   - whenever false is returned, the matrix must really be singular; this is checked with
//     a reference determinant (Laplace expansion) that does not use the LU code at all.

#ifdef NDEBUG
#error "Tests rely on assert(); build without NDEBUG (e.g. a Debug build)."
#endif

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>
#include "linalg/matrix.hpp"
#include "linalg/decomposition/lu.hpp"     // adjust to where lu_inplace / lu_solve_inplace live
using namespace linalg;

// Reference determinant by Laplace expansion along the first row.
// Independent of the LU code; cost is N!, so only used for small N.
double det_reference(const std::vector<double>& M, std::size_t n)
{
    if (n == 1) return M[0];
    double det = 0.0;
    std::vector<double> minor((n - 1) * (n - 1));
    for (std::size_t c = 0; c < n; ++c) {
        std::size_t k = 0;
        for (std::size_t i = 1; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                if (j != c) minor[k++] = M[i * n + j];
        double sign = (c % 2 == 0) ? 1.0 : -1.0;
        det += sign * M[c] * det_reference(minor, n - 1);
    }
    return det;
}

template<typename T, std::size_t N>
double det_reference(const Matrix<T, N, N>& A)
{
    std::vector<double> M(N * N);
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < N; ++j)
            M[i * N + j] = static_cast<double>(A[i, j]);
    return det_reference(M, N);
}

// Fails the test if a matrix reported as singular has a nonzero determinant.
template<typename T, std::size_t N>
void assert_singular(const Matrix<T, N, N>& A_orig, const char* who)
{
    static_assert(N <= 8, "reference determinant is N!, keep N small");
    double det = det_reference(A_orig);
    if (std::abs(det) > 1e-12) {
        std::printf("N = %zu: %s returned false, but det = %g\n", N, who, det);
        std::fflush(stdout);
        assert(false);
    }
}

// Rebuilds L and U from the packed result and returns ||P A - L U||_1 / ||A||_1.
// Also checks the swap sequence and the partial-pivoting bound |L[i,k]| <= 1.
template<typename T, std::size_t N>
T reconstruction_error(const Matrix<T, N, N>& A_orig, const Matrix<T, N, N>& LU,
                       const std::array<std::size_t, N>& swap_seq)
{
    for (std::size_t k = 0; k < N; ++k)
        assert(swap_seq[k] >= k && swap_seq[k] < N);      // step k only swaps with rows k..N-1

    Matrix<T, N, N> PA = A_orig;
    for (std::size_t k = 0; k < N; ++k)
        swap_rows(PA, k, swap_seq[k]);                     // replay the swaps

    Matrix<T, N, N> L{}, U{};
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            if (i > j) {
                assert(std::abs(LU[i, j]) <= T(1));        // partial pivoting: multipliers <= 1
                L[i, j] = LU[i, j];
            } else if (i == j) {
                L[i, j] = T(1);
                U[i, j] = LU[i, j];
            } else {
                U[i, j] = LU[i, j];
            }
        }
    }
    return norm_1(PA - L * U) / norm_1(A_orig);
}

// Runs lu_inplace on a copy of A and checks the outcome. Returns the value lu_inplace returned.
template<typename T, std::size_t N>
bool check_decomposition(const Matrix<T, N, N>& A_orig, T tol)
{
    Matrix<T, N, N> A = A_orig;
    std::array<std::size_t, N> swap_seq;
    bool ok = lu_inplace(A, swap_seq);
    if (ok) {
        T err = reconstruction_error(A_orig, A, swap_seq);
        if (!(err <= tol)) {
            std::printf("N = %zu: relative residual %g exceeds %g\n", N, double(err), double(tol));
            std::fflush(stdout);
            assert(false);
        }
    } else {
        assert_singular(A_orig, "lu_inplace");
    }
    return ok;
}

// Runs lu_solve_inplace on copies of A and b and checks A x = b. Returns the value it returned.
// The backward error ||A x - b|| / (||A|| ||x|| + ||b||) is small for a stable solver,
// independently of how ill-conditioned A is (unlike the error in x itself).
template<typename T, std::size_t N>
bool check_solve(const Matrix<T, N, N>& A_orig, const Vector<T, N>& b_orig, T tol)
{
    Matrix<T, N, N> A = A_orig;       // overwritten with LU
    Vector<T, N> x = b_orig;          // overwritten with the solution
    bool ok = lu_solve_inplace(A, x);
    if (ok) {
        T residual = norm_1(A_orig * x - b_orig);
        T scale = norm_1(A_orig) * norm_1(x) + norm_1(b_orig);
        // b = 0 gives x = 0 and scale = 0; then the residual itself must be exactly zero
        T err = (scale > T(0)) ? residual / scale : residual;
        if (!(err <= tol)) {
            std::printf("N = %zu: backward error %g exceeds %g\n", N, double(err), double(tol));
            std::fflush(stdout);
            assert(false);
        }
    } else {
        assert_singular(A_orig, "lu_solve_inplace");
    }
    return ok;
}

// The rounding error grows roughly with N times the machine epsilon (times the pivot growth,
// which is small with partial pivoting); 100 N eps leaves ample margin.
template<typename T, std::size_t N>
constexpr T tolerance() { return T(100) * T(N) * std::numeric_limits<T>::epsilon(); }

template<typename T, std::size_t N>
void test_random(std::mt19937& rng, int trials)
{
    std::uniform_real_distribution<T> dist(-1, 1);
    int n_false = 0;
    for (int t = 0; t < trials; ++t) {
        Matrix<T, N, N> A;
        Vector<T, N> b;
        for (auto& el : A) el = dist(rng);
        for (auto& el : b) el = dist(rng);
        bool dec = check_decomposition(A, tolerance<T, N>());
        bool sol = check_solve(A, b, tolerance<T, N>());
        assert(dec == sol);                    // both see the same pivots
        if (!dec) ++n_false;
    }
    std::printf("  random %zux%zu (%s): %d trials, %d reported singular\n",
                N, N, sizeof(T) == 4 ? "float" : "double", trials, n_false);
}

// Small integer entries cause many exact cancellations, so zero pivots actually occur.
// The determinant is an integer, so "invertible" is unambiguous (|det| >= 1).
template<std::size_t N>
void test_random_integer(std::mt19937& rng, int trials)
{
    std::uniform_int_distribution<int> dist(-2, 2);
    int n_false = 0;
    for (int t = 0; t < trials; ++t) {
        Matrix<double, N, N> A;
        Vector<double, N> b;
        for (auto& el : A) el = dist(rng);
        for (auto& el : b) el = dist(rng);
        bool dec = check_decomposition(A, 1e-12);
        bool sol = check_solve(A, b, 1e-12);
        assert(dec == sol);
        if (!dec) ++n_false;
    }
    std::printf("  integer %zux%zu: %d trials, %d reported singular\n", N, N, trials, n_false);
}

// Cases with known structure
void test_special()
{
    // Zero in the (0,0) position: fails without pivoting, must succeed with it
    Matrix<double, 2, 2> swap{{{{0.0, 1.0}, {1.0, 0.0}}}};
    assert(check_decomposition(swap, 1e-14));

    // Small pivot: without pivoting this loses all accuracy
    Matrix<double, 2, 2> small{{{{1e-20, 1.0}, {1.0, 1.0}}}};
    assert(check_decomposition(small, 1e-14));

    // A zero appears on the diagonal only during elimination: must pivot in step 1
    Matrix<double, 3, 3> late_zero{{{{1.0, 1.0, 0.0}, {1.0, 1.0, 1.0}, {0.0, 1.0, 1.0}}}};
    assert(check_decomposition(late_zero, 1e-14));

    // Permutation and anti-diagonal matrices: zero pivot candidates in most steps
    Matrix<double, 4, 4> perm4{{{{0, 0, 1, 0}, {1, 0, 0, 0}, {0, 0, 0, 1}, {0, 1, 0, 0}}}};
    assert(check_decomposition(perm4, 1e-14));
    Matrix<double, 3, 3> anti{{{{0, 0, 2}, {0, 3, 0}, {4, 0, 0}}}};
    assert(check_decomposition(anti, 1e-14));

    // Already upper triangular: no swaps needed
    Matrix<double, 3, 3> upper{{{{2.0, 1.0, -1.0}, {0.0, 3.0, 4.0}, {0.0, 0.0, 5.0}}}};
    assert(check_decomposition(upper, 1e-14));

    // 1x1
    Matrix<double, 1, 1> one{{{{3.0}}}};
    assert(check_decomposition(one, 1e-14));

    // Singular: two equal rows, and a zero column. Elimination produces an exact zero pivot
    Matrix<double, 3, 3> dup{{{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {1.0, 2.0, 3.0}}}};
    assert(!check_decomposition(dup, 1e-14));
    Matrix<double, 3, 3> zcol{{{{1.0, 0.0, 3.0}, {4.0, 0.0, 6.0}, {7.0, 0.0, 9.0}}}};
    assert(!check_decomposition(zcol, 1e-14));

    // Solve with a known solution: x = (1, 2, 3) for the late_zero matrix
    Vector<double, 3> b{{{{3.0}, {6.0}, {5.0}}}};          // = late_zero * (1, 2, 3)
    Matrix<double, 3, 3> A = late_zero;
    assert(lu_solve_inplace(A, b));
    assert(std::abs(b[0] - 1.0) < 1e-14 && std::abs(b[1] - 2.0) < 1e-14 && std::abs(b[2] - 3.0) < 1e-14);

    std::printf("  special cases passed\n");
}

int main()
{
    std::mt19937 rng(42);
    test_special();
    test_random<double, 1>(rng, 100);
    test_random<double, 2>(rng, 100);
    test_random<double, 3>(rng, 100);
    test_random<double, 6>(rng, 1000);
    test_random<float, 6>(rng, 1000);
    test_random<double, 8>(rng, 100);
    test_random_integer<3>(rng, 10000);
    test_random_integer<4>(rng, 10000);
    std::printf("All LU tests passed.\n");
    return 0;
}