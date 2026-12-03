// Timing benchmark: swapping matrix rows element-wise vs with std::swap_ranges.
//
//   swap_rows_loop    swaps M[r1, j] and M[r2, j] one by one through operator[]
//   swap_rows_ranges  swaps the two contiguous row ranges via the flat iterators
//
// One timed call performs 50 row swaps; the row pairs are drawn once at random and are the
// same for both versions. Large matrices are allocated on the heap.
//
// Build in Release mode (-O2, no sanitizers), otherwise the timings are meaningless.
// Note: with assertions enabled (no -DNDEBUG), the loop version also pays for the
// bounds check in operator[] on every element access.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <random>
#include <utility>
#include "linalg/matrix.hpp"

using namespace linalg;

constexpr std::size_t n_swaps = 50;

// Average time per call in seconds; repeats until at least min_time has passed
template<typename F>
double time_per_call(F&& f, double min_time = 0.3)
{
    using clock = std::chrono::steady_clock;
    f();                                        // warm-up
    long calls = 0;
    auto start = clock::now();
    double elapsed = 0.0;
    do {
        f();
        ++calls;
        elapsed = std::chrono::duration<double>(clock::now() - start).count();
    } while (elapsed < min_time);
    return elapsed / double(calls);
}

static volatile double sink;                    // keeps the compiler from removing the calls

template<typename T, std::size_t N>
void run()
{
    // A large Matrix does not fit on the stack, so it is allocated on the heap
    auto A = std::make_unique<Matrix<T, N, N>>();
    auto B = std::make_unique<Matrix<T, N, N>>();
    std::mt19937 rng(0);
    std::uniform_real_distribution<T> dist(-1, 1);
    for (std::size_t i = 0; i < N; i++)
        for (std::size_t j = 0; j < N; j++)
            (*A)[i, j] = (*B)[i, j] = dist(rng);

    // The same 50 random row pairs for both versions
    std::uniform_int_distribution<std::size_t> row(0, N - 1);
    std::array<std::pair<std::size_t, std::size_t>, n_swaps> pairs;
    for (auto& p : pairs) p = {row(rng), row(rng)};

    // Both versions must produce the same matrix before their timings mean anything
    for (auto [r1, r2] : pairs) linalg::swap_rows(*A, r1, r2);
    for (auto [r1, r2] : pairs) linalg::swap_rows_fastforsmall(*B, r1, r2);
    bool agree = std::equal(A->begin(), A->end(), B->begin());

    double t_loop = time_per_call([&] {
        for (auto [r1, r2] : pairs) linalg::swap_rows(*A, r1, r2);
        sink = (*A)[0, 0];
    });
    double t_ranges = time_per_call([&] {
        for (auto [r1, r2] : pairs) linalg::swap_rows_fastforsmall(*B, r1, r2);
        sink = (*B)[0, 0];
    });

    double mbytes = double(N) * double(N) * sizeof(T) / (1024.0 * 1024.0);
    double elems = double(n_swaps) * double(N);  // elements swapped per call
    std::printf("%6zu x %-6zu %9.2f MB | %11.1f ns %11.1f ns | %7.3f %7.3f ns/elem | %5.2fx %s\n",
                N, N, mbytes, 1e9 * t_loop, 1e9 * t_ranges,
                1e9 * t_loop / elems, 1e9 * t_ranges / elems,
                t_loop / t_ranges, agree ? "" : "  RESULTS DIFFER!");
}

int main()
{
    std::printf("%-15s %12s | %14s %14s | %23s | %s\n",
                "size", "memory", "loop (50 sw.)", "ranges (50 sw.)", "loop / ranges per elem", "loop/ranges");
    run<double, 6>();
    run<double, 16>();
    run<double, 64>();
    run<double, 256>();
    run<double, 1024>();
    run<double, 4096>();
    return 0;
}