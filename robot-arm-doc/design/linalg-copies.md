# Element-wise operators: parameter passing, copies and loops

Status: accepted — 2026-12-07
Applies to: `libs/linalg/include/linalg/matrix.hpp`, `libs/linalg/include/linalg/diagonal.hpp`
Evidence: `bench/asm/` (sources and listings), Compiler Explorer links below

## Decision

1. **Matrix operands are passed by `const&`, never by value.**
   Binary operators build their result in a local variable that is returned by name (NRVO).
   The pattern "take by value, modify, return the parameter" is not used.
2. **Element-wise operators use one flat loop** over all `n_rows*n_cols` elements
   (one-index `operator[]`), writing each result element exactly once:
   ```cpp
   template<typename T, std::size_t n_rows, std::size_t n_cols>
   constexpr Matrix<T,n_rows,n_cols> operator+(const Matrix<T,n_rows,n_cols>& A,
                                               const Matrix<T,n_rows,n_cols>& B)
   {
       Matrix<T,n_rows,n_cols> result;               // uninitialized: every element is written below
       for (std::size_t k = 0; k < n_rows*n_cols; ++k)
           result[k] = A[k] + B[k];
       return result;
   }
   ```
   Compound operators (`+=`, `-=`, scalar `*=`) use the same flat loop.
   Operations whose indexing depends on rows/columns (product, `transpose`, `D*M`, `M*D`) stay nested.
3. **Default construction leaves the elements uninitialized** (same convention as `std::array` and Eigen).
   `Matrix M{}` gives zeros. Any matrix that is accumulated into (`+=`) or read before being fully
   written must be declared with `{}` — e.g. `prod{}` in the matrix product.
4. **Hot paths use compound operators** (`X += Y`) instead of `X = X + Y`.

## Why

### By-value operands cost extra copies
- Storage is `std::array`, so a move is a full copy.
- `return A;` where `A` is a by-value parameter cannot use NRVO: the caller places the parameter in the
  argument area defined by the calling convention, and the return slot (hidden pointer argument,
  `rdi` on x86-64, `a2` on Xtensa) is a different location chosen independently. Both objects exist at the
  same time during `return A;`, and the caller cannot know from the signature whether sharing would be safe.
  So the result has to be copied from the parameter into the return slot.
- For trivially copyable types like `Matrix`, the calling convention may create an extra temporary when
  passing by value, so even a temporary argument (`f(make_mat())`) was copied into the argument area
  (observed on x86-64 and Xtensa at `-O2`).
- A local result is created by the callee, which sees `return result;` and builds it directly in the
  return slot.

### Assignment to an existing object always costs one copy
- `C = A + B;`: `C` already exists, so it cannot be the return slot; the result goes into a temporary
  and is then copied into `C`. Initialization (`Matrix C = A + B;`) does not have this copy.
- This copy survived `-O2` with GCC on x86-64 and Xtensa (aliasing: `C` may be the same object as an operand,
  e.g. `A = A + B`). It disappeared only on 32-bit ARM, where GCC fully unrolled the 25 additions.

### Zero-initialization costs a full pass
- With `data_{}`, every local `result` was zeroed before the loop overwrote it
  (`rep stosq` on x86-64, a `loop` of 25 `s32i` on Xtensa). GCC did not remove these dead stores.

### Flat loop vs. nested loop
- Nested `i`/`j` loops: GCC used one shared byte offset and recomputed three addresses per element
  (Xtensa has no register+register addressing), and no hardware loop: 10 instructions per element.
- Flat loop: three pointers advanced separately, inside Xtensa's zero-overhead `loop`: 7 instructions per element.

## Evidence

Compiler versions: x86-64 gcc 16.2.0, Xtensa ESP32-S3 gcc 14.2.0 (20241119) (Compiler Explorer)
Flags: `-std=c++23 -O2 -DNDEBUG`
Test case: `Matrix<float,5,5>` (Xtensa and x86-64); 11 call-site variants per operator
(see `bench/asm/add_godbolt.cpp`).

Notation for the Xtensa results:
- **M** = `memcpy` of the 100-byte matrix (library call; at least 25 loads + 25 stores, ≈ 70–100 instructions *estimated*)
- **Ln** = flat loop with n instructions per element (25 elements)

### `add_init` (`Matrix C = A + B;`), Xtensa ESP32-S3, `float`, `-O2`

| `operator+` variant                          | before loop | loop | total (approx.)    | link |
|----------------------------------------------|-------------|------|--------------------|------|
| by value (`A += B; return A;`)               | M           | L6   | 2M + 150           | https://godbolt.org/z/fWK3nxnM5 |
| `const&`, `result = A; result += B;`         | M           | L6   | M + 150            | https://godbolt.org/z/jodb4v93P |
| `const&`, nested single loop, zero-init      | zeroing (≈50) | L10 | ≈ 300            | https://godbolt.org/z/v56z7nfrs |
| `const&`, nested single loop, no zero-init   | –           | L10  | ≈ 250              | https://godbolt.org/z/v8MY6s8e6 |
| **`const&`, flat single loop, no zero-init** | –           | L7   | **≈ 175**          | https://godbolt.org/z/5TYjedaq6 |

### All call sites, Xtensa ESP32-S3, `float`, `-O2` (flat `+=` = L6)

| call site                          | by value    | `const&` + copy + `+=` | flat single loop |
|------------------------------------|-------------|------------------------|------------------|
| `Matrix C = A + B;`                | 2M + L6     | M + L6                 | **L7**           |
| `return A + B;`                    | 2M + L6     | M + L6                 | **L7**           |
| `C = A + B;`                       | 3M + L6     | 2M + L6                | L7 + M           |
| `Matrix C = make() + B;`           | 2M + L6     | M + L6                 | **L7**           |
| `Matrix C = A + make();`           | 2M + L6     | M + L6                 | **L7**           |
| `C = make() + B;`                  | 3M + L6     | 2M + L6                | L7 + M           |
| `A = A + B;`                       | 3M + L6     | 2M + L6                | L7 + M           |
| `A += B;`                          | L6          | L6                     | L6               |
| `Matrix C = std::move(A) + B;`     | 2M + L6     | M + L6                 | **L7**           |
| `Matrix C = A + B + E;`            | 4M + 2·L6   | 2M + 2·L6              | **2·L7**         |
| `use(A + B);`                      | 2M + L6     | M + L6                 | **L7**           |

### Copies per call site, Xtensa ESP32-S3 gcc, `float`, `-O2` (number of 100-byte `memcpy` calls)

| call site                          | by value | `const&` + copy + `+=` | flat single loop |
|------------------------------------|----------|------------------------|------------------|
| `Matrix C = A + B;`                | 2        | 1                      | 0                |
| `return A + B;`                    | 2        | 1                      | 0                |
| `C = A + B;`                       | 3        | 2                      | 1                |
| `Matrix C = make() + B;`           | 2        | 1                      | 0                |
| `Matrix C = A + make();`           | 2        | 1                      | 0                |
| `C = make() + B;`                  | 3        | 2                      | 1                |
| `A = A + B;`                       | 3        | 2                      | 1                |
| `A += B;`                          | 0        | 0                      | 0                |
| `Matrix C = std::move(A) + B;`     | 2        | 1                      | 0                |
| `Matrix C = A + B + E;`            | 4        | 2                      | 0                |
| `use(A + B);`                      | 2        | 1                      | 0                |

### Other observations
- `double` on ESP32 / ESP32-S3: no double FPU; every addition is a call to `__adddf3`, which dominates
  the cost by far. Use `float` on the target.
- 32-bit ARM with a double FPU: GCC fully unrolled the addition and removed all copies, including
  the assignment copy, but spilled many inputs to the stack.

## Why no hardware measurement

The flat single loop is at least as good as every alternative on every count: fewer instructions
(the 25 extra loop instructions are fewer than a `memcpy` needs for its 25 loads and 25 stores alone)
and fewer memory accesses (50 loads + 25 stores vs. 75 + 50). The decision therefore does not depend
on cycle counts. Hardware profiling is reserved for the whole solver (where does an iteration spend its time):
<LINK_TO_PROFILING_NOTE>.

## Consequences / open points
- Forgetting `{}` before accumulating silently produces garbage. Check with `-Wall -Wextra`
  (`-Wmaybe-uninitialized`, effective at `-O2`), `-fsanitize=memory` (Clang) and `constexpr` tests.
- Chains (`A + B + E`) still need one pass per operator. Expression templates would fuse them;
  not worth it at the current sizes.
- The same rules apply to `-`, scalar `*` and the `DiagonalView` operators: <TODO: status of each>.
