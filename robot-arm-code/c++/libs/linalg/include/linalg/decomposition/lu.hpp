#pragma once
#include <array>
#include <utility>
#include "linalg/matrix.hpp"
#include "linalg/triangular.hpp"

namespace linalg {

template<typename T, std::size_t N>
[[nodiscard]] bool lu_inplace(Matrix<T,N,N>& A, std::array<std::size_t,N>& swap_seq){
    for(std::size_t i = 0; i < N; i++){
        std::size_t max_i = argmax_column(A, i, i, [](T a){return std::abs(a);});
        swap_rows(A, i, max_i);
        swap_seq[i] = max_i;
        T pivot = A[i,i];
        if (pivot == 0) return false;
        T inv_pivot = T(1)/pivot;
        for(std::size_t j = i+1; j < N; j++){
            T fact = A[j,i]*inv_pivot;
            for (std::size_t k = i+1; k < N; k++){
                A[j,k] -= fact*A[i,k];
            }
            A[j,i] = fact;
        }
    }
    return true;
}

template<typename T, std::size_t N>
[[nodiscard]] bool lu_into(const Matrix<T,N,N>& A, Matrix<T,N,N>& res, std::array<std::size_t,N>& swap_seq){
    res = A;
    return lu_inplace(res, swap_seq);
}

// The vector b_x has to input the rightside and holds the result afterwards.
template<typename T, std::size_t N>
[[nodiscard]] bool lu_solve_inplace(Matrix<T,N,N>& A, Vector<T,N>& b_x){
    std::array<std::size_t,N> swap_seq;
    bool success = lu_inplace(A, swap_seq);
    if (success) {
        for (std::size_t i = 0; i < N; i++)
            std::swap(b_x[i],b_x[swap_seq[i]]);
        TriangularView<T,N,false,false> L{A};
        TriangularView<T,N,true,false> U{A};
        backward_substitution_inplace(U, forward_substitution_inplace(L,b_x));
        return true;
    }
    return false;
}

}