#pragma once
#include <cstddef>
#include <cmath>
#include "linalg/matrix.hpp"
#include "linalg/triangular.hpp"

namespace linalg {

/*
Implements the Cholesky-Banachiewicz algorithm https://en.wikipedia.org/wiki/Cholesky_decomposition#The_Cholesky%E2%80%93Banachiewicz_and_Cholesky%E2%80%93Crout_algorithms.
*/
template<typename T, std::size_t N>
[[nodiscard]] bool cb_inplace(Matrix<T,N,N>& A){
    T sum;
    for(std::size_t row = 0; row < N; row++){
        for(std::size_t col = 0; col < row; col++){
            sum = A[row,col];
            for(std::size_t k = 0; k < col; k++)
                sum -= A[col,k]*A[row,k];
            A[row,col] = sum/A[col,col];
        }
        sum = A[row,row];
        for (std::size_t k = 0; k < row; k++)
            sum -= A[row,k]*A[row,k];
        // This way NaN also leads to failure.
        if (!(sum > 0)) return false;
        A[row,row] = std::sqrt(sum);
    }
    return true;
}

// The vector b_x is used to provide the vector on the right-hand side and to store the result.
template<typename T, std::size_t N>
[[nodiscard]] bool cb_solve_inplace(Matrix<T,N,N>& A, Vector<T,N>& b_x){
    bool success = cb_inplace(A);
    if (success){
        TriangularView<T,N,true,false> L{A};
        TriangularView<T,N,true,true> LT{A};
        backward_substitution_inplace(LT, forward_substitution_inplace(L,b_x));
        return true;
    }
    return false;
}

}