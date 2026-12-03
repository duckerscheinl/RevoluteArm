#pragma once
#include <cmath>
#include <array>
#include <cassert>
#include <cstddef>
#include <functional>
#include <utility>

namespace linalg {

template<typename T, std::size_t n_rows, std::size_t n_cols>
class  Matrix
{
private:
    std::array<T, n_rows*n_cols> data_{}; 

public:
    using value_type  = T;
    using iterator = typename std::array<T, n_rows * n_cols>::iterator;
    using const_iterator = typename std::array<T, n_rows * n_cols>::const_iterator;

    constexpr Matrix() = default;
    constexpr Matrix(const std::array<std::array<T, n_cols>, n_rows>& data);
    constexpr T& operator[](std::size_t ind);
    constexpr const T& operator[](std::size_t ind) const;
    constexpr T& operator[](std::size_t row, std::size_t col);
    constexpr const T& operator[](std::size_t row, std::size_t col) const;
    constexpr iterator begin(){ return data_.begin(); }
    constexpr iterator end(){ return data_.end(); }
    constexpr const_iterator begin() const { return data_.begin(); }
    constexpr const_iterator end() const { return data_.end(); }
};

template<typename T, std::size_t length>
using Vector = Matrix<T, length, 1>;

template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr Matrix<T, n_rows, n_cols>::Matrix(const std::array<std::array<T, n_cols>, n_rows>& data)
{
    for (std::size_t i = 0; i < n_rows; i++) {
        for (std::size_t j = 0; j < n_cols; j++){
            (*this)[i,j] = data[i][j];
        }
    }
}

template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr T& Matrix<T, n_rows, n_cols>::operator[](std::size_t ind)
{
    assert(ind < n_rows*n_cols);
    return data_[ind];
}

template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr const T& Matrix<T, n_rows, n_cols>::operator[](std::size_t ind) const
{
    assert(ind < n_rows*n_cols);
    return data_[ind];
}

// C++ is row major
template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr T& Matrix<T, n_rows, n_cols>::operator[](std::size_t row, std::size_t col)
{
    assert(row < n_rows && col < n_cols); 
    return data_[row*n_cols+col];
}

template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr const T& Matrix<T, n_rows, n_cols>::operator[](std::size_t row, std::size_t col) const
{
    assert(row < n_rows && col < n_cols);
    return data_[row*n_cols+col];
}

template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr linalg::Vector<T,n_rows> get_col(const linalg::Matrix<T,n_rows,n_cols>& M, std::size_t col){
    assert(col < n_cols);
    linalg::Vector<T,n_rows> res;
    for(std::size_t i = 0; i < n_rows; i++)
        res[i] = M[i,col];
    return res;
}

template<typename T, std::size_t n_rows1, std::size_t n_cols1, std::size_t n_cols2>
constexpr Matrix<T,n_rows1,n_cols2> operator*(const Matrix<T,n_rows1,n_cols1>& A, const Matrix<T,n_cols1,n_cols2>& B)
{
    Matrix<T,n_rows1,n_cols2> prod;
    for (std::size_t i=0; i<n_rows1; i++){
        for (std::size_t j=0; j<n_cols1; j++){
            for (std::size_t k=0; k<n_cols2; k++)
                prod[i,k] += A[i,j]*B[j,k];
        }
    }
    return prod;
}

template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr Matrix<T, n_rows, n_cols>& operator-=(Matrix<T,n_rows,n_cols>& A, const Matrix<T,n_rows,n_cols>& B)
{
    for (std::size_t i=0; i<n_rows; i++){
        for (std::size_t j=0; j<n_cols; j++)
            A[i,j]-=B[i,j];
    }
    return A;
}

template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr Matrix<T, n_rows, n_cols> operator-(Matrix<T,n_rows,n_cols> A, const Matrix<T,n_rows,n_cols>& B)
{
    A -= B;
    return A;
}

template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr Matrix<T, n_rows, n_cols>& operator+=(Matrix<T,n_rows,n_cols>& A, const Matrix<T,n_rows,n_cols>& B)
{
    for (std::size_t i=0; i<n_rows; i++){
        for (std::size_t j=0; j<n_cols; j++)
            A[i,j] += B[i,j];
    }
    return A;
}

template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr Matrix<T, n_rows, n_cols> operator+(Matrix<T,n_rows,n_cols> A, const Matrix<T,n_rows,n_cols>& B)
{
    A += B;
    return A;
}

template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr Matrix<T, n_rows, n_cols> operator*(std::type_identity_t<T> a, const Matrix<T, n_rows, n_cols>& M)
{
    Matrix<T, n_rows, n_cols> res;
    for (std::size_t i = 0; i < n_rows * n_cols; i++)
        res[i] = a * M[i];
    return res;
}

template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr Matrix<T, n_rows, n_cols> operator*(const Matrix<T, n_rows, n_cols>& M, std::type_identity_t<T> a)
{
    return a * M;
}

// Dot product
template<typename T, std::size_t length>
constexpr T dot(const Vector<T, length>& u, const Vector<T, length>& v)
{
    T res = 0;
    for (std::size_t i = 0; i < length; i++)
        res += u[i] * v[i];
    return res;
}

template<typename T>
constexpr linalg::Vector<T, 3> cross(const linalg::Vector<T, 3>& a, const linalg::Vector<T, 3>& b)
{
    const T a0 = a[0], a1 = a[1], a2 = a[2];
    const T b0 = b[0], b1 = b[1], b2 = b[2];
    linalg::Vector<T, 3> c;
    c[0] = a1 * b2 - a2 * b1;
    c[1] = a2 * b0 - a0 * b2;
    c[2] = a0 * b1 - a1 * b0;
    return c;
}

template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr Matrix<T, n_cols, n_rows> transpose(const Matrix<T, n_rows, n_cols>& M)
{
    Matrix<T, n_cols, n_rows> Mt;
    for (std::size_t i = 0; i < n_rows; ++i)
        for (std::size_t j = 0; j < n_cols; ++j)
            Mt[j, i] = M[i, j];
    return Mt;
}

template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr void swap_rows(Matrix<T,n_rows,n_cols>& M, std::size_t r1, std::size_t r2){
    assert(r1 < n_rows && r2 < n_rows);
    if (r1 == r2) return;
    for(std::size_t col = 0; col < n_cols; col++)
        std::swap(M[r1,col],M[r2,col]);
}

// Slightly faster for small sizes, but relies on underlying layout can be used if performance critical!
template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr void swap_rows_fastforsmall(Matrix<T,n_rows,n_cols>& M, std::size_t r1, std::size_t r2){
    assert(r1 < n_rows && r2 < n_rows);
    std::swap_ranges(M.begin()+r1*n_cols, M.begin()+(r1+1)*n_cols, M.begin()+r2*n_cols);
}

// M = diag(w) M.
template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr void scale_rows(Matrix<T, n_rows, n_cols>& M, const Vector<T, n_rows>& w){
    for(std::size_t i = 0; i < n_rows; i++){
        T weight = w[i];
        for(std::size_t j = 0; j < n_cols; j++)
            M[i,j] *= weight;
    }
}

// M = M diag(w).
template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr void scale_cols(Matrix<T, n_rows, n_cols>& M, const Vector<T, n_cols>& w){
    for(std::size_t i = 0; i < n_rows; i++){
        for(std::size_t j = 0; j < n_cols; j++)
            M[i,j] *= w[j];
    }
}

template<typename T, std::size_t n_rows, std::size_t n_cols, typename Proj = std::identity>
constexpr std::size_t argmax_column(const Matrix<T,n_rows,n_cols>& M, std::size_t col, std::size_t first_row = 0, Proj proj = {}){
    assert (col < n_cols);
    T max = proj(M[first_row,col]);
    std::size_t ind = first_row;
    for(std::size_t i = first_row+1; i < n_rows; i++){
        T val = proj(M[i,col]);
        if (val > max) {
            ind = i;
            max = val; 
        }
    }
    return ind;
}

// G = A A^T, the Gram matrix of the rows of A.
template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr Matrix<T, n_rows, n_rows> gram_rows(const Matrix<T, n_rows, n_cols>& A)
{
    Matrix<T, n_rows, n_rows> G;
    for (std::size_t i = 0; i < n_rows; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            T s = T(0);
            for (std::size_t k = 0; k < n_cols; ++k)
                s += A[i, k] * A[j, k];
            G[i, j] = s;
            G[j, i] = s;                     
        }
    return G;
}

// Norms: ----------------------------------------------------------------------------

template<typename T, std::size_t length>
constexpr T norm2(const Vector<T, length>& vec){
    T norm = 0;
    for (const auto& el : vec){
        norm += el*el;
    }
    return std::sqrt(norm);
}

//Technically not a matrix norm
template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr T norm_el(const Matrix<T,n_rows,n_cols>& M){
    T norm = 0;
    for (std::size_t i = 0; i < n_rows*n_cols; i++){
        norm += std::abs(M[i]);
    }
    return norm;
}

//Optimized for cache and vectorization.
template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr T norm_1(const Matrix<T,n_rows,n_cols>& M){
    std::array<T, n_cols> c_norms{};
    for (std::size_t i = 0; i < n_rows; i++){
        for(std::size_t j = 0; j < n_cols; j++)
            c_norms[j] += std::abs(M[i,j]);
    }
    T norm = 0;
    for (std::size_t j = 0; j < n_cols; j++){
        if (c_norms[j] > norm) norm = c_norms[j];
    }
    return norm;
}

template<typename T, std::size_t n_rows, std::size_t n_cols>
constexpr T norm_inf(const Matrix<T,n_rows,n_cols>& M){
    T norm = 0;
    for (std::size_t i = 0; i < n_rows; i++){
        T row_sum = 0;
        for(std::size_t j = 0; j < n_cols; j++)
            row_sum += std::abs(M[i,j]);
        if (row_sum > norm) norm = row_sum;
    }
    return norm;
}

// Special Matrices --------------------------------------------------------------------

template<typename T, std::size_t size>
constexpr Matrix<T, size, size> identity(){
    Matrix<T,size,size> id{};
    for(std::size_t i = 0; i < size; i++)
        id[i,i] = T(1);
    return id;
}

}