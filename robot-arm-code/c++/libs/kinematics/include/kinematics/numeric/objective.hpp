#pragma once 
#include <concepts>
#include "linalg/matrix.hpp"
#include "geometry/rigid.hpp"

namespace kinematics {

// Layout of the 12 tracked components (columns of Jt, entries of the pose error):
// 0..2 tool x axis, 3..5 tool y axis, 6..8 tool z axis, 9..11 tool position
inline constexpr std::size_t axis_offset(std::size_t k) { return 3 * k; }   // k = 0, 1, 2
inline constexpr std::size_t position_offset = 9;

template<std::floating_point T>
struct PoseWeights {
    T pos = T(1);
    std::array<T, 3> axis{T(0), T(0), T(0)};   // x, y, z axis weights (length L included)
};

template<std::floating_point T>
linalg::Vector<T,12> weight_vector(PoseWeights<T> weights){
    linalg::Vector<T,12> res;
    for(std::size_t k = 0; k < 3; k++){
        T offset = axis_offset(k);
        T weight = weights.axis[k];
        for (std::size_t i = 0; i < 3; i++)
            res[offset+i] = weight;
    }
    for (std::size_t i = 0; i < 3; i++)
        res[position_offset+i] = weights.pos;
    return res;
}

template<std::floating_point T>
void pose_error_inplace(linalg::Vector<T,12>& dx, const Rigid<T>& target, const Rigid<T>& current, const linalg::Vector<T,12>& w){
    const linalg::Matrix<T,3,3>& x_t = target.ori;
    const linalg::Matrix<T,3,3>& x_c = current.ori;
    for(std::size_t k = 0; k < 3; k++){
        const std::size_t offset = axis_offset(k);
        for(std::size_t i = 0; i < 3; i++){
            const std::size_t j = offset+i;
            dx[j] = w[j]*(x_t[i,k]-x_c[i,k]);
        }
    }
    const linalg::Vector<T,3>& r_c = current.pos;
    const linalg::Vector<T,3>& r_t = target.pos;
    for(std::size_t i = 0; i < 3; i++){
        const std::size_t j = position_offset+i;
        dx[j] = w[j]*(r_t[i]-r_c[i]);
    }
}

template<std::floating_point T>
linalg::Vector<T,12> pose_error(const Rigid<T>& target, const Rigid<T>& current, const linalg::Vector<T,12>& w){
    linalg::Vector<T,12> dx;
    pose_error_inplace(dx, target, current, w);
    return dx;
}

}