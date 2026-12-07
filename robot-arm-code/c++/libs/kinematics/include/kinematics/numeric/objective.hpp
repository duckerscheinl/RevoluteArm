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
}

template<std::floating_point T>
linalg::Vector<T,12> pose_error(const Rigid<T>& target, const Rigid<T>& current){
    linalg::Vector<T,12> res;
    linalg::Matrix<T,3,3> ori_d = target.ori - current.ori;
    for(std::size_t k = 0; k < 3; k++){
        std::size_t offset = axis_offset(k);
        for(std::size_t i = 0; i < 3; i++)
            res[offset+i] = ori_d[i,k];
    }
    const linalg::Vector<T,3>& r_c = current.pos;
    const linalg::Vector<T,3>& r_t = target.pos;
    for(std::size_t i = 0; i < 3; i++)
        res[position_offset+i] = r_t[i]-r_c[i];
    return res;
}

}