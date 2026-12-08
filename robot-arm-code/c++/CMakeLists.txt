cmake_minimum_required(VERSION 3.20)
project(robot_arm CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
add_compile_options(-Wall -Wextra -Wdouble-promotion)

add_library(utils INTERFACE)
target_include_directories(utils INTERFACE libs/utils/include)

add_library(linalg INTERFACE)
target_include_directories(linalg INTERFACE libs/linalg/include)

add_library(linalg_io INTERFACE)
target_include_directories(linalg_io INTERFACE libs/linalg/io/include)

add_library(geometry INTERFACE)
target_include_directories(geometry INTERFACE libs/geometry/include)
target_link_libraries(geometry INTERFACE linalg)

add_library(kinematics INTERFACE)
target_include_directories(kinematics INTERFACE libs/kinematics/include)
target_link_libraries(kinematics INTERFACE geometry)
target_link_libraries(kinematics INTERFACE utils)

add_library(kinematics_io INTERFACE)
target_include_directories(kinematics_io INTERFACE libs/kinematics/io/include)
target_link_libraries(kinematics_io INTERFACE kinematics)

add_library(test_support INTERFACE)
target_include_directories(test_support INTERFACE tests/support)
target_link_libraries(test_support INTERFACE linalg)

add_executable(benchmark_planar bench/benchmark_planar.cpp)
target_link_libraries(benchmark_planar PRIVATE kinematics)

add_executable(benchmark_norm1 bench/benchmark_norm1.cpp)
target_link_libraries(benchmark_norm1 PRIVATE linalg)

add_executable(benchmark_swap_rows bench/benchmark_swap_rows.cpp)
target_link_libraries(benchmark_swap_rows PRIVATE linalg)

function(add_robot_test name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE test_support ${ARGN})
    target_compile_options(${name} PRIVATE -g -fsanitize=address,undefined)
    target_link_options(${name} PRIVATE -fsanitize=address,undefined)
    add_test(NAME ${name} COMMAND ${name})
    # CSV files of failing cases go to the build directory
    set_tests_properties(${name} PROPERTIES ENVIRONMENT "TEST_OUTPUT_DIR=${CMAKE_BINARY_DIR}")
endfunction()

enable_testing()
add_robot_test(test_matrix tests/test_matrix.cpp linalg linalg_io)
add_robot_test(test_planar tests/test_planar.cpp kinematics)
add_robot_test(test_arm tests/test_arm.cpp kinematics kinematics_io linalg_io)
add_robot_test(test_forward_consistency tests/test_forward_consistency.cpp kinematics)
add_robot_test(test_base_3planar tests/test_base+3planar.cpp kinematics)
add_robot_test(test_base_3planar_roll tests/test_base+3planar+roll.cpp kinematics)
add_robot_test(test_lu tests/test_lu.cpp linalg linalg_io)
add_robot_test(test_cholesky tests/test_cholesky.cpp linalg)
add_robot_test(test_dls tests/test_dls.cpp linalg kinematics)