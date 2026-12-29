cmake_minimum_required(VERSION 3.16)
project(bandalign VERSION 3.0.0 LANGUAGES CXX)

add_library(bandalign INTERFACE)
target_include_directories(bandalign INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_compile_features(bandalign INTERFACE cxx_std_20)

option(BANDALIGN_BUILD_BENCH "Build verification and benchmark suites" ON)
if(BANDALIGN_BUILD_BENCH)
    add_executable(bench_v3 bench/bench_v3.cpp)
    target_link_libraries(bench_v3 PRIVATE bandalign)
    target_compile_options(bench_v3 PRIVATE -O3 -march=native -Wall -Wextra -Wno-maybe-uninitialized)

    add_executable(bench_ultralong bench/bench_ultralong.cpp)
    target_link_libraries(bench_ultralong PRIVATE bandalign)
    target_compile_options(bench_ultralong PRIVATE -O3 -march=native -Wall -Wextra -Wno-maybe-uninitialized)
endif()
