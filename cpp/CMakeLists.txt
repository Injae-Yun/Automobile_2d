cmake_minimum_required(VERSION 3.16)
project(ad2d_route_planner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(route_bench
    route_planner.cpp
    benchmark.cpp
)

if(MSVC)
    target_compile_options(route_bench PRIVATE /O2 /W4)
else()
    target_compile_options(route_bench PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()
