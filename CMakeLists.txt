cmake_minimum_required(VERSION 3.23)

project(Nanograd LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_compile_options(-O3 -march=native)

add_library(Nanograd INTERFACE)

target_include_directories(Nanograd
    INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_subdirectory(examples)