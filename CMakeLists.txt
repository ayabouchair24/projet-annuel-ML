cmake_minimum_required(VERSION 3.15...3.30)
project(PA_V2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)

# Bibliothèque MLP + RBF (python/mlp_wrapper.py et notebooks RBF)
add_library(PA_V2 SHARED
        src/RBF.cpp
        src/MLP.cpp
)

# Bibliothèque du modèle linéaire (python/linear_model.py), placée dans src/
add_library(linear_model SHARED src/linear_model.cpp)
set_target_properties(linear_model PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/src
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/src)
