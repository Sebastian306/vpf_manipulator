cmake_minimum_required(VERSION 3.12)
project(vpf_controler)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find Python
find_package(Python COMPONENTS Interpreter Development REQUIRED)

# Find pybind11
find_package(pybind11 CONFIG REQUIRED)

# Create the Python module
pybind11_add_module(vpf_controler vpf_controler.cpp)

# Link Python libraries
target_link_libraries(vpf_controler PRIVATE pybind11::module)

# Set output directory
set_target_properties(vpf_controler PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
