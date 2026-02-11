from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

ext_modules = [
    Pybind11Extension(
        "vpf_simulation",
        [
            "src/math_functions.cpp",
            "src/vpf_obstacles.cpp",
            "src/vpf_simulation.cpp",
            "src/logger.cpp",
            "src/integral_curves.cpp",
            "src/vpf_simulation_interfaces.cpp"
        ],
        include_dirs=["src"],
        cxx_std=17,
    ),
]

setup(
    name="vpf_simulation",
    version="1.0.0",
    author="Your Name",
    description="VPF Controller C++ implementation with Python bindings",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
    python_requires=">=3.7",
)
