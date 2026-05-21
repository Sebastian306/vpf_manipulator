#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "vpf_simulation.h"
#include "integral_curves.h"
#include "logger.h"

namespace py = pybind11;

// ============================================================================
// Helper functions for type conversion
// ============================================================================

// Convert Vec3 to Python tuple
py::tuple vec3_to_tuple(const Vec3& v) {
    return py::make_tuple(v.x, v.y, v.z);
}

// Convert Python tuple/list to Vec3
Vec3 tuple_to_vec3(py::object obj) {
    if (py::isinstance<py::tuple>(obj) || py::isinstance<py::list>(obj)) {
        auto seq = obj.cast<py::sequence>();
        if (seq.size() != 3) {
            throw std::runtime_error("Vec3 requires exactly 3 elements");
        }
        return Vec3(seq[0].cast<double>(), seq[1].cast<double>(), seq[2].cast<double>());
    }
    throw std::runtime_error("Expected tuple or list for Vec3");
}

// Convert Vector to numpy array
py::array_t<double> vector_to_numpy(const Vector& v) {
    py::array_t<double> result(v.size());
    auto buf = result.request();
    double* ptr = static_cast<double*>(buf.ptr);
    for (int i = 0; i < v.size(); ++i) {
        ptr[i] = v[i];
    }
    return result;
}

// Convert numpy array to Vector
Vector numpy_to_vector(py::array_t<double> arr) {
    auto buf = arr.request();
    if (buf.ndim != 1) {
        throw std::runtime_error("Vector requires 1D numpy array");
    }
    Vector v((int)buf.shape[0]);
    double* ptr = static_cast<double*>(buf.ptr);
    for (int i = 0; i < (int)buf.shape[0]; ++i) {
        v[i] = ptr[i];
    }
    return v;
}

// Convert std::vector<Vec3> to numpy array (Nx3)
py::array_t<double> vec3_vector_to_numpy(const std::vector<Vec3>& vecs) {
    size_t n = vecs.size();
    py::array_t<double> result({n, size_t(3)});
    auto buf = result.request();
    double* ptr = static_cast<double*>(buf.ptr);
    for (size_t i = 0; i < n; ++i) {
        ptr[i * 3 + 0] = vecs[i].x;
        ptr[i * 3 + 1] = vecs[i].y;
        ptr[i * 3 + 2] = vecs[i].z;
    }
    return result;
}

// ============================================================================
// Pybind11 module definition
// ============================================================================

PYBIND11_MODULE(vpf_simulation, m) {
    m.doc() = "VPF Controller C++ Implementation with Python bindings";

    // ========================================================================
    // Vec3 struct binding
    // ========================================================================
    py::class_<Vec3>(m, "Vec3")
        .def(py::init<double, double, double>(),
             py::arg("x") = 0.0, py::arg("y") = 0.0, py::arg("z") = 0.0,
             "Constructor for Vec3")
        .def_readwrite("x", &Vec3::x)
        .def_readwrite("y", &Vec3::y)
        .def_readwrite("z", &Vec3::z)
        .def("__add__", &Vec3::operator+)
        .def("__sub__", &Vec3::operator-)
        .def("__mul__", &Vec3::operator*)
        .def("cross", &Vec3::cross, "Cross product with another Vec3")
        .def("norm", &Vec3::norm, "Compute Euclidean norm")
        .def("to_tuple", &vec3_to_tuple, "Convert to Python tuple")
        .def("to_list", [](const Vec3& v) {
            return py::make_tuple(v.x, v.y, v.z);
        }, "Convert to Python list")
        .def("__repr__", [](const Vec3& v) {
            return "Vec3(" + std::to_string(v.x) + ", " +
                   std::to_string(v.y) + ", " + std::to_string(v.z) + ")";
        });

    // ========================================================================
    // Vector class binding
    // ========================================================================
    py::class_<Vector>(m, "Vector")
        .def(py::init<int>(), py::arg("size") = 0, "Constructor for Vector")
        .def("size", &Vector::size, "Get vector size")
        .def("__getitem__", [](const Vector& v, int i) {
            if (i < 0 || i >= v.size()) throw py::index_error();
            return v[i];
        })
        .def("__setitem__", [](Vector& v, int i, double val) {
            if (i < 0 || i >= v.size()) throw py::index_error();
            v[i] = val;
        })
        .def("__len__", &Vector::size)
        .def("__add__", &Vector::operator+)
        .def("__mul__", py::overload_cast<double>(&Vector::operator*, py::const_),
             "Vector-Vector multiplication")
        .def("__mul__", py::overload_cast<const Vector&>(&Vector::operator*, py::const_),
             "Vector-Number multiplication")
        .def("norm", &Vector::norm, "Compute Euclidean norm")
        .def("to_numpy", &vector_to_numpy, "Convert to numpy array")
        .def("__repr__", [](const Vector& v) {
            std::string repr = "Vector([";
            for (int i = 0; i < v.size(); ++i) {
                repr += std::to_string(v[i]);
                if (i < v.size() - 1) repr += ", ";
            }
            repr += "])";
            return repr;
        });

    // Add static method to create Vector from numpy
    m.def("Vector_from_numpy", &numpy_to_vector,
          "Create Vector from numpy array");

    // ========================================================================
    // Matrix class binding
    // ========================================================================
    py::class_<Matrix>(m, "Matrix")
        .def(py::init<int, int>(), py::arg("rows"), py::arg("cols"),
             "Constructor for Matrix")
        .def("rows", &Matrix::rows, "Get number of rows")
        .def("cols", &Matrix::cols, "Get number of columns")
        .def("__call__", [](const Matrix& m, int i, int j) {
            return m(i, j);
        })
        .def("set", [](Matrix& m, int i, int j, double val) {
            m(i, j) = val;
        })
        .def("__mul__", py::overload_cast<const Vector&>(&Matrix::operator*, py::const_),
             "Matrix-Vector multiplication")
        .def("__mul__", py::overload_cast<const Matrix&>(&Matrix::operator*, py::const_),
             "Matrix-Matrix multiplication")
        .def("transpose", &Matrix::transpose, "Transpose the matrix");

    // ========================================================================
    // VPFObstacle abstract class binding
    // ========================================================================
    py::class_<VPFObstacle, std::shared_ptr<VPFObstacle>>(m, "VPFObstacle");

    // ========================================================================
    // VPFSphereObstacle class binding
    // ========================================================================
    py::class_<VPFSphereObstacle, VPFObstacle, std::shared_ptr<VPFSphereObstacle>>(m, "VPFSphereObstacle")
        .def(py::init<const Vec3&, double>(),
             py::arg("position"), py::arg("radius"),
             "Constructor for VPFSphereObstacle")
        .def(py::init<double, double, double, double>(),
             py::arg("x"), py::arg("y"), py::arg("z"), py::arg("radius"),
             "Constructor for VPFSphereObstacle with coordinates")
        .def("repulsive_force",
             [](const VPFSphereObstacle& obs, py::object point_obj, double k_repel) {
                 Vec3 point = tuple_to_vec3(point_obj);
                 return vec3_to_tuple(obs.repulsive_force(point, k_repel));
             },
             py::arg("point"), py::arg("k_repel") = 1.0,
             "Compute repulsive force at a 3D point (tuple/list [x,y,z]). Returns (fx, fy, fz).")
        .def("tangential_field",
             [](const VPFSphereObstacle& obs, py::object point_obj, py::object goal_obj, double k_tang) {
                 Vec3 point = tuple_to_vec3(point_obj);
                 Vec3 goal  = tuple_to_vec3(goal_obj);
                 return vec3_to_tuple(obs.tangential_field(point, goal, k_tang));
             },
             py::arg("point"), py::arg("goal"), py::arg("k_tang") = 1.0,
             "Compute tangential field at a 3D point toward goal. Returns (fx, fy, fz).")
        .def("closest_point",
             [](const VPFSphereObstacle& obs, py::object point_obj) {
                 Vec3 point = tuple_to_vec3(point_obj);
                 return vec3_to_tuple(obs.closest_point(point));
             },
             py::arg("point"),
             "Closest point on sphere surface to given point. Returns (x, y, z).")
        .def("__repr__", [](const VPFSphereObstacle& obs) {
            return "VPFSphereObstacle(position=(...), radius=...)";
        });

    // ========================================================================
    // VPFBoxObstacle class binding
    // ========================================================================
    py::class_<VPFBoxObstacle, VPFObstacle, std::shared_ptr<VPFBoxObstacle>>(m, "VPFBoxObstacle")
        .def(py::init<const Vec3&, const Vec3&>(),
             py::arg("min_corner"), py::arg("max_corner"),
             "Constructor for VPFBoxObstacle from Vec3 corners")
        .def(py::init<double, double, double, double, double, double>(),
             py::arg("min_x"), py::arg("min_y"), py::arg("min_z"),
             py::arg("max_x"), py::arg("max_y"), py::arg("max_z"),
             "Constructor for VPFBoxObstacle with coordinates")
        .def("__repr__", [](const VPFBoxObstacle& obs) {
            return "VPFBoxObstacle(min_corner=(...), max_corner=(...))";
        });

    // ========================================================================
    // VPFTarget struct binding
    // ========================================================================
    py::class_<VPFTarget>(m, "VPFTarget")
        .def(py::init<const Vec3&>(), py::arg("position"),
             "Constructor for VPFTarget")
        .def(py::init<double, double, double>(),
             py::arg("x"), py::arg("y"), py::arg("z"),
             "Constructor for VPFTarget with coordinates")
        .def_readwrite("position", &VPFTarget::position)
        .def("set_position", py::overload_cast<const Vec3&>(&VPFTarget::set_position),
             "Set target position from Vec3")
        .def("set_position", py::overload_cast<double, double, double>(&VPFTarget::set_position),
             py::arg("x"), py::arg("y"), py::arg("z"),
             "Set target position from coordinates")
        .def("__repr__", [](const VPFTarget& target) {
            return "VPFTarget(position=(" + std::to_string(target.position.x) + ", " +
                   std::to_string(target.position.y) + ", " + std::to_string(target.position.z) + "))";
        });

    // ========================================================================
    // VPFJointAngles struct binding
    // ========================================================================
    py::class_<VPFJointAngles>(m, "VPFJointAngles")
        .def(py::init<int>(), py::arg("n_segments"),
             "Constructor for VPFJointAngles")
        .def(py::init<const Vector&, const Vector&>(),
             py::arg("theta"), py::arg("phi"),
             "Constructor for VPFJointAngles with theta and phi")
        .def_readwrite("theta", &VPFJointAngles::theta)
        .def_readwrite("phi", &VPFJointAngles::phi)
        .def_readwrite("thetaLimits", &VPFJointAngles::thetaLimits)
        .def_readwrite("phiLimits", &VPFJointAngles::phiLimits)
        .def("flatten", &VPFJointAngles::flatten,
             "Flatten angles into single vector [theta..., phi...]")
        .def_static("from_flat", &VPFJointAngles::from_flat,
             py::arg("angles_flat"), py::arg("n_segments"),
             "Create VPFJointAngles from flattened vector")
        .def("__repr__", [](const VPFJointAngles& angles) {
            return "VPFJointAngles(n_segments=" + std::to_string(angles.theta.size()) + ")";
        });

    // Helper to create VPFJointAngles from numpy arrays
    m.def("VPFJointAngles_from_numpy",
          [](py::array_t<double> theta_arr, py::array_t<double> phi_arr) {
              Vector theta = numpy_to_vector(theta_arr);
              Vector phi = numpy_to_vector(phi_arr);
              return VPFJointAngles(theta, phi);
          },
          py::arg("theta"), py::arg("phi"),
          "Create VPFJointAngles from numpy arrays");

    // ========================================================================
    // VPFController class binding
    // ========================================================================
    py::class_<VPFController>(m, "VPFController")
        .def(py::init<int, double, const Vec3&, const VPFTarget&,
                      const std::vector<std::shared_ptr<VPFObstacle>>&, bool>(),
             py::arg("n_segments"),
             py::arg("segment_length"),
             py::arg("starting_point"),
             py::arg("target"),
             py::arg("obstacles") = std::vector<std::shared_ptr<VPFObstacle>>(),
             py::arg("stiff") = true,
             "Constructor for VPFController")

        // Setters
        .def("set_k_attract", &VPFController::set_k_attract, py::arg("k"))
        .def("set_k_repel", &VPFController::set_k_repel, py::arg("k"))
        .def("set_k_tangential", &VPFController::set_k_tangential, py::arg("k"))
        .def("set_k_damping", &VPFController::set_k_damping, py::arg("k"))
        .def("set_k_single_avoid", &VPFController::set_k_single_avoid, py::arg("k"))
        .def("set_lambda", &VPFController::set_lambda, py::arg("l"))
        .def("set_mu", &VPFController::set_mu, py::arg("m"))
        .def("set_delta_t", &VPFController::set_delta_t, py::arg("dt"))
        .def("set_nu", &VPFController::set_nu, py::arg("n"))
        .def("set_kappa", &VPFController::set_kappa, py::arg("kappa"))

        // Getters
        .def("get_k_attract", &VPFController::get_k_attract)
        .def("get_k_repel", &VPFController::get_k_repel)
        .def("get_k_tangential", &VPFController::get_k_tangential)
        .def("get_k_damping", &VPFController::get_k_damping)
        .def("get_k_single_avoid", &VPFController::get_k_single_avoid)
        .def("get_lambda", &VPFController::get_lambda)
        .def("get_mu", &VPFController::get_mu)
        .def("get_delta_t", &VPFController::get_delta_t)
        .def("get_nu", &VPFController::get_nu)
        .def("get_kappa", &VPFController::get_kappa)
        .def("get_n_segments", &VPFController::get_n_segments)
        .def("get_segment_length", &VPFController::get_segment_length)
        .def("get_starting_point", &VPFController::get_starting_point)
        .def("get_target_position", &VPFController::get_target_position)
        
        // Main methods
        .def("compute_total_velocity", &VPFController::compute_total_velocity,
             py::arg("angles"), py::arg("current_ee_velocity"),
             "Compute joint and cartesian velocities")
        .def("get_positions", &VPFController::get_positions,
             py::arg("angles"),
             "Get positions of all segments")
        .def("compute_ee_velocity_from_joint_velocities", &VPFController::compute_ee_velocity_from_joint_velocities,
             py::arg("angles"), py::arg("joint_velocities"),
             "Compute end-effector velocity from joint velocities")

        .def("set_target_position", py::overload_cast<const Vec3&>(&VPFController::set_target_position),
             py::arg("position"),
             "Set target position from Vec3")
        .def("set_target_position", py::overload_cast<double, double, double>(&VPFController::set_target_position),
             py::arg("x"), py::arg("y"), py::arg("z"),
             "Set target position from coordinates")

        .def("get_min_obstacle_distance", &VPFController::get_min_obstacle_distance,
             py::arg("angles"),
             "Get minimum distance from any arm segment to any obstacle")

        .def("__repr__", [](const VPFController& ctrl) {
            return "VPFController(n_segments=" + std::to_string(ctrl.get_n_segments()) +
                   ", segment_length=" + std::to_string(ctrl.get_segment_length()) + ")";
        });

    // ========================================================================
    // Logger class binding
    // ========================================================================
    py::class_<Logger>(m, "Logger")
        .def_static("enable", &Logger::enable,
                   "Enable logging (automatically creates log file with timestamp)")
        .def_static("disable", &Logger::disable,
                   "Disable logging and close log file")
        .def_static("log", &Logger::log, py::arg("message"),
                   "Log a message to the file")
        .def_static("log_vector", &Logger::log_vector, py::arg("name"), py::arg("vec"),
                   "Log a Vector to the file")
        .def_static("log_vec3", &Logger::log_vec3, py::arg("name"), py::arg("vec"),
                   "Log a Vec3 to the file")
        .def_static("is_enabled", &Logger::is_enabled,
                   "Check if logger is currently enabled")
        .def_static("get_filename", &Logger::get_filename,
                   "Get the current log filename");

    // ========================================================================
    // Additional module-level functions
    // ========================================================================

    // Wrapper for compute_total_velocity that returns numpy arrays
    m.def("compute_total_velocity_numpy",
          [](VPFController& ctrl, VPFJointAngles& angles, py::array_t<double> ee_vel_arr) {
              Vec3 ee_vel = tuple_to_vec3(py::make_tuple(ee_vel_arr.at(0), ee_vel_arr.at(1), ee_vel_arr.at(2)));
              auto [joint_vel, cart_vel] = ctrl.compute_total_velocity(angles, ee_vel);
              return py::make_tuple(vector_to_numpy(joint_vel), vec3_to_tuple(cart_vel));
          },
          py::arg("controller"), py::arg("angles"), py::arg("current_ee_velocity"),
          "Compute velocities with numpy input/output");

    // Wrapper for get_positions that returns numpy array
    m.def("get_positions_numpy",
          [](VPFController& ctrl, VPFJointAngles& angles) {
              std::vector<Vec3> positions = ctrl.get_positions(angles);
              return vec3_vector_to_numpy(positions);
          },
          py::arg("controller"), py::arg("angles"),
          "Get positions as numpy array (Nx3)");

    // Wrapper for compute_ee_velocity_from_joint_velocities with numpy
    m.def("compute_ee_velocity_from_joint_velocities_numpy",
          [](VPFController& ctrl, VPFJointAngles& angles, py::array_t<double> joint_vel_arr) {
              Vector joint_vel = numpy_to_vector(joint_vel_arr);
              Vec3 ee_vel = ctrl.compute_ee_velocity_from_joint_velocities(angles, joint_vel);
              return vec3_to_tuple(ee_vel);
          },
          py::arg("controller"), py::arg("angles"), py::arg("joint_velocities"),
          "Compute end-effector velocity with numpy input");

}
