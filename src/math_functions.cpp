#include "math_functions.h"
#include <cmath>
#include "logger.h"
#include <algorithm>
#include <stdexcept>
#include <iostream>

// Vec3 implementations
Vec3 Vec3::operator+(const Vec3& other) const {
    return Vec3(x + other.x, y + other.y, z + other.z);
}

Vec3 Vec3::operator-(const Vec3& other) const {
    return Vec3(x - other.x, y - other.y, z - other.z);
}

Vec3 Vec3::operator*(double scalar) const {
    return Vec3(x * scalar, y * scalar, z * scalar);
}

Vec3 Vec3::operator/(double scalar) const {
    if (std::abs(scalar) < 1e-10) {
        throw std::runtime_error("Division by zero in Vec3 scalar division");
    }
    return Vec3(x / scalar, y / scalar, z / scalar);
}

Vec3 Vec3::cross(const Vec3& other) const {
    return Vec3(
        y * other.z - z * other.y,
        z * other.x - x * other.z,
        x * other.y - y * other.x
    );
}

double Vec3::norm() const {
    return std::sqrt(x*x + y*y + z*z);
}

// Vector implementations
Vector::Vector(int size) : data(size, 0.0) {}

int Vector::size() const {
    return (int)data.size();
}

double& Vector::operator[](int i) {
    return data[i];
}

const double& Vector::operator[](int i) const {
    return data[i];
}

Vector Vector::operator+(const Vector& other) const {
    if (size() != other.size()) {
        throw std::runtime_error("Vector sizes do not match for addition");
    }
    Vector result(size());
    for (int i = 0; i < size(); ++i) {
        result[i] = data[i] + other[i];
    }
    return result;
}

Vector Vector::operator-(const Vector& other) const {
    if (size() != other.size()) {
        throw std::runtime_error("Vector sizes do not match for subtraction");
    }
    return (*this) + (other * -1.0);
}

Vector Vector::operator*(double scalar) const {
    Vector result(size());
    for (int i = 0; i < size(); ++i) {
        result[i] = data[i] * scalar;
    }
    return result;
}

double Vector::operator*(const Vector& other) const {
    double result = 0;
    for (int i = 0; i < size(); ++i) {
        result += data[i] * other[i];
    }
    return result;
}

double Vector::norm() const {
    double sum = 0;
    for (double val : data) sum += val * val;
    return std::sqrt(sum);
}

// Matrix implementations
Matrix::Matrix(int rows, int cols)
    : data(rows * cols, 0.0), rows_(rows), cols_(cols) {}

int Matrix::rows() const {
    return rows_;
}

int Matrix::cols() const {
    return cols_;
}

double& Matrix::operator()(int i, int j) {
    return data[i * cols_ + j];
}

const double& Matrix::operator()(int i, int j) const {
    return data[i * cols_ + j];
}

Vector Matrix::operator*(const Vector& v) const {
    if (cols_ != v.size()) {
        throw std::runtime_error("Matrix and Vector sizes do not match for multiplication");
    }
    Vector result(rows_);
    for (int i = 0; i < rows_; ++i) {
        double sum = 0;
        for (int j = 0; j < cols_; ++j) {
            sum += (*this)(i, j) * v[j];
        }
        result[i] = sum;
    }
    return result;
}

Matrix Matrix::operator*(double scalar) const {
    Matrix result(rows_, cols_);
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < cols_; ++j) {
            result(i, j) = (*this)(i, j) * scalar;
        }
    }
    return result;
}

Matrix Matrix::operator/(double scalar) const {
    if (std::abs(scalar) < 1e-10) {
        throw std::runtime_error("Division by zero in Matrix scalar division");
    }
    Matrix result(rows_, cols_);
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < cols_; ++j) {
            result(i, j) = (*this)(i, j) / scalar;
        }
    }
    return result;
}

Matrix Matrix::transpose() const {
    Matrix result(cols_, rows_);
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < cols_; ++j) {
            result(j, i) = (*this)(i, j);
        }
    }
    return result;
}

Matrix Matrix::operator*(const Matrix& other) const {
    if (cols_ != other.rows_) {
        throw std::runtime_error("Matrix sizes do not match for multiplication");
    }
    Matrix result(rows_, other.cols_);
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < other.cols_; ++j) {
            double sum = 0;
            for (int k = 0; k < cols_; ++k) {
                sum += (*this)(i, k) * other(k, j);
            }
            result(i, j) = sum;
        }
    }
    return result;
}

Matrix Matrix::operator+(const Matrix& other) const {
    if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw std::runtime_error("Matrix sizes do not match for addition");
    }
    Matrix result(rows_, cols_);
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < cols_; ++j) {
            result(i, j) = (*this)(i, j) + other(i, j);
        }
    }
    return result;
}

Matrix Matrix::operator-(const Matrix& other) const {
    return (*this) + (other * -1.0);
}

Matrix Matrix::identity(int size) {
    Matrix I(size, size);
    for (int i = 0; i < size; ++i) {
        I(i, i) = 1.0;
    }
    return I;
}

// Free function implementations
Matrix inverse_gauss_jordan(const Matrix& A) {
    int n = A.rows();

    // Create the augmented matrix [A | I]
    Matrix aug(n, 2*n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            aug(i, j) = A(i, j);
            aug(i, j + n) = (i == j) ? 1.0 : 0.0;
        }
    }

    // Gauss-Jordan elimination
    for (int i = 0; i < n; ++i) {
        // Find pivot
        double pivot = aug(i, i);
        if (std::abs(pivot) < 1e-10) {
            // Swap rows
            for (int k = i + 1; k < n; ++k) {
                if (std::abs(aug(k, i)) > 1e-10) {
                    for (int j = 0; j < 2*n; ++j) {
                        std::swap(aug(i, j), aug(k, j));
                    }
                    pivot = aug(i, i);
                    break;
                }
            }
        }

        // Normalize pivot row
        for (int j = 0; j < 2*n; ++j) {
            aug(i, j) /= pivot;
        }

        // Eliminate column
        for (int k = 0; k < n; ++k) {
            if (k != i) {
                double factor = aug(k, i);
                for (int j = 0; j < 2*n; ++j) {
                    aug(k, j) -= factor * aug(i, j);
                }
            }
        }
    }

    // Extract inverse matrix
    Matrix inv(n, n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            inv(i, j) = aug(i, j + n);
        }
    }

    return inv;
}

Matrix pseudoinverse_damped(const Matrix& J, double lambda) {
    // J^T * (J*J^T + lambdaI)^(-1)

    Matrix JT = J.transpose();
    Matrix JJT = J * JT;

    // Add λI
    int m = J.rows();
    for (int i = 0; i < m; ++i) {
        JJT(i, i) += lambda;
    }
    Matrix inv = inverse_gauss_jordan(JJT);

    return JT * inv;
}

Vector pseudoinverse_with_constraints(const Vector& v, const Matrix& J
    , double lambda, double mu, const Vector& q_diff, double delta_t, double nu, const Vector& grad, double kappa, const Vector& q_rep) {
    // min(||Jq' - v||^2 + lambda||q'||^2 + mu||q + delta_t q' - q_med||^2 + nu(I_(2n) - P_c)q' + kappa ||q' - q'_rep||^2) )
    // where P_c = grad * grad^T / ||grad||^2 is the projection onto the gradient direction of the cost function
    // q' = (J^T J + (lambda + mu delta_t^2 + nu + kappa)I - nu P_c)^(-1) (J^T v - mu delta_t (q - q_med) + kappa*q'_rep)
    // where q_diff = (q - q_med)
    Matrix JT = J.transpose();
    Matrix JTJ = JT * J;
    int n = J.cols();
    for (int i = 0; i < n; ++i) {
        JTJ(i, i) += lambda + mu * delta_t * delta_t + nu + kappa;
    }
    Matrix A = JTJ;
    double grad_norm_sq = grad.norm() * grad.norm() + 1e-10;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            A(i, j) += -nu * grad[i] * grad[j] / grad_norm_sq;
        }
    }
    Matrix inv = inverse_gauss_jordan(A);
    Vector q = inv * (JT * v - (q_diff) * mu * delta_t + q_rep * kappa);

    // closest point to integral curve line is on negative side, then P_c = 0
    if (q*grad < 0) {
        Logger::log("Projection onto integral curve gradient removed");
        inv = inverse_gauss_jordan(JTJ);
        q = inv * (JT * v - (q_diff) * mu * delta_t + q_rep * kappa);
    } else {
        Logger::log("Projection onto integral curve gradient applied");
    }

    return q;
    // return pseudoinverse_damped(J, lambda) * v;
}