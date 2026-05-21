#ifndef LOGGER_H
#define LOGGER_H

#include <fstream>
#include <string>
#include <sstream>
#include <ctime>
#include <iomanip>
#include "math_functions.h"

class Logger {
private:
    static std::ofstream log_file;
    static bool enabled;
    static std::string current_filename;

    // Generate log filename with current date
    static std::string generate_filename() {
        std::time_t now = std::time(nullptr);
        std::tm* local_time = std::localtime(&now);

        std::ostringstream filename;
        filename << "vpf_log_"
                 << std::setfill('0') << std::setw(4) << (local_time->tm_year + 1900)
                 << std::setfill('0') << std::setw(2) << (local_time->tm_mon + 1)
                 << std::setfill('0') << std::setw(2) << local_time->tm_mday
                 << ".txt";

        return filename.str();
    }

    // Open log file
    static void open_file() {
        if (log_file.is_open()) {
            log_file.close();
        }
        current_filename = generate_filename();
        log_file.open(current_filename, std::ios::out | std::ios::trunc); // Overwrite if exists

        if (log_file.is_open()) {
            // Write header
            std::time_t now = std::time(nullptr);
            log_file << "VPF Simulation Log File" << std::endl;
            log_file << "Created: " << std::ctime(&now);
            log_file << "========================================" << std::endl;
            log_file.flush();
        }
    }

    // Close log file
    static void close_file() {
        if (log_file.is_open()) {
            log_file.close();
        }
    }

    // Get current timestamp as string
    static std::string get_timestamp() {
        std::time_t now = std::time(nullptr);
        std::tm* local_time = std::localtime(&now);

        std::ostringstream timestamp;
        timestamp << "["
                  << std::setfill('0') << std::setw(4) << (local_time->tm_year + 1900) << "-"
                  << std::setfill('0') << std::setw(2) << (local_time->tm_mon + 1) << "-"
                  << std::setfill('0') << std::setw(2) << local_time->tm_mday << " "
                  << std::setfill('0') << std::setw(2) << local_time->tm_hour << ":"
                  << std::setfill('0') << std::setw(2) << local_time->tm_min << ":"
                  << std::setfill('0') << std::setw(2) << local_time->tm_sec
                  << "] ";

        return timestamp.str();
    }

public:
    // Enable logging
    static void enable() {
        if (!enabled) {
            enabled = true;
            open_file();
        }
    }

    // Disable logging
    static void disable() {
        if (enabled) {
            enabled = false;
            close_file();
        }
    }

    // Log a message
    static void log(const std::string& message) {
        if (enabled && log_file.is_open()) {
            log_file << get_timestamp() << message << std::endl;
            log_file.flush();
        }
    }

    // Log a Vector
    static void log_vector(const std::string& name, const Vector& vec) {
        if (enabled && log_file.is_open()) {
            log_file << get_timestamp() << name << ": [";
            for (int i = 0; i < vec.size(); ++i) {
                log_file << vec[i];
                if (i < vec.size() - 1) {
                    log_file << ", ";
                }
            }
            log_file << "]" << std::endl;
            log_file.flush();
        }
    }

    // Log a Vec3
    static void log_vec3(const std::string& name, const Vec3& vec) {
        if (enabled && log_file.is_open()) {
            log_file << get_timestamp() << name << ": [" << vec.x << ", " << vec.y << ", " << vec.z << "]" << std::endl;
            log_file.flush();
        }
    }

    // Check if logger is enabled
    static bool is_enabled() {
        return enabled;
    }

    // Get current log filename
    static std::string get_filename() {
        return current_filename;
    }
};

#endif // LOGGER_H
