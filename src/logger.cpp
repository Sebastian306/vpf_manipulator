#include "logger.h"

// Initialize static members
std::ofstream Logger::log_file;
bool Logger::enabled = false;
std::string Logger::current_filename = "";
