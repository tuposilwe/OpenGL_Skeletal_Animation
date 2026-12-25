#pragma once

#include "assets/Model.h"

#include <filesystem>

namespace skele {

// Imports a model into main memory. Throws std::runtime_error if the file cannot
// be used.
Model loadModel(const std::filesystem::path& path);

} // namespace skele
