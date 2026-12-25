#pragma once

#include "assets/Model.h"

#include <filesystem>

namespace skele {

// Imports a model and uploads its meshes and textures, so an OpenGL context
// must be current. Throws std::runtime_error if the file cannot be used.
Model loadModel(const std::filesystem::path& path);

} // namespace skele
