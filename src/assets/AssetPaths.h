#pragma once

#include <filesystem>

namespace skele {

// Folder with the compiled shaders, which the build puts next to the executable.
std::filesystem::path shaderDirectory();

// The font for on-screen text, also next to the executable.
std::filesystem::path fontPath();

// Where compressed textures are kept, also next to the executable.
std::filesystem::path textureCacheDirectory();

// Finds the models/ folder by searching upwards from the working directory,
// then from the executable. Throws std::runtime_error.
std::filesystem::path findModelDirectory();

} // namespace skele
