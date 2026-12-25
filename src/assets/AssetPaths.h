#pragma once

#include <filesystem>

namespace skele {

// Finds the folder holding shaders/ and models/ by searching upwards from the
// working directory, then from the executable. Throws std::runtime_error.
std::filesystem::path findAssetRoot(const std::filesystem::path& executable);

} // namespace skele
