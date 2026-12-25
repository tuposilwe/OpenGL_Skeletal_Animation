#include "assets/AssetPaths.h"

#include <stdexcept>

namespace skele {

namespace fs = std::filesystem;

namespace {

// Returns an empty path if no parent folder matches.
fs::path searchUpwards(fs::path directory) {
    while (true) {
        if (fs::exists(directory / "shaders" / "skinned.vert")) return directory;
        if (directory == directory.parent_path()) return {};
        directory = directory.parent_path();
    }
}

} // namespace

fs::path findAssetRoot(const fs::path& executable) {
    fs::path root = searchUpwards(fs::current_path());
    if (root.empty()) root = searchUpwards(fs::absolute(executable).parent_path());
    if (root.empty()) throw std::runtime_error("Cannot find the shaders folder; run from the project folder");
    return root;
}

} // namespace skele
