#include "assets/AssetPaths.h"

#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace skele {

namespace fs = std::filesystem;

namespace {

fs::path executableDirectory() {
#ifdef _WIN32
    wchar_t path[MAX_PATH]{};
    const DWORD length = GetModuleFileNameW(nullptr, path, MAX_PATH);
    if (length > 0 && length < MAX_PATH) return fs::path(path).parent_path();
#else
    std::error_code error;
    const fs::path path = fs::read_symlink("/proc/self/exe", error);
    if (!error) return path.parent_path();
#endif
    return fs::current_path();
}

// Returns an empty path if no parent folder matches.
fs::path searchUpwards(fs::path directory) {
    while (true) {
        if (fs::is_directory(directory / "models")) return directory / "models";
        if (directory == directory.parent_path()) return {};
        directory = directory.parent_path();
    }
}

} // namespace

fs::path shaderDirectory() {
    return executableDirectory() / "shaders";
}

fs::path fontPath() {
    return executableDirectory() / "assets" / "fonts" / "FiraSans-Regular.ttf";
}

fs::path textureCacheDirectory() {
    return executableDirectory() / "texture_cache";
}

fs::path findModelDirectory() {
    fs::path models = searchUpwards(fs::current_path());
    if (models.empty()) models = searchUpwards(executableDirectory());
    if (models.empty()) throw std::runtime_error("Cannot find the models folder; run from the project folder");
    return models;
}

} // namespace skele
