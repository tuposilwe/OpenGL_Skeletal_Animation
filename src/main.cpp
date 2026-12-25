#include "app/Application.h"
#include "assets/AssetPaths.h"

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

// The first one that exists is used; only the last ships with the repository.
constexpr const char* kDefaultModels[] = {"fun_boy3.fbx", "fun_boy.fbx", "super_boy.fbx"};

std::filesystem::path chooseModel(int argc, char** argv) {
    if (argc > 1) return argv[1];

    const auto directory = skele::findModelDirectory();
    for (const char* model : kDefaultModels) {
        if (std::filesystem::exists(directory / model)) return directory / model;
    }
    throw std::runtime_error("No default model found in " + directory.string());
}

} // namespace

int main(int argc, char** argv) {
    try {
        skele::Application app(chooseModel(argc, argv));
        app.run();
        return EXIT_SUCCESS;
    }
    catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << std::endl;
        return EXIT_FAILURE;
    }
}
