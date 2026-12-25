#include "app/Application.h"
#include "assets/AssetPaths.h"

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>

namespace {

// First choice, then the model that ships with the repository.
constexpr const char* kPreferredModel = "models/fun_boy.fbx";
constexpr const char* kBundledModel = "models/super_boy.fbx";

std::filesystem::path chooseModel(const std::filesystem::path& assetRoot, int argc, char** argv) {
    if (argc > 1) return argv[1];

    const auto preferred = assetRoot / kPreferredModel;
    if (std::filesystem::exists(preferred)) return preferred;

    std::cout << kPreferredModel << " not found, using " << kBundledModel << '\n';
    return assetRoot / kBundledModel;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto assetRoot = skele::findAssetRoot(argc > 0 ? argv[0] : "");
        skele::Application app(assetRoot, chooseModel(assetRoot, argc, argv));
        app.run();
        return EXIT_SUCCESS;
    }
    catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << std::endl;
        return EXIT_FAILURE;
    }
}
