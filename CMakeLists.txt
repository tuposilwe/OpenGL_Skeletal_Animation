cmake_minimum_required(VERSION 3.20)
project(Skele LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Vulkan headers, loader, glm, VMA and glslc all come from the Vulkan SDK.
find_package(Vulkan REQUIRED COMPONENTS glslc)

set(GLFW_ROOT "C:/GL/glfw-3.4.bin.WIN64" CACHE PATH "GLFW binary package")

if(MSVC)
  set(GLFW_LIB "${GLFW_ROOT}/lib-vc2022/glfw3dll.lib")
  set(GLFW_DLL "${GLFW_ROOT}/lib-vc2022/glfw3.dll")
else()
  set(GLFW_LIB "${GLFW_ROOT}/lib-mingw-w64/libglfw3.a")
endif()

# Assimp is built from source: the prebuilt Windows package is MSVC-only and
# its C++ API cannot be linked from MinGW. Only the FBX importer is needed.
include(FetchContent)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(ASSIMP_BUILD_ALL_IMPORTERS_BY_DEFAULT OFF CACHE BOOL "" FORCE)
set(ASSIMP_BUILD_ALL_EXPORTERS_BY_DEFAULT OFF CACHE BOOL "" FORCE)
set(ASSIMP_BUILD_FBX_IMPORTER ON CACHE BOOL "" FORCE)
set(ASSIMP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(ASSIMP_BUILD_ASSIMP_TOOLS OFF CACHE BOOL "" FORCE)
set(ASSIMP_BUILD_ZLIB ON CACHE BOOL "" FORCE)
set(ASSIMP_INSTALL OFF CACHE BOOL "" FORCE)
set(ASSIMP_WARNINGS_AS_ERRORS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(assimp
  GIT_REPOSITORY https://github.com/assimp/assimp.git
  GIT_TAG        v6.0.6
  GIT_SHALLOW    TRUE)
FetchContent_Declare(vk_bootstrap
  GIT_REPOSITORY https://github.com/charles-lunarg/vk-bootstrap.git
  GIT_TAG        v1.4.321
  GIT_SHALLOW    TRUE)
FetchContent_MakeAvailable(assimp vk_bootstrap)

# SYSTEM hides warnings from third-party code.
set(THIRD_PARTY_INCLUDES ${Vulkan_INCLUDE_DIRS} "${GLFW_ROOT}/include" "${CMAKE_SOURCE_DIR}/third_party/stb")

function(skele_configure_target target)
  target_include_directories(${target} PRIVATE src)
  target_include_directories(${target} SYSTEM PRIVATE ${THIRD_PARTY_INCLUDES})
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4)
  else()
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)
  endif()
  if(MINGW)
    target_link_options(${target} PRIVATE -static)
  endif()
endfunction()

# Writes build/compile_commands.json, which editors read for include paths.
# Editors cannot follow MinGW's response files, so paths go on the command line.
set(CMAKE_CXX_USE_RESPONSE_FILE_FOR_INCLUDES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_executable(Skele
  src/main.cpp
  src/animation/AnimationClip.cpp
  src/animation/Animator.cpp
  src/animation/InPlaceTurn.cpp
  src/animation/MovementAnimation.cpp
  src/app/Application.cpp
  src/app/Window.cpp
  src/assets/AssetPaths.cpp
  src/assets/CompressedImage.cpp
  src/assets/Image.cpp
  src/assets/ModelLoader.cpp
  src/assets/TextureCache.cpp
  src/renderer/Buffer.cpp
  src/renderer/Font.cpp
  src/renderer/GpuImage.cpp
  src/renderer/Pipeline.cpp
  src/renderer/Renderer.cpp
  src/renderer/Swapchain.cpp
  src/renderer/TextOverlay.cpp
  src/renderer/Texture.cpp
  src/renderer/VmaImpl.cpp
  src/renderer/VulkanContext.cpp
  src/scene/Camera.cpp
  src/scene/Character.cpp)
skele_configure_target(Skele)
target_link_libraries(Skele PRIVATE assimp::assimp vk-bootstrap::vk-bootstrap Vulkan::Vulkan "${GLFW_LIB}")
# glm must be told that Vulkan's depth range is 0 to 1.
target_compile_definitions(Skele PRIVATE GLM_FORCE_DEPTH_ZERO_TO_ONE)

# Each shader is compiled to shaders/<name>.spv next to the executable.
set(SHADER_BINARIES)
foreach(shader skinned.vert skinned.frag text.vert text.frag)
  set(output "${CMAKE_BINARY_DIR}/shaders/${shader}.spv")
  add_custom_command(OUTPUT "${output}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shaders"
    COMMAND Vulkan::glslc --target-env=vulkan1.3 -O "${CMAKE_SOURCE_DIR}/shaders/${shader}" -o "${output}"
    DEPENDS "${CMAKE_SOURCE_DIR}/shaders/${shader}"
    COMMENT "Compiling shader ${shader}")
  list(APPEND SHADER_BINARIES "${output}")
endforeach()
add_custom_target(shaders DEPENDS ${SHADER_BINARIES})
add_dependencies(Skele shaders)

# The font also goes next to the executable.
configure_file(assets/fonts/FiraSans-Regular.ttf assets/fonts/FiraSans-Regular.ttf COPYONLY)

if(MSVC)
  add_custom_command(TARGET Skele POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${GLFW_DLL}" "$<TARGET_FILE_DIR:Skele>")
endif()

# cmake --build build --target run
add_custom_target(run COMMAND Skele WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" USES_TERMINAL)

# ctest --test-dir build
option(SKELE_BUILD_TESTS "Build the unit tests" ON)
if(SKELE_BUILD_TESTS)
  enable_testing()
  add_executable(animation_tests
    tests/animation_tests.cpp
    src/animation/AnimationClip.cpp
    src/animation/Animator.cpp
    src/animation/InPlaceTurn.cpp
    src/animation/MovementAnimation.cpp
    src/scene/Character.cpp)
  skele_configure_target(animation_tests)
  add_test(NAME animation COMMAND animation_tests)

  add_executable(texture_tests
    tests/texture_tests.cpp
    src/assets/CompressedImage.cpp
    src/assets/Image.cpp
    src/assets/TextureCache.cpp)
  skele_configure_target(texture_tests)
  add_test(NAME texture COMMAND texture_tests)
endif()
