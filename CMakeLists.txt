cmake_minimum_required(VERSION 3.20)
project(Skele LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Same locations the Visual Studio project uses; override with -D if needed.
# GLAD_ROOT/include also provides glm and stb.
set(GLAD_ROOT "C:/GL/GLAD" CACHE PATH "GLAD (plus glm and stb headers)")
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
FetchContent_MakeAvailable(assimp)

find_package(OpenGL REQUIRED)

# GLAD, glm, stb and GLFW headers; SYSTEM hides warnings from third-party code.
set(THIRD_PARTY_INCLUDES "${GLAD_ROOT}/include" "${GLFW_ROOT}/include")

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

add_executable(Skele
  src/main.cpp
  src/animation/AnimationClip.cpp
  src/animation/Animator.cpp
  src/app/Application.cpp
  src/app/Window.cpp
  src/assets/AssetPaths.cpp
  src/assets/ModelLoader.cpp
  src/graphics/Image.cpp
  src/graphics/Mesh.cpp
  src/graphics/Shader.cpp
  src/graphics/Texture.cpp
  src/scene/Camera.cpp
  src/scene/Character.cpp
  "${GLAD_ROOT}/src/glad.c")
skele_configure_target(Skele)
target_link_libraries(Skele PRIVATE assimp::assimp "${GLFW_LIB}" OpenGL::GL)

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
    src/animation/Animator.cpp)
  skele_configure_target(animation_tests)
  add_test(NAME animation COMMAND animation_tests)
endif()
