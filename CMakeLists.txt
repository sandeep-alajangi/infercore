cmake_minimum_required(VERSION 3.24)
project(infercore VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(INFERCORE_ENABLE_ASAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(INFERCORE_ENABLE_TSAN "Enable ThreadSanitizer" OFF)
option(INFERCORE_NATIVE_OPT "Enable -O3 -mcpu=native/-march=native optimizations" OFF)
option(INFERCORE_BUILD_TESTS "Build infercore unit tests" ON)

# Common compiler warnings and sanitizer flags
add_library(infercore_warnings INTERFACE)
target_compile_options(infercore_warnings INTERFACE
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    -Wno-sign-conversion
    -Wno-unused-parameter
)

if(INFERCORE_ENABLE_ASAN AND INFERCORE_ENABLE_TSAN)
    message(FATAL_ERROR "Cannot enable ASan and TSan simultaneously.")
endif()

if(INFERCORE_ENABLE_ASAN)
    target_compile_options(infercore_warnings INTERFACE
        -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined
    )
    target_link_options(infercore_warnings INTERFACE
        -fsanitize=address,undefined
    )
elseif(INFERCORE_ENABLE_TSAN)
    target_compile_options(infercore_warnings INTERFACE
        -O1 -g -fno-omit-frame-pointer -fsanitize=thread
    )
    target_link_options(infercore_warnings INTERFACE
        -fsanitize=thread
    )
elseif(INFERCORE_NATIVE_OPT)
    if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
        target_compile_options(infercore_warnings INTERFACE -O3 -mcpu=native -fno-math-errno)
    else()
        target_compile_options(infercore_warnings INTERFACE -O3 -march=native -fno-math-errno)
    endif()
endif()

# Core library
add_library(infercore_core STATIC
    src/core/tensor.cpp
    src/core/json_min.cpp
    src/core/safetensors.cpp
    src/core/model_config.cpp
    src/core/transformer.cpp
)
target_include_directories(infercore_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(infercore_core PUBLIC infercore_warnings)

if(INFERCORE_BUILD_TESTS)
    enable_testing()

    add_executable(test_core tests/test_core.cpp)
    target_link_libraries(test_core PRIVATE infercore_core)
    add_test(NAME test_core COMMAND test_core)
endif()
