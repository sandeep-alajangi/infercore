cmake_minimum_required(VERSION 3.24)
if(APPLE)
    project(infercore VERSION 0.1.0 LANGUAGES CXX OBJCXX)
else()
    project(infercore VERSION 0.1.0 LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(APPLE)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
endif()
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

# Compute backends library (Accelerate AMX/NEON + runtime-compiled Metal MSL GPU)
set(INFERCORE_BACKEND_SOURCES
    src/backends/cpu_backend.cpp
)
if(APPLE)
    list(APPEND INFERCORE_BACKEND_SOURCES src/backends/metal_backend.mm)
    set_source_files_properties(src/backends/metal_backend.mm PROPERTIES
        COMPILE_OPTIONS "-fobjc-arc;-Wno-gnu-zero-variadic-macro-arguments"
    )
endif()

add_library(infercore_backends STATIC ${INFERCORE_BACKEND_SOURCES})
target_link_libraries(infercore_backends PUBLIC infercore_core)
if(APPLE)
    target_link_libraries(infercore_backends PUBLIC
        "-framework Accelerate"
        "-framework Metal"
        "-framework Foundation"
    )
else()
    find_package(Threads REQUIRED)
    target_link_libraries(infercore_backends PUBLIC Threads::Threads)
endif()

# Memory management library (Paged KV-Cache + Radix-Tree Prefix Cache)
add_library(infercore_memory STATIC
    src/memory/kv_cache.cpp
    src/memory/radix_cache.cpp
)
target_link_libraries(infercore_memory PUBLIC infercore_core)

# Scheduler, Accelerated Engine, Speculative Decoder, Continuous Serving Runtime, Telemetry/Perfetto, and POSIX /inferz HTTP Server
add_library(infercore_runtime STATIC
    src/core/engine.cpp
    src/core/serving.cpp
    src/core/speculative.cpp
    src/profiler/telemetry.cpp
    src/scheduler/scheduler.cpp
    src/server/http_server.cpp
)
target_link_libraries(infercore_runtime PUBLIC infercore_memory infercore_backends)

# Production CLI & Benchmark binaries
add_executable(infercore_cli src/main_cli.cpp)
target_link_libraries(infercore_cli PRIVATE infercore_runtime)

add_executable(infercore_bench benchmarks/infercore_bench.cpp)
target_link_libraries(infercore_bench PRIVATE infercore_runtime)

add_executable(infercore_ext_bench benchmarks/infercore_ext_bench.cpp)
target_link_libraries(infercore_ext_bench PRIVATE infercore_runtime)

if(INFERCORE_BUILD_TESTS)
    enable_testing()

    add_executable(test_core tests/test_core.cpp)
    target_link_libraries(test_core PRIVATE infercore_core)
    add_test(NAME test_core COMMAND test_core)

    add_executable(test_kernels tests/test_kernels.cpp)
    target_link_libraries(test_kernels PRIVATE infercore_backends)
    add_test(NAME test_kernels COMMAND test_kernels)

    add_executable(test_kv_cache tests/test_kv_cache.cpp)
    target_link_libraries(test_kv_cache PRIVATE infercore_memory)
    add_test(NAME test_kv_cache COMMAND test_kv_cache)

    add_executable(test_radix_cache tests/test_radix_cache.cpp)
    target_link_libraries(test_radix_cache PRIVATE infercore_memory)
    add_test(NAME test_radix_cache COMMAND test_radix_cache)

    add_executable(test_scheduler_telemetry tests/test_scheduler_telemetry.cpp)
    target_link_libraries(test_scheduler_telemetry PRIVATE infercore_runtime)
    add_test(NAME test_scheduler_telemetry COMMAND test_scheduler_telemetry)

    add_executable(test_extensions tests/test_extensions.cpp)
    target_link_libraries(test_extensions PRIVATE infercore_runtime)
    add_test(NAME test_extensions COMMAND test_extensions)
endif()
