cmake_minimum_required(VERSION 3.18)
project(noki C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(ENGINE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../engine")

set(ENGINE_CORE_SOURCES
        "${ENGINE_DIR}/src/slm_arena.c"
        "${ENGINE_DIR}/src/slm_pool.c"
        "${ENGINE_DIR}/src/slm_kernels.c"
        "${ENGINE_DIR}/src/slm_tokenizer.c"
        "${ENGINE_DIR}/src/slm_loader.c"
        "${ENGINE_DIR}/src/slm_forward.c"
        "${ENGINE_DIR}/src/slm_sampler.c"
        "${ENGINE_DIR}/src/slm_chat.c")

add_library(noki SHARED
        ${ENGINE_CORE_SOURCES}
        jni_bridge.c)

target_include_directories(noki PRIVATE
        "${ENGINE_DIR}/include"
        "${ENGINE_DIR}/src")

target_compile_definitions(noki PRIVATE FILE_OFFSET_BITS=64)

target_compile_options(noki PRIVATE
        -O3
        -fno-fast-math
        -ffp-contract=fast
        -Wall
        -Wextra
        -Wno-unused-parameter)

if(ANDROID_ABI STREQUAL "armeabi-v7a")
    # armeabi-v7a — только softfp ABI. Никакого -mfloat-abi=hard!
    target_compile_options(noki PRIVATE -mfpu=neon-vfpv4 -mcpu=cortex-a7 -mfloat-abi=softfp)
    target_compile_definitions(noki PRIVATE ANDROID_ARM_NEON=1)
endif()

find_package(Threads REQUIRED)
target_link_libraries(noki PRIVATE log m Threads::Threads)

# Консольный ARM-тест NEON для adb shell /data/local/tmp/test_kernels.
# Собирается отдельной CMake-целью, в APK не входит.
add_executable(slm_chat
        ${ENGINE_CORE_SOURCES}
        "${ENGINE_DIR}/src/slm_chat_cli.c")
target_include_directories(slm_chat PRIVATE
        "${ENGINE_DIR}/include"
        "${ENGINE_DIR}/src")
target_compile_definitions(slm_chat PRIVATE FILE_OFFSET_BITS=64)
target_compile_options(slm_chat PRIVATE
        -O3
        -fno-fast-math
        -ffp-contract=fast
        -Wall
        -Wextra
        -Wno-unused-parameter)
if(ANDROID_ABI STREQUAL "armeabi-v7a")
    target_compile_options(slm_chat PRIVATE -mfpu=neon-vfpv4 -mcpu=cortex-a7 -mfloat-abi=softfp)
    target_compile_definitions(slm_chat PRIVATE ANDROID_ARM_NEON=1)
endif()
target_link_libraries(slm_chat PRIVATE m Threads::Threads)

add_executable(test_kernels
        "${ENGINE_DIR}/tests/test_kernels.c"
        "${ENGINE_DIR}/src/slm_kernels.c")
target_include_directories(test_kernels PRIVATE
        "${ENGINE_DIR}/include"
        "${ENGINE_DIR}/src")
target_compile_definitions(test_kernels PRIVATE FILE_OFFSET_BITS=64)
target_compile_options(test_kernels PRIVATE
        -O3
        -fno-fast-math
        -ffp-contract=fast
        -Wall
        -Wextra
        -Wno-unused-parameter)
if(ANDROID_ABI STREQUAL "armeabi-v7a")
    target_compile_options(test_kernels PRIVATE -mfpu=neon-vfpv4 -mcpu=cortex-a7 -mfloat-abi=softfp)
    target_compile_definitions(test_kernels PRIVATE ANDROID_ARM_NEON=1)
endif()
target_link_libraries(test_kernels PRIVATE m)