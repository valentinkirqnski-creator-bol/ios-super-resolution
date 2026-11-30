# PC (Windows / MinGW, Linux) build of the vendored RawLens engines in core/rawlens, on the
# desktop Vulkan driver: the same C++ and SPIR-V the iPhone runs through MoltenVK.
#   cmake -S tools/rawlens_pc -B build/rawlens_pc -G "MinGW Makefiles" -DVULKAN_INCLUDE=<dir with vulkan/vulkan.h>
#   cmake --build build/rawlens_pc
cmake_minimum_required(VERSION 3.22)
project(rawlens_pc C CXX)
set(RL "${CMAKE_CURRENT_SOURCE_DIR}/../../core/rawlens")
set(VULKAN_INCLUDE "" CACHE PATH "directory holding vulkan/vulkan.h")
if(WIN32)
  set(VULKAN_LIB "C:/Windows/System32/vulkan-1.dll" CACHE FILEPATH "Vulkan loader")
else()
  find_library(VULKAN_LIB vulkan REQUIRED)
endif()

add_library(rl_tinydng STATIC ${RL}/tinydng/tinydng_api.c ${RL}/tinydng/tinydng_io.c ${RL}/tinydng/tinydng_tiff.c
  ${RL}/tinydng/tinydng_dng.c ${RL}/tinydng/tinydng_codec.c ${RL}/tinydng/tinydng_write.c ${RL}/tinydng/tinydng_psd.c
  ${RL}/tinydng/tinydng_psd_write.c ${RL}/tinydng/tiny_dng_ljpeg92_v2.c)
target_include_directories(rl_tinydng PUBLIC ${RL}/tinydng)
target_compile_definitions(rl_tinydng PRIVATE TINYDNG_NO_ZIP TINYDNG_NO_BASELINE_JPEG TINYDNG_NO_PSD TINYDNG_DISABLE_THREADS)

add_library(rl_srp STATIC ${RL}/srp/srp_context.cpp ${RL}/srp/srp_pipeline.cpp ${RL}/srp/srp_fft.cpp ${RL}/srp/srp_dng.cpp)
target_include_directories(rl_srp PUBLIC ${RL}/srp ${VULKAN_INCLUDE})
target_compile_definitions(rl_srp PUBLIC VK_ENABLE_BETA_EXTENSIONS)
target_compile_features(rl_srp PUBLIC cxx_std_17)
target_compile_options(rl_srp PRIVATE -O3 -ffp-contract=off -fno-fast-math)
target_link_libraries(rl_srp PUBLIC rl_tinydng ${VULKAN_LIB})

file(GLOB LKRL_SRC ${RL}/lkrl/*.cpp)
add_library(rl_lkrl STATIC ${LKRL_SRC})
target_include_directories(rl_lkrl PUBLIC ${RL}/lkrl ${RL}/lkrl/gen)
target_compile_options(rl_lkrl PRIVATE -O3 -ffp-contract=off -fno-fast-math)
# Learned-prior weight files (desktop: read from disk; the app runs without a learned prior).
target_compile_definitions(rl_lkrl PRIVATE LKRL_DENOISER_DEFAULT_BIN="${RL}/lkrl/resources/denoiser.bin"
  LKRL_PRIOR_DEFAULT_BIN="${RL}/lkrl/resources/prior_v2.bin" LKRL_PRIOR_FB_DEFAULT_BIN="${RL}/lkrl/resources/prior_fb.bin")
target_link_libraries(rl_lkrl PUBLIC rl_srp)

add_executable(lkrl_full_run ${RL}/host/lkrl_full_run.cpp)
target_link_libraries(lkrl_full_run PRIVATE rl_lkrl -static)

# ---- MFSR (RawLens Wronski/IPOL multi-frame SR, C++ port of the sr-pipeline CLI) ------------
# core/rawlens/mfsr: plain C++ orchestration over the vendored srp layer; SPIR-V from
# tools/rawlens_pc/gen_mfsr_spv.sh in core/rawlens/srp/spv.
#   mfsr_run IN_DNG_DIR OUT.dng [--scale 2] [--masks DIR]
add_library(rl_mfsr STATIC ${RL}/mfsr/rawlens_mfsr.cpp ${RL}/mfsr/mfsr_cpu.cpp ${RL}/mfsr/mfsr_gpu.cpp)
target_include_directories(rl_mfsr PUBLIC ${RL}/mfsr)
target_compile_options(rl_mfsr PRIVATE -O3 -ffp-contract=off -fno-fast-math)
target_link_libraries(rl_mfsr PUBLIC rl_srp)
add_executable(mfsr_run mfsr_run.cpp)
target_compile_definitions(mfsr_run PRIVATE MFSR_SPV_DIR="${RL}/srp/spv")
target_link_libraries(mfsr_run PRIVATE rl_mfsr -static)
if(WIN32)
  target_link_libraries(mfsr_run PRIVATE psapi)
endif()
