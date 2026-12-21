cmake_minimum_required(VERSION 3.21)
project(p100_kit VERSION 0.2.0 LANGUAGES CXX)

option(P100_KIT_BUILD_TESTS "Build standalone Tesla P100 (sm_60) CUDA verification tests" OFF)
option(P100_KIT_BUILD_BENCH "Build standalone Tesla P100 (sm_60) CUDA microbenchmarks" OFF)
option(P100_KIT_L1_GLOBAL "Enable -Xptxas=-dlcm=ca for sm_60 global loads in tests/bench" OFF)

add_library(p100_kit INTERFACE)
add_library(p100::kit ALIAS p100_kit)

target_include_directories(p100_kit INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(p100_kit INTERFACE cxx_std_20)

if(P100_KIT_BUILD_TESTS OR P100_KIT_BUILD_BENCH)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES "60" CACHE STRING "Real Pascal GP100 (sm_60) target architecture" FORCE)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    if(CUDAToolkit_VERSION_MAJOR GREATER_EQUAL 13)
        message(FATAL_ERROR "CUDA 13+ dropped sm_60 (Pascal GP100) support. Use CUDA 12.x (tested: CUDA 12.9).")
    endif()
endif()

set(_p100_cuda_flags -use_fast_math)
if(P100_KIT_L1_GLOBAL)
    list(APPEND _p100_cuda_flags -Xptxas=-dlcm=ca)
endif()

if(P100_KIT_BUILD_TESTS)
    enable_testing()
    foreach(t test_primitives test_gemm_epilogue test_gguf_xmad_mmvq test_planar_hfma2 test_hfma2_attn test_gguf_iq_xmad test_q8_inplace_and_q4_df2)
        add_executable(p100_${t} tests/${t}.cu)
        set_target_properties(p100_${t} PROPERTIES
            CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
            CUDA_STANDARD 20
            CUDA_STANDARD_REQUIRED ON
        )
        target_link_libraries(p100_${t} PRIVATE p100::kit CUDA::cudart)
        target_compile_options(p100_${t} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:${_p100_cuda_flags} -Xcompiler=-Wall,-Wextra -Xptxas=-v>
        )
        add_test(NAME p100_${t} COMMAND p100_${t})
    endforeach()
endif()

if(P100_KIT_BUILD_BENCH)
    add_executable(p100_bench_kernels bench/bench_p100_kernels.cu)
    set_target_properties(p100_bench_kernels PROPERTIES
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
    )
    target_link_libraries(p100_bench_kernels PRIVATE p100::kit CUDA::cudart)
    target_compile_options(p100_bench_kernels PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:${_p100_cuda_flags} -Xcompiler=-Wall,-Wextra>
    )
endif()
