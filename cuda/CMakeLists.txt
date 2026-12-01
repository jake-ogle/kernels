cmake_minimum_required(VERSION 3.24)
project(cuda_kernels LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Default to the locally attached GPU architecture if not explicitly set.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

add_library(cuda_utils INTERFACE)
target_include_directories(cuda_utils INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

function(add_cuda_kernel target_name source_file)
    add_executable(${target_name} ${source_file})
    target_link_libraries(${target_name} PRIVATE cuda_utils)
    target_compile_options(${target_name} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo>
    )
endfunction()

# Register kernels here
add_cuda_kernel(01_vector_add kernels/01_vector_add.cu)
add_cuda_kernel(02_matmul_tiled kernels/02_matmul_tiled.cu)
