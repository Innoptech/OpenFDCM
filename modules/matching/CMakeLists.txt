message(STATUS "Adding openfdcm::matching module")

#-------------------------------------------------------------------------------
# CMAKE OPTIONS
#-------------------------------------------------------------------------------
# No options yet

#-------------------------------------------------------------------------------
# CMAKE VARIABLES
#-------------------------------------------------------------------------------
#

#-------------------------------------------------------------------------------
# Ensure requirements
#-------------------------------------------------------------------------------
if (NOT TARGET openfdcm::core)
    message( FATAL_ERROR "openfdcm::core could not be found")
endif()
if (NOT TARGET threadpool)
    message( FATAL_ERROR "threadpool could not be found")
endif()

#-------------------------------------------------------------------------------
# CMAKE CONFIGURATIONS
#-------------------------------------------------------------------------------
# No Config yet

#-------------------------------------------------------------------------------
# Build lib
#-------------------------------------------------------------------------------
file(GLOB_RECURSE src_files src/*.cpp)
if(NOT OPENFDCM_BUILD_CUDA)
    list(FILTER src_files EXCLUDE REGEX "(dt3gpu|edgemaskgpu)\\.cpp$")
endif()
add_library(openfdcm_matching SHARED ${src_files})
target_link_libraries(openfdcm_matching openfdcm::core threadpool)
target_include_directories(openfdcm_matching PUBLIC include/)

if(OPENFDCM_BUILD_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_sources(openfdcm_matching PRIVATE
            src/featuremaps/dt3gpu_kernels.cu
            src/featuremaps/edgemaskgpu_kernels.cu)
    target_link_libraries(openfdcm_matching CUDA::cudart)
    target_compile_definitions(openfdcm_matching PUBLIC OPENFDCM_HAS_CUDA=1)
    set_target_properties(openfdcm_matching PROPERTIES
            CUDA_STANDARD 20
            CUDA_STANDARD_REQUIRED ON
            CUDA_EXTENSIONS OFF)
endif()

add_library(openfdcm::matching ALIAS openfdcm_matching)
