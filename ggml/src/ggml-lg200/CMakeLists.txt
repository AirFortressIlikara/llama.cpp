message(STATUS "Using LG200 backend (lggpu-rt KCD runtime)")

set(LGGPU_RT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../lggpu-rt" CACHE PATH "Path to lggpu-rt")
if (NOT EXISTS "${LGGPU_RT_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "lggpu-rt not found at LGGPU_RT_DIR=${LGGPU_RT_DIR}")
endif()

set(LGGPU_RT_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(LGGPU_RT_BUILD_TESTS  OFF CACHE BOOL "" FORCE)
add_subdirectory("${LGGPU_RT_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/lggpu-rt-build" EXCLUDE_FROM_ALL)

ggml_add_backend_library(ggml-lg200
    ggml-lg200.cpp
)

target_link_libraries(ggml-lg200 PRIVATE lggpu_blas lggpu_rt ${CMAKE_DL_LIBS})

if (GGML_OPENMP)
    find_package(OpenMP QUIET COMPONENTS CXX)
    if (TARGET OpenMP::OpenMP_CXX)
        target_link_libraries(ggml-lg200 PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()
