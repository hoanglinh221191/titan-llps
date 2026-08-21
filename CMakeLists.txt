cmake_minimum_required(VERSION 3.20)

project(titan_llps VERSION 1.0.0 LANGUAGES CXX)

include(CTest)

option(TITAN_LLPS_NATIVE_AVX2 "Build for AVX2/FMA-capable x86-64 CPUs" OFF)

set(TITAN_LLPS_SOURCES
    src/memory_utils.cpp
    src/titan_energy_decomposition.cpp
    src/titan_executor.cpp
    src/titan_gyration.cpp
    src/titan_llps.cpp
    src/titan_llps_async.cpp
    src/titan_llps_cluster.cpp
    src/titan_llps_cluster_dbscan.cpp
    src/titan_llps_cluster_dynamics.cpp
    src/titan_llps_cluster_export.cpp
    src/titan_llps_cluster_rna_compaction.cpp
    src/titan_llps_cluster_rna_information.cpp
    src/titan_llps_cluster_rna_topology.cpp
    src/titan_llps_contacts.cpp
    src/titan_llps_dynamics.cpp
    src/titan_llps_export.cpp
    src/titan_llps_paper.cpp
    src/titan_llps_stats.cpp)

add_library(titan_llps STATIC ${TITAN_LLPS_SOURCES})
add_library(TITAN::LLPS ALIAS titan_llps)

target_compile_features(titan_llps PUBLIC cxx_std_23)
target_include_directories(
  titan_llps
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
         $<INSTALL_INTERFACE:include/titan-llps>)
target_compile_definitions(
  titan_llps
  PRIVATE TITAN_BUILD_PROFILE_TOKEN=titan_llps
          TITAN_CXX23_FLOOR_CLANG20_GXX13=1
          TITAN_RUNTIME_DISPATCH_HOTSPOTS=1)

if(BUILD_TESTING)
  target_compile_definitions(titan_llps PRIVATE TITAN_LLPS_TESTING=1)
endif()

if(MSVC)
  target_compile_options(titan_llps PRIVATE /W4 /permissive-)
  if(TITAN_LLPS_NATIVE_AVX2)
    target_compile_options(titan_llps PRIVATE /arch:AVX2)
  endif()
else()
  target_compile_options(titan_llps PRIVATE -Wall -Wextra -Wpedantic)
  if(TITAN_LLPS_NATIVE_AVX2)
    target_compile_options(titan_llps PRIVATE -mavx2 -mfma)
  endif()
endif()

if(BUILD_TESTING)
  function(titan_llps_add_test target source)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE TITAN::LLPS)
    target_compile_features(${target} PRIVATE cxx_std_23)
    target_compile_definitions(${target} PRIVATE TITAN_LLPS_TESTING=1)
    add_test(NAME ${target} COMMAND ${target})
  endfunction()

  titan_llps_add_test(llps_neighbor_grid_smoke
                      test/llps_neighbor_grid_smoke.cpp)
  titan_llps_add_test(llps_dense_msd_smoke test/llps_dense_msd_smoke.cpp)
  titan_llps_add_test(llps_paper_fractal_smoke
                      test/llps_paper_fractal_smoke.cpp)
  titan_llps_add_test(llps_paper_fractal_integration_smoke
                      test/llps_paper_fractal_integration_smoke.cpp)
endif()

include(GNUInstallDirs)
install(TARGETS titan_llps EXPORT titan_llps_targets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY src/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/titan-llps
        FILES_MATCHING PATTERN "*.h")
install(EXPORT titan_llps_targets NAMESPACE TITAN::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/titan-llps)
