cmake_minimum_required(VERSION 3.16)
project(fvm_mesh_cpp VERSION 4.0.0 LANGUAGES CXX)

option(FVM_MESH_USE_ZLIB "Read deflate-compressed .npz files (needs zlib)" OFF)
option(FVM_MESH_BUILD_EXAMPLES "Build the examples" ON)
option(FVM_MESH_BUILD_TESTS "Build test_reader" ON)

# Header-only library:  target_link_libraries(my_solver PRIVATE fvm_mesh::fvm_mesh)
add_library(fvm_mesh INTERFACE)
add_library(fvm_mesh::fvm_mesh ALIAS fvm_mesh)
target_include_directories(fvm_mesh INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(fvm_mesh INTERFACE cxx_std_17)
if(FVM_MESH_USE_ZLIB)
  find_package(ZLIB REQUIRED)
  target_compile_definitions(fvm_mesh INTERFACE FVM_MESH_USE_ZLIB)
  target_link_libraries(fvm_mesh INTERFACE ZLIB::ZLIB)
endif()

install(DIRECTORY include/ DESTINATION include)
install(TARGETS fvm_mesh EXPORT fvm_meshTargets)
install(EXPORT fvm_meshTargets NAMESPACE fvm_mesh:: DESTINATION lib/cmake/fvm_mesh)

if(FVM_MESH_BUILD_EXAMPLES)
  add_executable(inspect_mesh examples/inspect_mesh.cpp)
  target_link_libraries(inspect_mesh PRIVATE fvm_mesh::fvm_mesh)
  find_package(MPI QUIET COMPONENTS CXX)
  if(MPI_CXX_FOUND)
    add_executable(halo_mpi examples/halo_mpi.cpp)
    target_link_libraries(halo_mpi PRIVATE fvm_mesh::fvm_mesh MPI::MPI_CXX)
  endif()
endif()

if(FVM_MESH_BUILD_TESTS)
  enable_testing()
  add_executable(test_reader tests/test_reader.cpp)
  target_link_libraries(test_reader PRIVATE fvm_mesh::fvm_mesh)
  # test_reader needs meshes and expected values produced by Python; the Python test-suite
  # (tests/core/test_cpp.py) generates them and runs this executable.
endif()
