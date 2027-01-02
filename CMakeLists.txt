cmake_minimum_required(VERSION 3.16)
project(computational_materials_learning LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

enable_testing()
find_package(MPI REQUIRED COMPONENTS CXX)

add_executable(hello cpp_foundations/hello.cpp)
add_executable(diffusivity cpp_foundations/diffusivity.cpp)
add_executable(diagnostic_exercise cpp_foundations/diagnostic_exercise.cpp)
target_compile_options(diagnostic_exercise PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)
target_link_options(diagnostic_exercise PRIVATE
    -fsanitize=address,undefined
)
add_library(arrhenius STATIC
    include/arrhenius.hpp
    src/arrhenius.cpp
)
########################################Diagnostic Exercise 2#################################
add_executable(diagnostic_exercise_new src/diagnostic_exercise.cpp)
target_compile_options(diagnostic_exercise_new PRIVATE
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)
target_link_options(diagnostic_exercise_new PRIVATE
    -fsanitize=address,undefined
)
target_include_directories(arrhenius PUBLIC /home/pushkar/computational_materials_learning/include)
target_link_libraries(diagnostic_exercise_new PRIVATE arrhenius)
############################Monotonicity Test########################################
add_executable(monotonicity_test src/monotonicity_test.cpp)
target_compile_options(monotonicity_test PRIVATE
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)
target_link_options(monotonicity_test PRIVATE
    -fsanitize=address,undefined
)
target_include_directories(arrhenius PUBLIC /home/pushkar/computational_materials_learning/include)
target_link_libraries(monotonicity_test PRIVATE arrhenius)

############################Arrhenius Test########################################
add_executable(arrhenius_test src/arrhenius_test.cpp)
target_compile_options(monotonicity_test PRIVATE
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)
target_link_options(arrhenius_test PRIVATE
    -fsanitize=address,undefined
)
target_include_directories(arrhenius PUBLIC /home/pushkar/computational_materials_learning/include)
target_link_libraries(arrhenius_test PRIVATE arrhenius)
###############################Adding Tests########################################
add_test(
    NAME unit_test_1
    COMMAND ./diagnostic_exercise_new
)
add_test(
    NAME unit_test_2
    COMMAND ./arrhenius_test
)
##################################Adding Doxygen for Docs######################################
find_package(Doxygen REQUIRED)
if(DOXYGEN_FOUND)
    add_custom_target(docs
        COMMAND ${DOXYGEN_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile.in"
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Generating API documentation with Doxygen"
        VERBATIM
    )
endif()
##################################Arrhenius Model Class Library and its tests######################################
add_library(arrhenius_model STATIC
    include/arrhenius_model.hpp
    src/arrhenius_model.cpp
)
target_link_libraries(arrhenius_model
    PRIVATE arrhenius
)
add_executable(arrhenius_model_test src/arrhenius_model_test.cpp)
target_compile_options(arrhenius_model_test PRIVATE
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)
target_link_options(arrhenius_model_test PRIVATE
    -fsanitize=address,undefined
)
target_include_directories(arrhenius_model PUBLIC /home/pushkar/computational_materials_learning/include)
target_link_libraries(arrhenius_model_test PRIVATE arrhenius_model)
add_test(
    NAME unit_test_3
    COMMAND ./arrhenius_model_test
)
#############Temperature Grid Library and its test######################################
add_library(temperature_grid STATIC
    src/temperature_grid.cpp
    include/temperature_grid.hpp
)
target_link_libraries(temperature_grid
    PRIVATE arrhenius
)
add_executable(temperature_grid_test src/temperature_grid_test.cpp)
target_compile_options(temperature_grid_test PRIVATE
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)
target_link_options(temperature_grid_test PRIVATE
    -fsanitize=address,undefined
)
target_include_directories(temperature_grid PUBLIC /home/pushkar/computational_materials_learning/include)
target_link_libraries(temperature_grid_test PRIVATE temperature_grid)
add_test(
    NAME unit_test_4
    COMMAND ./temperature_grid_test
)
#####################################Scientific Workspace and its tests##############################################
add_library(scientific_workspace STATIC
    src/scientific_workspace.cpp
    include/scientific_workspace.hpp
)

target_include_directories(
    scientific_workspace
    PUBLIC
    /home/pushkar/computational_materials_learning/include
)

add_executable(
    scientific_workspace_test
    src/scientific_workspace_test.cpp
)


target_link_libraries(
    scientific_workspace_test
    PRIVATE
    scientific_workspace arrhenius
)

add_test(
    NAME unit_test_5
    COMMAND scientific_workspace_test
)
#####################################Adding DocTest through FetchContent Mechanism################################################
include(FetchContent)

FetchContent_Declare(
    doctest
    GIT_REPOSITORY https://github.com/doctest/doctest.git
    GIT_TAG v2.4.12
)

FetchContent_MakeAvailable(doctest)

add_executable(
    scientific_workspace_doctest
    tests/scientific_workspace_doctest.cpp
)
target_compile_options(scientific_workspace_doctest PRIVATE
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)

target_link_libraries(
    scientific_workspace_doctest
    PRIVATE
    scientific_workspace
    doctest::doctest
)

target_link_options(scientific_workspace_doctest PRIVATE
    -fsanitize=address,undefined
)

add_test(
    NAME scientific_workspace_doctest
    COMMAND scientific_workspace_doctest
)
#################################################Adding workspace_algorithms_doctest to calculate sum##############################
add_executable(workspace_algorithms_doctest tests/workspace_algorithms_doctest.cpp)
target_link_libraries(workspace_algorithms_doctest PRIVATE scientific_workspace doctest::doctest)
target_compile_options(workspace_algorithms_doctest PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
target_link_options(workspace_algorithms_doctest PRIVATE -fsanitize=address,undefined)
add_test(NAME workspace_algorithms_doctest COMMAND workspace_algorithms_doctest)

#################################################Adding Benchmark Test for count_if template function##############################
add_executable(count_if_benchmark benchmarks/count_if_benchmark.cpp)
target_link_libraries(count_if_benchmark PRIVATE scientific_workspace)
target_include_directories(count_if_benchmark PRIVATE /home/pushkar/computational_materials_learning/include)
target_compile_options(count_if_benchmark PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
target_link_options(count_if_benchmark PRIVATE -fsanitize=address,undefined)
#################################################Adding File Writing Example##############################
add_executable(write_temperature_csv examples/write_temperature_csv.cpp)
target_link_libraries(write_temperature_csv PRIVATE scientific_workspace)
target_include_directories(write_temperature_csv PRIVATE /home/pushkar/computational_materials_learning/include)
#################################################Adding File Tests for I/O Operations##############################
add_executable(workspace_io_doctest tests/workspace_io_doctest.cpp)
target_link_libraries(workspace_io_doctest PRIVATE scientific_workspace doctest::doctest)
target_compile_options(workspace_io_doctest PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
target_link_options(workspace_io_doctest PRIVATE -fsanitize=address,undefined)
add_test(NAME workspace_io_doctest COMMAND workspace_io_doctest)
#################################################Writing Field Data to CSV##############################
add_executable(write_field_csv examples/write_field_csv.cpp)
target_link_libraries(write_field_csv PRIVATE scientific_workspace)
target_include_directories(write_field_csv PRIVATE /home/pushkar/computational_materials_learning/include)
#################################################Writing  2 Fields Data to CSV##############################
add_executable(write_two_fields_csv examples/write_two_fields_csv.cpp)
target_link_libraries(write_two_fields_csv PRIVATE scientific_workspace)
target_include_directories(write_two_fields_csv PRIVATE /home/pushkar/computational_materials_learning/include)
#################################################Benchmark for Scaling I/O Operations##############################

add_executable(
    write_field_csv_benchmark
    benchmarks/write_field_csv_benchmark.cpp
)

target_include_directories(
    write_field_csv_benchmark
    PRIVATE
    /home/pushkar/computational_materials_learning/include
)
##########################################Numerical Foundations Doctest########################################
add_executable(
    numerical_foundations_doctest
    tests/numerical_foundations_doctest.cpp
)
target_include_directories(numerical_foundations_doctest
    PRIVATE
    /home/pushkar/computational_materials_learning/include
)
target_link_libraries(
    numerical_foundations_doctest
    PRIVATE
    scientific_workspace
    doctest::doctest
)
target_link_libraries(
    numerical_foundations_doctest
    PRIVATE
    csr_matrix
    diffusion_1d
    tridiagonal_matrix
    csr_diagnostics
    jacobi_iteration
)

target_compile_options(
    numerical_foundations_doctest
    PRIVATE
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)
target_link_options(
    numerical_foundations_doctest
    PRIVATE
    -fsanitize=address,undefined
)
add_test(
    NAME numerical_foundations_doctest
    COMMAND numerical_foundations_doctest
)   
##############################################Numerical Foundations Example########################################
add_executable(
    floating_point_demo
    examples/floating_point_demo.cpp
)
##############################################Error Norm Example########################################
add_executable(
    error_norm_demo
    examples/error_norm_demo.cpp
)
target_include_directories(error_norm_demo
    PRIVATE
    /home/pushkar/computational_materials_learning/include
)
##################################################Day 45 Recall##############################################
add_executable(
    day_45_recall
    scratch/day45_norm_recall.cpp
)
##################################################Day 47  Stable L2##############################################
add_executable(
    day_47_l2
    scratch/day47_stable_l2.cpp
)
##################################################l2 Stability benchmark##############################################
add_executable(
    l2_stability_benchmark
    examples/l2_stability_benchmark.cpp
)
target_include_directories(l2_stability_benchmark
    PRIVATE
    /home/pushkar/computational_materials_learning/include
)
##################################################Conditioning Demo ##############################################
add_executable(
    conditioning_demo
    examples/conditioning_demo.cpp
)
target_include_directories(conditioning_demo
    PRIVATE
    /home/pushkar/computational_materials_learning/include
)
##################################################Matrix Conditioning Demo ##############################################
add_executable(
    matrix_conditioning_demo
    examples/matrix_conditioning_demo.cpp
)
target_include_directories(matrix_conditioning_demo
    PRIVATE
    /home/pushkar/computational_materials_learning/include
)
##################################################Matrix Conditioning Sweep ##############################################
add_executable(
    matrix_conditioning_sweep
    examples/conditioning_sweep.cpp)
target_include_directories(matrix_conditioning_sweep
    PRIVATE
    /home/pushkar/computational_materials_learning/include
)
##################################################Matrix Conditioning Edge Cases ##############################################
add_executable(
    matrix_conditioning_edge_cases
    examples/matrix_conditioning_edge_cases.cpp
)
target_include_directories(matrix_conditioning_edge_cases
    PRIVATE
    /home/pushkar/computational_materials_learning/include
)
##################################################Linear System Sensitivity ##############################################
add_executable(
    linear_system_sensitivity
    examples/linear_system_sensitivity.cpp
)
target_include_directories(linear_system_sensitivity
    PRIVATE
    /home/pushkar/computational_materials_learning/include
)
##################################################Conditioning Benchmark ##############################################
add_executable(
    conditioning_benchmark
    examples/conditioning_benchmark.cpp
)
target_include_directories(conditioning_benchmark
    PRIVATE
    /home/pushkar/computational_materials_learning/include
)
##################################################CSR Matrix  ##############################################
add_library(
    csr_matrix
    src/csr_matrix.cpp
)

target_include_directories(
    csr_matrix
    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(
    csr_matrix
    PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
)
##################################################CSRMatrix Generation for 1D Diffusion ##############################################
add_library(
    diffusion_1d
    src/diffusion_1d.cpp
)
target_include_directories(diffusion_1d
    PRIVATE
    /home/pushkar/computational_materials_learning/include
)
target_compile_options(
    diffusion_1d
    PRIVATE
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)
target_link_options(
    diffusion_1d
    PRIVATE
    -fsanitize=address,undefined
)
target_link_libraries(
    diffusion_1d
    PRIVATE
    csr_matrix
    tridiagonal_matrix
    
)
##################################################Library Generation for CSR representation of Tridiagonal Matrix ##############################################
add_library(
    tridiagonal_matrix
    src/tridiagonal.cpp
)
target_include_directories(tridiagonal_matrix
    PRIVATE
    /home/pushkar/computational_materials_learning/include
)
target_compile_options(
    tridiagonal_matrix
    PRIVATE
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)
target_link_options(
    tridiagonal_matrix
    PRIVATE
    -fsanitize=address,undefined
)
target_link_libraries(
    tridiagonal_matrix
    PRIVATE
    csr_matrix
    diffusion_1d
)
##################################################Library Generation for CSR Diagnostics of Tridiagonal Matrix ##############################################
add_library(
    csr_diagnostics
    src/csr_diagnostics.cpp
    src/linear_solver_diagnostics.cpp

)
target_include_directories(csr_diagnostics
    PRIVATE
    /home/pushkar/computational_materials_learning/include
)
target_compile_options(
    csr_diagnostics
    PRIVATE
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)
target_link_options(
    csr_diagnostics
    PRIVATE
    -fsanitize=address,undefined
)
target_link_libraries(
    csr_diagnostics
    PRIVATE
    csr_matrix
    diffusion_1d
    tridiagonal_matrix
)
##################################################Benchmark for CSR Tridiagonal Matrix Vector Multiplication ##############################################
add_executable(
    benchmark_csr
    benchmarks/benchmark_csr_matvec.cpp
)
target_include_directories(benchmark_csr
    PRIVATE
    /home/pushkar/computational_materials_learning/include
)
target_compile_options(
    benchmark_csr
    PRIVATE
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)
target_link_options(
    benchmark_csr
    PRIVATE
    -fsanitize=address,undefined
)
target_link_libraries(
    benchmark_csr
    PRIVATE
    tridiagonal_matrix
)
##################################################Library Generation for Jacobi Iteration of Tridiagonal Matrix ##############################################
add_library(
    jacobi_iteration
    src/jacobi_iteration.cpp

)
target_include_directories(jacobi_iteration
    PRIVATE
    /home/pushkar/computational_materials_learning/include
)
target_compile_options(
    jacobi_iteration
    PRIVATE
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)
target_link_options(
    jacobi_iteration
    PRIVATE
    -fsanitize=address,undefined
)
target_link_libraries(
    jacobi_iteration
    PRIVATE
    csr_matrix
    diffusion_1d
    tridiagonal_matrix
    csr_diagnostics
)

##################################################Benchmark for Jacoobi Iteration Scaling ##############################################
add_executable(
    jacobi_scaling
    examples/jacobi_grid_benchmark.cpp
)
target_include_directories(jacobi_scaling
    PRIVATE
    /home/pushkar/computational_materials_learning/include
)
target_compile_options(
    jacobi_scaling
    PRIVATE
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)
target_link_options(
    jacobi_scaling
    PRIVATE
    -fsanitize=address,undefined
)
target_link_libraries(
    jacobi_scaling
    PRIVATE
    tridiagonal_matrix
    csr_matrix
    jacobi_iteration
)
##################################################
# Poisson 1D: CSR Operator Builder
##################################################

add_library(
    poisson_1d
    src/poisson_1d.cpp
)

target_include_directories(
    poisson_1d
    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(
    poisson_1d
    PUBLIC
    csr_matrix
    PRIVATE
    tridiagonal_matrix
)

target_compile_options(
    poisson_1d
    PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)

##################################################
# Poisson 1D: doctest
##################################################

add_executable(
    poisson_1d_test
    tests/test_poisson_1d.cpp
)

target_link_libraries(
    poisson_1d_test
    PRIVATE
    poisson_1d
    doctest::doctest
)

target_compile_options(
    poisson_1d_test
    PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)

target_link_options(
    poisson_1d_test
    PRIVATE
    -fsanitize=address,undefined
)

add_test(
    NAME poisson_1d_test
    COMMAND poisson_1d_test
)
##################################################
# Allen-Cahn 1D : Numerical Library
##################################################

add_library(
    AC_1d
    STATIC
    src/allen_cahn.cpp
)

target_include_directories(
    AC_1d
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

target_compile_options(
    AC_1d
    PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)

target_link_options(
    AC_1d
    INTERFACE
    -fsanitize=address,undefined
)

##################################################
# Allen-Cahn 1D : doctest
##################################################

add_executable(
    AC_1d_test
    tests/test_allen_cahn.cpp
)

target_link_libraries(
    AC_1d_test
    PRIVATE
    AC_1d
    doctest::doctest
)

target_compile_options(
    AC_1d_test
    PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)

target_link_options(
    AC_1d_test
    PRIVATE
    -fsanitize=address,undefined
)

add_test(
    NAME AC_1d_test
    COMMAND AC_1d_test
)
##################################################
# Cahn-Hilliard 1D : Numerical Library
##################################################

add_library(
    CH_1d
    STATIC
    src/cahn_hilliard.cpp
)

target_include_directories(
    CH_1d
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

target_compile_options(
    CH_1d
    PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)

target_link_options(
    CH_1d
    INTERFACE
    -fsanitize=address,undefined
)

##################################################
# Cahn-Hilliard 1D : doctest
##################################################

add_executable(
    CH_1d_test
    tests/test_cahn_hilliard.cpp
)

target_link_libraries(
    CH_1d_test
    PRIVATE
    CH_1d
    scientific_workspace
    doctest::doctest
)

target_compile_options(
    CH_1d_test
    PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)

target_link_options(
    CH_1d_test
    PRIVATE
    -fsanitize=address,undefined
)

add_test(
    NAME CH_1d_test
    COMMAND CH_1d_test
)
##################################################
# Coupled Cahn Hilliard Allen Cahn Library
##################################################

add_library(coupled_phasefield
    src/coupled_phasefield.cpp
)

target_include_directories(coupled_phasefield PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(coupled_phasefield PUBLIC cxx_std_17)

##################################################
# Coupled Cahn Hilliard Allen Cahn  : doctest
##################################################
add_executable(test_coupled_phasefield
    tests/test_coupled_phasefield.cpp
)

target_link_libraries(test_coupled_phasefield PRIVATE
    coupled_phasefield
    doctest::doctest
)

# Register with CTest
add_test(
    NAME coupled_phasefield_test
    COMMAND test_coupled_phasefield
)
############################################################
# Coupled Cahn Hilliard Allen Cahn  : Python C++ Equivalence
############################################################

add_executable(coupled_equivalence
    examples/coupled_equivalence.cpp
)

target_link_libraries(coupled_equivalence PRIVATE coupled_phasefield)

target_compile_options(coupled_equivalence PRIVATE -Wall -Wextra -Wpedantic -Wconversion -fsanitize=address,undefined -fno-omit-frame-pointer)

target_link_options(coupled_equivalence PRIVATE -fsanitize=address,undefined)

# ============================================================================
# Week 20 - Day 134 : MPI Fundamentals
# ============================================================================

add_executable(
    day134_hello_mpi
    mpi/week20/day134/hello_mpi.cpp)

target_link_libraries(
    day134_hello_mpi
    PRIVATE MPI::MPI_CXX
)

add_executable(
    day134_local_work
    mpi/week20/day134/local_work.cpp
)

target_link_libraries(
    day134_local_work
    PRIVATE MPI::MPI_CXX
)
add_executable(
    test_day134_rank_info
    mpi/week20/day134/test_rank_info.cpp
)

target_link_libraries(
    test_day134_rank_info
    PRIVATE doctest::doctest
)
add_test(
    NAME Day134_RankDistribution
    COMMAND test_day134_rank_info
)

add_test(
    NAME Day134_MPI_LocalWork
    COMMAND
        ${MPIEXEC_EXECUTABLE}
        ${MPIEXEC_NUMPROC_FLAG} 2
        ${MPIEXEC_PREFLAGS}
        $<TARGET_FILE:day134_local_work>
        ${MPIEXEC_POSTFLAGS}
)

set_tests_properties(
    Day134_MPI_LocalWork
    PROPERTIES
    TIMEOUT 30
    PROCESSORS 2
)

# =========================================================================
# Week 20 - Day 135 : MPI Point to Point Communication
# =========================================================================
add_executable(
    day135_point_to_point
    mpi/week20/day135/point_to_point.cpp
    )

target_link_libraries(
    day135_point_to_point
    PRIVATE MPI::MPI_CXX
)

add_executable(
    day135_boundary_exchange
    mpi/week20/day135/boundary_exchange.cpp
)

target_link_libraries(
    day135_boundary_exchange
    PRIVATE MPI::MPI_CXX
)

add_executable(
    test_day135_neighbours
    mpi/week20/day135/test_neighbours.cpp
)

target_link_libraries(
    test_day135_neighbours
    PRIVATE doctest::doctest
)

add_test(
    NAME Day135_Neighbours
    COMMAND test_day135_neighbours
)

foreach(np IN ITEMS 1 2 4)

    add_test(
        NAME Day135_Exchange_${np}Ranks
        COMMAND
            ${MPIEXEC_EXECUTABLE}
            ${MPIEXEC_NUMPROC_FLAG} ${np}
            ${MPIEXEC_PREFLAGS}
            $<TARGET_FILE:day135_boundary_exchange>
            ${MPIEXEC_POSTFLAGS}
    )

    set_tests_properties(
        Day135_Exchange_${np}Ranks
        PROPERTIES
        TIMEOUT 30
        PROCESSORS ${np}
    )

endforeach()

# =====================================================================
# Week 20 - Day 136 : MPI Collective Communication
# =====================================================================

add_executable(
    day136_collective_energy
    mpi/week20/day136/collective_energy.cpp)

target_link_libraries(
    day136_collective_energy
    PRIVATE MPI::MPI_CXX
)

add_executable(
    test_day136_free_energy
    mpi/week20/day136/test_free_energy.cpp
)

target_link_libraries(
    test_day136_free_energy
    PRIVATE MPI::MPI_CXX
)

target_link_libraries(
    test_day136_free_energy
    PRIVATE doctest::doctest
)

add_test(
    NAME Day136_FreeEnergy
    COMMAND test_day136_free_energy
)

foreach(np IN ITEMS 1 2 3 4)

    add_test(
        NAME Day136_Collective_${np}Ranks
        COMMAND
            ${MPIEXEC_EXECUTABLE}
            ${MPIEXEC_NUMPROC_FLAG} ${np}
            ${MPIEXEC_PREFLAGS}
            $<TARGET_FILE:day136_collective_energy>
            ${MPIEXEC_POSTFLAGS}
    )

    set_tests_properties(
        Day136_Collective_${np}Ranks
        PROPERTIES
        TIMEOUT 30
        PROCESSORS ${np}
    )
endforeach()

# ==========================================================================
# Week 20 - Day 137 : MPI Domain Decomposition
# ==========================================================================

add_executable(
    day137_distributed_field
    mpi/week20/day137/distributed_field.cpp
)

target_link_libraries(
    day137_distributed_field
    PRIVATE MPI::MPI_CXX
)

add_executable(
    test_day137_decomposition
    mpi/week20/day137/test_decomposition.cpp
)

add_test(
    NAME Day137_Decompostion
    COMMAND test_day137_decomposition
)

target_link_libraries(
    test_day137_decomposition
    PRIVATE doctest::doctest
)

foreach(np IN ITEMS 1 2 3 4)
    foreach(n IN ITEMS 3 17)
        add_test(
            NAME Day137_N${n}_P${np}
            COMMAND
                ${MPIEXEC_EXECUTABLE}
                ${MPIEXEC_NUMPROC_FLAG} ${np}
                ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:day137_distributed_field>
                ${MPIEXEC_POSTFLAGS}
                ${n}
        )
        set_tests_properties(
            Day137_N${n}_P${np}
            PROPERTIES
            TIMEOUT 30
            PROCESSORS ${np}
        )
    endforeach()
endforeach()

# =========================================================
# Week 20 - Day 138: Nonblocking MPI diffusion
# =========================================================

add_executable(
    day138_nonblocking_diffusion
    mpi/week20/day138/nonblocking_diffusion.cpp
)

target_link_libraries(
    day138_nonblocking_diffusion
    PRIVATE MPI::MPI_CXX
)

add_executable(
    test_day138_diffusion
    mpi/week20/day138/test_diffusion.cpp
)

target_link_libraries(
    test_day138_diffusion
    PRIVATE doctest::doctest
)

add_test(
    NAME Day138_DiffusionKernel
    COMMAND test_day138_diffusion
)

foreach(np IN ITEMS 1 2 3 4)

    add_test(
        NAME Day138_MPI_${np}Ranks
        COMMAND
            ${MPIEXEC_EXECUTABLE}
            ${MPIEXEC_NUMPROC_FLAG} ${np}
            ${MPIEXEC_PREFLAGS}
            $<TARGET_FILE:day138_nonblocking_diffusion>
            ${MPIEXEC_POSTFLAGS}
    )

    set_tests_properties(
        Day138_MPI_${np}Ranks
        PROPERTIES
        TIMEOUT 30
        PROCESSORS ${np}
    )

endforeach()
# =========================================================
# Week 20 - Day 139: MPI performance benchmarking
# =========================================================

add_executable(
    day139_benchmark
    mpi/week20/day139/benchmark.cpp
)

target_link_libraries(
    day139_benchmark
    PRIVATE MPI::MPI_CXX
)

add_executable(
    test_day139_halo
    mpi/week20/day139/test_halo_exchange.cpp
)

target_link_libraries(
    test_day139_halo
    PRIVATE MPI::MPI_CXX doctest::doctest
)

foreach(np IN ITEMS 1 2 3 4)

    add_test(
        NAME Day139_Halo_${np}Ranks
        COMMAND
            ${MPIEXEC_EXECUTABLE}
            ${MPIEXEC_NUMPROC_FLAG} ${np}
            ${MPIEXEC_PREFLAGS}
            $<TARGET_FILE:test_day139_halo>
            ${MPIEXEC_POSTFLAGS}
    )

    set_tests_properties(
        Day139_Halo_${np}Ranks
        PROPERTIES
        TIMEOUT 30
        PROCESSORS ${np}
    )

endforeach()