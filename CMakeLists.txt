#
# CMakeLists.txt
#
# CMake file for programs using the multiGPU code. Compilation target definitions are organized by type, and then
# alphabetically. Please try to follow these guidelines when adding your target.
#
cmake_minimum_required(VERSION 3.15 FATAL_ERROR)

# Get the latest abbreviated commit hash of the working branch
execute_process(
        COMMAND git log -1 --format=%h
        WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}
        OUTPUT_VARIABLE GIT_HASH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        )

message(STATUS "Using git version ${GIT_HASH}")

set(BACKEND "cuda" CACHE STRING "Specify what API should be used in the backend. Possible choices are cuda, hip_nvidia (experimental!) and hip_amd (experimental!)")

# Determine the backend for GPU acceleration
if (BACKEND STREQUAL "cuda")
    set(USE_CUDA ON)
    add_definitions(-DUSE_CUDA)
    message(STATUS "Using CUDA backend")
    
elseif (BACKEND STREQUAL "hip_nvidia")
    set(USE_HIP_NVIDIA ON)
    set(USE_HIP ON)
    add_definitions(-DUSE_HIP_NVIDIA)
    add_definitions(-DUSE_HIP)
    message(STATUS "Using HIP backend for NVIDIA GPUs (Experimental!)")
    
elseif (BACKEND STREQUAL "hip_amd")
    set(USE_HIP_AMD ON)
    set(USE_HIP ON)
    add_definitions(-DUSE_HIP_AMD)
    add_definitions(-DUSE_HIP)
    message(STATUS "Using HIP backend for AMD GPUs. (Experimental!)")
    
else()
    # If the backend is not recognized, print an error message
    message(STATUS "Backend ${BACKEND} is not known!")
endif()



if (USE_CUDA)
    project(SIMULATeQCD LANGUAGES CXX CUDA)

    # Required by profiling targets using the default halo-depth template
    add_compile_definitions(MAXUSEDHALO=4)
elseif (USE_HIP_AMD)
    # This will hopefully work in the future
    # project(SIMULATeQCD LANGUAGES CXX HIP)
    project(SIMULATeQCD LANGUAGES CXX)
elseif (USE_HIP_NVIDIA)
    # This will hopefully work in the future
    # project(SIMULATeQCD LANGUAGES CXX HIP)
    project(SIMULATeQCD LANGUAGES CXX CUDA)
endif()

set(CMAKE_CXX_STANDARD 17)

find_package(MPI 3.1 REQUIRED)


set(SIMULATEQCD_INCLUDE_DIRS "${MPI_INCLUDE_PATH};$ENV{MPICH_DIR}/include")
set(SIMULATEQCD_LIBRARIES "${MPI_LIBRARIES}")

if (USE_CUDA OR USE_HIP_NVIDIA)
    include(CheckLanguage)
    check_language(CUDA)
    if (CMAKE_CUDA_COMPILER_LOADED)
        enable_language(CUDA)
    endif()
    set(CMAKE_CUDA17_STANDARD_COMPILE_OPTION "-std=c++17")
    set(CMAKE_CUDA17_EXTENSION_COMPILE_OPTION "-std=c++17")
    find_package(CUDAToolkit REQUIRED)
    set(SIMULATEQCD_INCLUDE_DIRS "${SIMULATEQCD_INCLUDE_DIRS};${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}")
    set(SIMULATEQCD_LIBRARIES "${SIMULATEQCD_LIBRARIES};${CUDA_LIBRARIES}")
endif()

if (USE_HIP)
    set(HIP_PATH "" CACHE STRING "Specify path to the HIP installation.")

    if(NOT HIP_PATH)
        set(HIP_PATH $ENV{HIP_PATH})
    endif()

    if(NOT HIP_PATH)
        message(FATAL_ERROR "No HIP_PATH set!")
    endif()

    #set(CMAKE_MODULE_PATH "${HIP_PATH}/hip/cmake" ${CMAKE_MODULE_PATH})
    enable_language(HIP)
    find_package(hipcub REQUIRED CONFIG PATHS "${HIP_PATH}/hipcub/")

    if(USE_HIP_AMD)
        find_package(rocprim REQUIRED CONFIG PATHS "${HIP_PATH}/rocprim")
        #find_package(rccl REQUIRED CONFIG PATHS "${HIP_PATH}/rccl")
    endif()
    set(HIP_INCLUDE_DIRS "${HIP_PATH}/include")
    set(SIMULATEQCD_INCLUDE_DIRS "${SIMULATEQCD_INCLUDE_DIRS};${HIP_INCLUDE_DIRS}")
    set(SIMULATEQCD_LIBRARIES "${SIMULATEQCD_LIBRARIES};${HIP_LIBRARIES}")
    message(STATUS "Using HIP_PATH ${HIP_PATH} with HIP_INCLUDE_DIRS: ${HIP_INCLUDE_DIRS} and HIP_INCLUDE_DIR: ${HIP_INCLUDE_DIR}")
endif()

include_directories(SYSTEM "${SIMULATEQCD_INCLUDE_DIRS}")
link_libraries("${SIMULATEQCD_LIBRARIES}")


if (USE_CUDA)
    set(ARCHITECTURE "" CACHE STRING "Set the architecture. For example 70 will compile with Volta support")
    message(STATUS "CUDA Architecture: ${ARCHITECTURE}")
    set(CMAKE_CUDA_ARCHITECTURES "${ARCHITECTURE}")
elseif (USE_HIP_NVIDIA)
    set(ARCHITECTURE "" CACHE STRING "Set the (NVIDIA) architecture. For example 70 will compile with Volta support")
    message(STATUS "HIP (NVIDIA) Architecture: ${ARCHITECTURE}")
    set(CMAKE_CUDA_ARCHITECTURES "${ARCHITECTURE}")
    set(CMAKE_HIP_ARCHITECTURES "${ARCHITECTURE}")
elseif (USE_HIP_AMD)
    set(ARCHITECTURE "" CACHE STRING "Set the (AMD) architecture. For example gfx906,gfx908.")
    message(STATUS "HIP (AMD) Architecture: ${ARCHITECTURE}")
    set(CMAKE_HIP_ARCHITECTURES "${ARCHITECTURE}")
endif()

if(NOT ARCHITECTURE)
    message(FATAL_ERROR "No GPU architecture set!")
endif()

set(USE_GPU_AWARE_MPI OFF CACHE BOOL "Set to ON to build gpu-aware MPI code (default = OFF)")
if (USE_GPU_AWARE_MPI)
    add_definitions(-DUSE_GPU_AWARE_MPI)
endif()
set(USE_GPU_P2P ON CACHE BOOL "Set to ON to build with GPU Direct P2P (default = ON)")
if (USE_GPU_P2P)
    add_definitions(-DUSE_GPU_P2P)
endif()

set(USE_MARKER OFF CACHE BOOL "Set to ON to build with GPU Marker API (default = OFF)")
if (USE_MARKER)
    add_definitions(-DUSE_MARKER)
    if (USE_CUDA)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -lnvtx3/nvToolsExt")
    elseif(USE_HIP)
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -L${ROCM_PATH}/roctracer/lib -lroctracer64 -lroctx64")
    endif()
endif()

set(USE_TILED_MULTIRHS ON CACHE BOOL "Set to OFF to build without most Multi-RHS DSlash instantiations (default = ON)")
if(USE_TILED_MULTIRHS)
    add_definitions(-DUSE_TILED_MULTIRHS)
endif()

set(USE_NCCL OFF CACHE BOOL "Set to ON to build with NCCL/RCCL support (default = OFF)")
if (USE_NCCL)
    add_definitions(-DUSE_NCCL)
    if (USE_HIP)
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -lrccl")
    endif()
endif()

set(COMMS_STREAMS ON CACHE BOOL "Set to ON to build with 160 streams for communications, OFF for 2 streams (default = ON)")
if (COMMS_STREAMS)
    add_definitions(-DCOMMS_STREAMS)
endif()

# Additional compiler flags
if (USE_CUDA)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall -Wextra -fPIC")
    set(CMAKE_CUDA_FLAGS
        "${CMAKE_CUDA_FLAGS} -O3 -Wno-deprecated-gpu-targets --std=c++17 -arch=sm_${ARCHITECTURE} -Xcudafe --display_error_number -prec-div=true -prec-sqrt=true --expt-relaxed-constexpr")

elseif (USE_HIP_AMD)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall -Wextra -Wno-comment -Wno-deprecated-copy-with-user-provided-copy -fPIC -fgpu-rdc")

    add_definitions(-D__HIP_PLATFORM_AMD__)
    set(HIP_HIPCC_FLAGS ${HIP_HIPCC_FLAGS} "-O3 -std=c++17 -D__HIP_PLATFORM_AMD__ --offload-arch=${ARCHITECTURE} -fgpu-rdc")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -O3 -fgpu-rdc --hip-link --craype-prepend-opt=-Wl,-rpath=${ROCM_PATH}/deps")

elseif (USE_HIP_NVIDIA)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall -Wextra -Wno-comment -fPIC")

    add_definitions(-D__HIP_PLATFORM_NVIDIA__ -D__HIP_PLATFORM_NVCC__)
    set(HIP_NVCC_FLAGS "${HIP_NVCC_FLAGS} -O3 -std=c++17 -D__HIP_PLATFORM_NVCC__ -D__HIP_PLATFORM_NVIDIA__ --generate-code arch=compute_${ARCHITECTURE},code=sm_${ARCHITECTURE} --generate-code arch=compute_${ARCHITECTURE},code=compute_${ARCHITECTURE} -rdc=true")
    set(NVCC_LINK_FLAGS "${NVCC_LINK_FLAGS} -rdc=true")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -O3")
endif()

option(USE_MPFR "Set to ON to include MPFR - needed for rat_approx (default - OFF)" OFF)

# --------------------------------------------------------------------------------------------------VARIABLE DEFINITIONS


set(SOURCE_FILES_BASE
    src/base/gutils.cpp
    src/base/memoryManagement.cpp
    src/base/indexer/initGPUIndexer.cpp
    src/base/indexer/initCPUIndexer.cpp
    src/base/communication/communicationBase_mpi.cpp
    src/base/IO/parameterManagement.cpp
    src/base/IO/fileWriter.cpp
    src/base/math/random.cpp
    src/gauge/gaugefield_device.cpp
    src/gauge/gaugefield.cpp
    src/gauge/gaugeAction.cpp
    src/base/latticeContainer.cpp)
set(SOURCE_FILES_COLORELECTRICCORRTEST
    src/modules/observables/colorElectricCorr.cpp
    src/modules/observables/polyakovLoop.cpp)
set(SOURCE_FILES_COLORELECTRICMAGNETICCLOVERTEST
    src/modules/observables/colorElectricCorr.cpp
    src/modules/observables/colorMagneticCorr.cpp
    src/modules/observables/polyakovLoop.cpp)
set(SOURCE_FILES_DSLASH
        src/modules/dslash/dslash.cpp 
		src/modules/hisq/hisqSmearing.cpp 
		src/spinor/spinorfield.cpp)
set(SOURCE_FILES_GENERATEQUENCHED
    src/modules/gauge_updates/pureGaugeUpdates.cpp
    src/modules/observables/polyakovLoop.cpp)
set(SOURCE_FILES_GFIX
    src/modules/gaugeFixing/gfix.cpp
    src/modules/observables/polyakovLoop.cpp
    src/modules/gaugeFixing/polyakovLoopCorrelator.cpp
    src/modules/observables/wilsonLineCorrelator.cpp)
set(SOURCE_FILES_GFLOW
    src/modules/observables/topology.cpp
    src/modules/observables/weinberg.cpp
    src/modules/observables/blocking.cpp
    src/modules/observables/colorElectricCorr.cpp
    src/modules/observables/colorMagneticCorr.cpp)
set(SOURCE_FILES_GETMAGICTRACEANOMALY
    src/modules/gauge_updates/subLatMeas_device.cpp)
set(SOURCE_FILES_MEASUREHADRONS
    src/modules/measureHadrons/measureHadrons.cpp
    src/modules/hisq/hisqSmearing.cpp
    src/modules/dslash/dslash.cpp
    src/modules/inverter/inverter.cpp
    src/spinor/spinorfield.cpp)
set(SOURCE_FILES_SUBLATTICEUPDATES
    src/modules/gauge_updates/luscherweisz.cpp
    src/modules/gauge_updates/subLatMeas.cpp
    src/modules/gauge_updates/subLatMeas_device.cpp)
set(SOURCE_FILES_HMC
    src/modules/rhmc/pure_gauge_hmc.cpp
    src/modules/rhmc/integrator.cpp
    src/modules/dslash/dslash.cpp
    src/modules/inverter/inverter.cpp
    src/modules/hisq/hisqSmearing.cpp
    src/modules/hisq/hisqForce.cpp
    src/spinor/spinorfield.cpp)
set(SOURCE_FILES_RHMC
    src/modules/rhmc/rhmc.cpp
    src/modules/rhmc/integrator.cpp
    src/modules/dslash/dslash.cpp
    src/modules/inverter/inverter.cpp
    src/modules/hisq/hisqSmearing.cpp
    src/modules/hisq/hisqForce.cpp
    src/modules/observables/polyakovLoop.cpp
    src/spinor/spinorfield.cpp)
set(ALL_NSTACK
    NSTACKS_1=1
    NSTACKS_2=1
    NSTACKS_4=1
    NSTACKS_8=1
    NSTACKS_10=1
    NSTACKS_12=1
    NSTACKS_14=1)
set(ALL_NSTACK_BLOCK
    NSTACKS_BLOCK_1=1
    NSTACKS_BLOCK_2=1
    NSTACKS_BLOCK_3=1
    NSTACKS_BLOCK_4=1
    NSTACKS_BLOCK_5=1
    NSTACKS_BLOCK_6=1
    NSTACKS_BLOCK_7=1
    NSTACKS_BLOCK_8=1)
set(ALL_LAYOUTS
    LAYOUT_ALL=1
    LAYOUT_ODD=1
    LAYOUT_EVEN=1)
set(ALL_HALODEPTHS
    HALODEPTH_0=1
    HALODEPTH_1=1
    HALODEPTH_2=1
    HALODEPTH_3=1
    HALODEPTH_4=1)


#-------------------------------------------------------------------------------COMPILATION TARGET DEFINITIONS: CODEBASE


FUNCTION(set_SIMULATeQCD_gpu_backend TARGET)
    if (USE_CUDA)
        set_source_files_properties(${TARGET} ${ARGN} PROPERTIES LANGUAGE CUDA)
    elseif (USE_HIP)
        set_source_files_properties(${TARGET} ${ARGN} PROPERTIES LANGUAGE CXX HIP_SOURCE_PROPERTY_FORMAT 1)
    endif()
ENDFUNCTION()


#-------------------------------------------------------------------------------------------------------SET GPU BACKEND

set_SIMULATeQCD_gpu_backend(
    src/base/latticeContainer.cpp
    src/base/indexer/initGPUIndexer.cpp
    src/base/math/random.cpp
    src/gauge/gaugeAction.cpp
    src/gauge/gaugefield_device.cpp
    src/gauge/gauge_kernels.cpp
    src/modules/hisq/hisqForce.cpp
    src/modules/hisq/hisqSmearing.cpp
    src/modules/dslash/dslash.cpp
    src/modules/gaugeFixing/polyakovLoopCorrelator.cpp
    src/modules/gaugeFixing/gfix.cpp
    src/modules/gauge_updates/pureGaugeUpdates.cpp
    src/modules/gauge_updates/subLatMeas_device.cpp
    src/modules/gauge_updates/luscherweisz.cpp
    src/modules/inverter/inverter.cpp
    src/modules/measureHadrons/measureHadrons.cpp
    src/modules/observables/blocking.cpp
    src/modules/observables/colorElectricCorr.cpp
    src/modules/observables/colorMagneticCorr.cpp
    src/modules/observables/polyakovLoop.cpp
    src/modules/observables/topology.cpp
    src/modules/observables/weinberg.cpp
    src/modules/observables/wilsonLineCorrelator.cpp
    src/modules/rhmc/integrator.cpp
    src/modules/rhmc/pure_gauge_hmc.cpp
    src/modules/rhmc/rhmc.cpp
    src/spinor/spinorfield.cpp
    )

if (USE_HIP_AMD)
set_SIMULATeQCD_gpu_backend(
    src/gauge/gaugefield.cpp
    )
endif()

if (USE_CUDA)
    add_library(CodeBase OBJECT ${SOURCE_FILES_BASE})
    target_compile_definitions(CodeBase PRIVATE
        ARCHITECTURE=${ARCHITECTURE}
        SINGLEPREC=1 DOUBLEPREC=1
        COMP_R18=1 COMP_U3R14=1 COMP_R14=1 COMP_R12=1 COMP_STAGGR12=1
        ${ALL_HALODEPTHS}
        HALODEPTHSPIN_0=1 HALODEPTHSPIN_4=1
        ${ALL_NSTACK} ${ALL_LAYOUTS} GIT_HASH="${GIT_HASH}"
        )
# This might work in the future
#elseif (USE_HIP)
#    hip_add_library(CodeBase OBJECT ${SOURCE_FILES_BASE})
endif()

if (USE_CUDA)
    set_target_properties(CodeBase
        PROPERTIES
        COMPILE_FLAGS "${MPI_COMPILE_FLAGS}" LINK_FLAGS "${MPI_LINK_FLAGS}" CUDA_SEPARABLE_COMPILATION ON)

# This might work in the future
#elseif (USE_HIP_AMD)
#    set_target_properties(CodeBase
#        PROPERTIES
#        COMPILE_FLAGS "${MPI_COMPILE_FLAGS}" LINK_FLAGS "${MPI_LINK_FLAGS}"  HIP_SEPARABLE_COMPILATION ON LINKER_LANGUAGE CXX HIP_RESOLVE_DEVICE_SYMBOLS ON)
#
#elseif (USE_HIP_NVIDIA)
#    set_target_properties(CodeBase
#        PROPERTIES
#        COMPILE_FLAGS "${MPI_COMPILE_FLAGS}" LINK_FLAGS "${MPI_LINK_FLAGS}"  HIP_SEPARABLE_COMPILATION ON CUDA_SEPARABLE_COMPILATION ON LINKER_LANGUAGE CUDA CUDA_RESOLVE_DEVICE_SYMBOLS ON)
#
endif()

#---------------------------------------------------------------------------------------TARGET FUNCTIONS WITH PROPERTIES
FUNCTION(add_standalone_executable TARGET)
if (USE_CUDA)
        add_executable(${TARGET} ${ARGN}) # single target

        target_link_libraries("_${TARGET}")
        set_target_properties(${TARGET}
            PROPERTIES
            COMPILE_FLAGS "${MPI_COMPILE_FLAGS}" LINK_FLAGS "${MPI_LINK_FLAGS}" CUDA_SEPARABLE_COMPILATION ON)
    elseif (USE_HIP_AMD)
        add_executable(${TARGET} ${ARGN}) # single target
        
# This might work in the future
#        add_executable(_${TARGET} ${ARGN}) # compound target (e.g. in "tests", "applications")
#        target_link_libraries("_${TARGET}" CodeBase hip::hipcub)
        set_target_properties(${TARGET}
            PROPERTIES
            COMPILE_FLAGS "${MPI_COMPILE_FLAGS}" LINK_FLAGS "${MPI_LINK_FLAGS}" HIP_SEPARABLE_COMPILATION ON LINKER_LANGUAGE CXX HIP_RESOLVE_DEVICE_SYMBOLS ON PUBLIC "-L${ROCM_PATH}/roctracer/lib -lroctracer64 -lroctx64")

    elseif (USE_HIP_NVIDIA)
        add_executable(${TARGET} ${ARGN}) # single target
        
# This might work in the future
#        add_executable(_${TARGET} ${ARGN}) # compound target (e.g. in "tests", "applications")
#        target_link_libraries("_${TARGET}" CodeBase hip::hipcub)
        set_target_properties(${TARGET} PROPERTIES
            COMPILE_FLAGS "${MPI_COMPILE_FLAGS}" LINK_FLAGS "${MPI_LINK_FLAGS}" HIP_SEPARABLE_COMPILATION ON CUDA_SEPARABLE_COMPILATION ON LINKER_LANGUAGE CUDA CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
ENDFUNCTION()

FUNCTION(add_SIMULATeQCD_executable TARGET)
    if (USE_CUDA)
        add_executable(${TARGET} ${ARGN} ${SOURCE_FILES_BASE}) # single target
        add_executable(_${TARGET} ${ARGN}) # compound target (e.g. in "tests", "applications")
        
        target_link_libraries("_${TARGET}" CodeBase)
        set_target_properties(${TARGET} _${TARGET}
            PROPERTIES
            COMPILE_FLAGS "${MPI_COMPILE_FLAGS}" LINK_FLAGS "${MPI_LINK_FLAGS}" CUDA_SEPARABLE_COMPILATION ON)
    elseif (USE_HIP_AMD)
        add_executable(${TARGET} ${ARGN} ${SOURCE_FILES_BASE}) # single target
        add_executable(_${TARGET} ${ARGN} ${SOURCE_FILES_BASE}) # single target

# This might work in the future
#        add_executable(_${TARGET} ${ARGN}) # compound target (e.g. in "tests", "applications")
#        target_link_libraries("_${TARGET}" CodeBase hip::hipcub)
        set_target_properties(${TARGET} _${TARGET}
            PROPERTIES
            COMPILE_FLAGS "${MPI_COMPILE_FLAGS}" LINK_FLAGS "${MPI_LINK_FLAGS}" HIP_SEPARABLE_COMPILATION ON LINKER_LANGUAGE CXX HIP_RESOLVE_DEVICE_SYMBOLS ON PUBLIC "-L${ROCM_PATH}/roctracer/lib -lroctracer64 -lroctx64")

    elseif (USE_HIP_NVIDIA)
        add_executable(${TARGET} ${ARGN} ${SOURCE_FILES_BASE}) # single target
        add_executable(_${TARGET} ${ARGN} ${SOURCE_FILES_BASE}) # single target

# This might work in the future
#        add_executable(_${TARGET} ${ARGN}) # compound target (e.g. in "tests", "applications")
#        target_link_libraries("_${TARGET}" CodeBase hip::hipcub)
        set_target_properties(${TARGET} _${TARGET}
            PROPERTIES
            COMPILE_FLAGS "${MPI_COMPILE_FLAGS}" LINK_FLAGS "${MPI_LINK_FLAGS}" HIP_SEPARABLE_COMPILATION ON CUDA_SEPARABLE_COMPILATION ON LINKER_LANGUAGE CUDA CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
ENDFUNCTION()

FUNCTION(set_SIMULATeQCD_property TARGET)
    set_target_properties(${TARGET} _${TARGET} ${ARGN})
ENDFUNCTION()

FUNCTION(SIMULATeQCD_target_compile_definitions TARGET)
    target_compile_definitions(${TARGET} ${ARGN} ARCHITECTURE=${ARCHITECTURE} GIT_HASH="${GIT_HASH}")
    target_compile_definitions(_${TARGET} ${ARGN} ARCHITECTURE=${ARCHITECTURE} GIT_HASH="${GIT_HASH}")
ENDFUNCTION()

FUNCTION(add_to_compound_SIMULATeQCD_target TARGET1 TARGET2)
    add_dependencies(${TARGET1} _${TARGET2})
ENDFUNCTION()


#-------------------------------------------------------------------------------------------------------COMPOUND TARGETS


# These targets re-use the CodeBase library when compiling (this speeds up the compilation if you want to compile many
# things at once!) Executables will have a leading "_" in their name if compiled as part of these targets
add_custom_target(applications)
add_custom_target(examples)
add_custom_target(experimental)
add_custom_target(profilers)
add_custom_target(tests)
add_custom_target(tools)
add_custom_target(everything)
add_dependencies(everything
    applications
    examples
    experimental
    profilers
    tests
    tools
    )


#----------------------------------------------------------------------------------COMPILATION TARGET DEFINITIONS: TESTS


set_SIMULATeQCD_gpu_backend(src/testing/main_bulkIndexerTest.cpp)
add_SIMULATeQCD_executable(bulkIndexerTest src/testing/main_bulkIndexerTest.cpp)
set_SIMULATeQCD_property(bulkIndexerTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(bulkIndexerTest PRIVATE HALODEPTH_1=1 HALODEPTH_2=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests bulkIndexerTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_colorElectricCorrTest.cpp)
add_SIMULATeQCD_executable(colorElectricCorrTest src/testing/main_colorElectricCorrTest.cpp ${SOURCE_FILES_COLORELECTRICCORRTEST})
set_SIMULATeQCD_property(colorElectricCorrTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(colorElectricCorrTest PRIVATE HALODEPTH_1=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests colorElectricCorrTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_compressionTest.cpp)
add_SIMULATeQCD_executable(compressionTest src/testing/main_compressionTest.cpp)
set_SIMULATeQCD_property(compressionTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(compressionTest PRIVATE HALODEPTH_2=1  DOUBLEPREC=1 COMP_R18=1 COMP_U3R14=1 COMP_R14=1 COMP_R12=1 COMP_STAGGR12=1)
add_to_compound_SIMULATeQCD_target(tests compressionTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_condensate_test.cpp)
add_SIMULATeQCD_executable(condensateTest src/testing/main_condensate_test.cpp ${SOURCE_FILES_RHMC})
set_SIMULATeQCD_property(condensateTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(condensateTest PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_4=1 DOUBLEPREC=1 SINGLEPREC=1 COMP_R18=1 COMP_R14=1 COMP_U3R14 NSTACKS_1=1 NSTACKS_10=1 NSTACKS_12=1 NSTACKS_14=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(tests condensateTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_confReadWriteTest.cpp src/gauge/gaugefield.cpp)
add_SIMULATeQCD_executable(confReadWriteTest src/testing/main_confReadWriteTest.cpp)
set_SIMULATeQCD_property(confReadWriteTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(confReadWriteTest PRIVATE HALODEPTH_0=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests confReadWriteTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_correlatorTest.cpp)
add_SIMULATeQCD_executable(correlatorTest src/testing/main_correlatorTest.cpp ${SOURCE_FILES_GFIX})
set_SIMULATeQCD_property(correlatorTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(correlatorTest PRIVATE HALODEPTH_0=1  DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests correlatorTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_cudaIpcTest.cpp)
add_SIMULATeQCD_executable(cudaIpcTest src/testing/main_cudaIpcTest.cpp)
set_SIMULATeQCD_property(cudaIpcTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(cudaIpcTest PRIVATE HALODEPTH_1=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests cudaIpcTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_dslashTest.cpp ${SOURCE_FILES_DSLASH})
add_SIMULATeQCD_executable(dslashTest src/testing/main_dslashTest.cpp ${SOURCE_FILES_DSLASH})
set_SIMULATeQCD_property(dslashTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(dslashTest PRIVATE HALODEPTH_0=1 HALODEPTHSPIN_0=1 DOUBLEPREC=1 COMP_R18=1 COMP_U3R14=1 COMP_R14=1 SINGLEPREC=1 NSTACKS_1=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(tests dslashTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_dslashImagmuTest.cpp ${SOURCE_FILES_DSLASH})
add_SIMULATeQCD_executable(dslashImagmuTest src/testing/main_dslashImagmuTest.cpp ${SOURCE_FILES_DSLASH})
set_SIMULATeQCD_property(dslashImagmuTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(dslashImagmuTest PRIVATE HALODEPTH_0=1 HALODEPTHSPIN_0=1 DOUBLEPREC=1 COMP_R18=1 COMP_U3R14=1 COMP_R14=1 SINGLEPREC=1 NSTACKS_1=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(tests dslashImagmuTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_dslashMultiTest.cpp ${SOURCE_FILES_DSLASH})
add_SIMULATeQCD_executable(dslashMultiTest src/testing/main_dslashMultiTest.cpp ${SOURCE_FILES_DSLASH})
set_SIMULATeQCD_property(dslashMultiTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(dslashMultiTest PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_4=1 DOUBLEPREC=1 COMP_R18=1 COMP_U3R14=1 COMP_R14=1 SINGLEPREC=1 NSTACKS_1=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(tests dslashMultiTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_generalFunctorTest.cpp src/modules/dslash/dslash.cpp src/spinor/spinorfield.cpp)
add_SIMULATeQCD_executable(generalFunctorTest src/testing/main_generalFunctorTest.cpp src/modules/dslash/dslash.cpp src/spinor/spinorfield.cpp)
set_SIMULATeQCD_property(generalFunctorTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(generalFunctorTest PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_4=1 DOUBLEPREC=1 COMP_U3R14=1 COMP_R18=1 SINGLEPREC=1 NSTACKS_1=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(tests generalFunctorTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_gfixplcTest.cpp)
add_SIMULATeQCD_executable(gfixplcTest src/testing/main_gfixplcTest.cpp ${SOURCE_FILES_GFIX})
set_SIMULATeQCD_property(gfixplcTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(gfixplcTest PRIVATE HALODEPTH_0=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests gfixplcTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_gfixTestMulti.cpp)
add_SIMULATeQCD_executable(gfixTestMulti src/testing/main_gfixTestMulti.cpp ${SOURCE_FILES_GFIX})
set_SIMULATeQCD_property(gfixTestMulti PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(gfixTestMulti PRIVATE HALODEPTH_2=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests gfixTestMulti)

set_SIMULATeQCD_gpu_backend(src/testing/main_gfixTestSingle.cpp)
add_SIMULATeQCD_executable(gfixTestSingle src/testing/main_gfixTestSingle.cpp ${SOURCE_FILES_GFIX})
set_SIMULATeQCD_property(gfixTestSingle PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(gfixTestSingle PRIVATE HALODEPTH_0=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests gfixTestSingle)

set_SIMULATeQCD_gpu_backend(src/testing/main_gradientFlowTest.cpp src/modules/observables/topology.cpp src/modules/observables/weinberg.cpp src/modules/gauge_updates/pureGaugeUpdates.cpp)
add_SIMULATeQCD_executable(gradientFlowTest src/testing/main_gradientFlowTest.cpp src/modules/observables/topology.cpp src/modules/observables/weinberg.cpp src/modules/gauge_updates/pureGaugeUpdates.cpp)
set_SIMULATeQCD_property(gradientFlowTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(gradientFlowTest PRIVATE HALODEPTH_1=1 HALODEPTH_2=1 HALODEPTH_3=1 SINGLEPREC=1 DOUBLEPREC=1 COMP_R18=1 WILSON_FLOW=1 ZEUTHEN_FLOW=1 FIXED_STEPSIZE=1 ADAPTIVE_STEPSIZE=1)
add_to_compound_SIMULATeQCD_target(tests gradientFlowTest)

if (NOT USE_HIP)
set_SIMULATeQCD_gpu_backend(src/testing/main_half_prec_math_test.cpp src/spinor/spinorfield.cpp )
add_SIMULATeQCD_executable(halfPrecMathTest src/testing/main_half_prec_math_test.cpp src/spinor/spinorfield.cpp )
set_SIMULATeQCD_property(halfPrecMathTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(halfPrecMathTest PRIVATE HALODEPTH_0=1 HALODEPTHSPIN_0=1 DOUBLEPREC=1 SINGLEPREC=1 HALFPREC=1 COMP_R18=1 COMP_U3R14=1 NSTACKS_1=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(tests halfPrecMathTest)
endif()

set_SIMULATeQCD_gpu_backend(src/testing/main_haloTest.cpp)
add_SIMULATeQCD_executable(haloTest src/testing/main_haloTest.cpp)
set_SIMULATeQCD_property(haloTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(haloTest PRIVATE HALODEPTH_0=1 HALODEPTH_1=1 HALODEPTH_2=1  HALODEPTH_4=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests haloTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_hbor_multiple_test.cpp src/modules/gauge_updates/pureGaugeUpdates.cpp)
add_SIMULATeQCD_executable(hbor_multiple_test src/testing/main_hbor_multiple_test.cpp src/modules/gauge_updates/pureGaugeUpdates.cpp)
set_SIMULATeQCD_property(hbor_multiple_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(hbor_multiple_test PRIVATE HALODEPTH_1=1 DOUBLEPREC=1 SINGLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests hbor_multiple_test)

set_SIMULATeQCD_gpu_backend(src/testing/main_hbor_single_test.cpp src/modules/gauge_updates/pureGaugeUpdates.cpp)
add_SIMULATeQCD_executable(hbor_single_test src/testing/main_hbor_single_test.cpp src/modules/gauge_updates/pureGaugeUpdates.cpp)
set_SIMULATeQCD_property(hbor_single_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(hbor_single_test PRIVATE HALODEPTH_1=1 DOUBLEPREC=1 SINGLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests hbor_single_test)

set_SIMULATeQCD_gpu_backend(src/testing/main_hisqForce.cpp ${SOURCE_FILES_DSLASH} src/modules/inverter/inverter.cpp src/modules/hisq/hisqForce.cpp) 
add_SIMULATeQCD_executable(hisqForce src/testing/main_hisqForce.cpp ${SOURCE_FILES_DSLASH} src/modules/inverter/inverter.cpp src/modules/hisq/hisqForce.cpp) 
set_SIMULATeQCD_property(hisqForce PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(hisqForce PRIVATE HALODEPTHSPIN_4=1 HALODEPTH_0=1 SINGLEPREC=1 DOUBLEPREC=1 COMP_R18=1 COMP_R14=1 COMP_U3R14=1 NSTACKS_1=1 NSTACKS_12=1 NSTACKS_14=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(tests hisqForce)

set_SIMULATeQCD_gpu_backend(src/testing/main_hisqSmearingTestMulti.cpp src/spinor/spinorfield.cpp)
add_SIMULATeQCD_executable(hisqSmearingMulti src/testing/main_hisqSmearingTestMulti.cpp src/spinor/spinorfield.cpp)
set_SIMULATeQCD_property(hisqSmearingMulti PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(hisqSmearingMulti PRIVATE HALODEPTH_0=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests hisqSmearingMulti)

set_SIMULATeQCD_gpu_backend(src/testing/main_hisqSmearing_Create_Multi.cpp src/modules/hisq/hisqSmearing.cpp src/spinor/spinorfield.cpp)
add_SIMULATeQCD_executable(hisqSmearingMultiCreate src/testing/main_hisqSmearing_Create_Multi.cpp src/modules/hisq/hisqSmearing.cpp src/spinor/spinorfield.cpp)
set_SIMULATeQCD_property(hisqSmearingMultiCreate PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(hisqSmearingMultiCreate PRIVATE HALODEPTH_2=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests hisqSmearingMultiCreate)

set_SIMULATeQCD_gpu_backend(src/testing/main_hisqSmearingTest.cpp src/modules/hisq/hisqSmearing.cpp)
add_SIMULATeQCD_executable(hisqSmearingTest src/testing/main_hisqSmearingTest.cpp src/modules/hisq/hisqSmearing.cpp)
set_SIMULATeQCD_property(hisqSmearingTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(hisqSmearingTest PRIVATE HALODEPTH_0=1 HALODEPTH_2=1 HALODEPTH_4=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests hisqSmearingTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_hypSmearingTest.cpp src/modules/hyp/hypSmearing.cpp)
add_SIMULATeQCD_executable(hypSmearingTest src/testing/main_hypSmearingTest.cpp src/modules/hyp/hypSmearing.cpp)
set_SIMULATeQCD_property(hypSmearingTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(hypSmearingTest PRIVATE HALODEPTH_0=1 HALODEPTH_2=1 HALODEPTH_4=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests hypSmearingTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_hisqSmearingImagmuTest.cpp src/modules/hisq/hisqSmearing.cpp)
add_SIMULATeQCD_executable(hisqSmearingImagmuTest src/testing/main_hisqSmearingImagmuTest.cpp src/modules/hisq/hisqSmearing.cpp)
set_SIMULATeQCD_property(hisqSmearingImagmuTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(hisqSmearingImagmuTest PRIVATE HALODEPTH_0=1 HALODEPTH_2=1 HALODEPTH_4=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests hisqSmearingImagmuTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_inverterTest.cpp ${SOURCE_FILES_DSLASH} src/modules/inverter/inverter.cpp) 
add_SIMULATeQCD_executable(inverterTest src/testing/main_inverterTest.cpp ${SOURCE_FILES_DSLASH} src/modules/inverter/inverter.cpp) 
set_SIMULATeQCD_property(inverterTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(inverterTest PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_4=1 DOUBLEPREC=1 COMP_R18=1 COMP_U3R14=1 COMP_R14=1 SINGLEPREC=1 NSTACKS_1=1 NSTACKS_12=1 NSTACKS_14=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(tests inverterTest)

if (NOT USE_HIP)
set_SIMULATeQCD_gpu_backend(src/testing/main_mixedPrecInverterTest.cpp ${SOURCE_FILES_DSLASH} src/modules/inverter/inverter.cpp) 
add_SIMULATeQCD_executable(mixedPrecInverterTest src/testing/main_mixedPrecInverterTest.cpp ${SOURCE_FILES_DSLASH} src/modules/inverter/inverter.cpp) 
set_SIMULATeQCD_property(mixedPrecInverterTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(mixedPrecInverterTest PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_4=1 DOUBLEPREC=1 COMP_R18=1 COMP_U3R14=1 COMP_R14=1 HALFPREC=1 SINGLEPREC=1 NSTACKS_1=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(tests mixedPrecInverterTest)
endif()

set_SIMULATeQCD_gpu_backend(src/testing/main_dotProduct.cpp src/spinor/spinorfield.cpp)
add_SIMULATeQCD_executable(dotProductTest src/testing/main_dotProduct.cpp src/spinor/spinorfield.cpp)
set_SIMULATeQCD_property(dotProductTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(dotProductTest PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_4=1 DOUBLEPREC=1 SINGLEPREC=1 ${ALL_NSTACK} ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(tests dotProductTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_linkPathTest.cpp)
add_SIMULATeQCD_executable(linkPathTest src/testing/main_linkPathTest.cpp)
set_SIMULATeQCD_property(linkPathTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(linkPathTest PRIVATE HALODEPTH_0=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests linkPathTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_measureHadronsTest.cpp ${SOURCE_FILES_MEASUREHADRONS})
add_SIMULATeQCD_executable(measureHadronsTest src/testing/main_measureHadronsTest.cpp ${SOURCE_FILES_MEASUREHADRONS})
set_SIMULATeQCD_property(measureHadronsTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(measureHadronsTest PRIVATE COMP_R18=1 HALODEPTH_2=1 HALODEPTHSPIN_4=1 DOUBLEPREC=1 COMP_U3R14=1 COMP_R14=1 NSTACKS_1=1 NSTACKS_3=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(tests measureHadronsTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_memManTest.cpp)
add_SIMULATeQCD_executable(memManTest src/testing/main_memManTest.cpp)
set_SIMULATeQCD_property(memManTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(memManTest PRIVATE HALODEPTH_0=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests memManTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_pure_gauge_hmc_test.cpp src/modules/observables/polyakovLoop.cpp)
add_SIMULATeQCD_executable(pureGaugeHmcTest src/testing/main_pure_gauge_hmc_test.cpp src/modules/observables/polyakovLoop.cpp ${SOURCE_FILES_HMC})
set_SIMULATeQCD_property(pureGaugeHmcTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(pureGaugeHmcTest PRIVATE HALODEPTH_2=1 DOUBLEPREC=1 COMP_R18=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(tests pureGaugeHmcTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_rhmc_test.cpp)
add_SIMULATeQCD_executable(rhmcTest src/testing/main_rhmc_test.cpp ${SOURCE_FILES_RHMC})
set_SIMULATeQCD_property(rhmcTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(rhmcTest PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_4=1 DOUBLEPREC=1 SINGLEPREC=1 COMP_R18=1 COMP_R14=1 COMP_U3R14=1 ${ALL_NSTACK} ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(tests rhmcTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_rnd_multiple_test.cpp)
add_SIMULATeQCD_executable(rndMultipleTest src/testing/main_rnd_multiple_test.cpp)
set_SIMULATeQCD_property(rndMultipleTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(rndMultipleTest PRIVATE HALODEPTH_1=1 HALODEPTH_0=1 DOUBLEPREC=1 SINGLEPREC=1 COMP_R18=1 ${ALL_NSTACK} ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(tests rndMultipleTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_rnd_single_test.cpp)
add_SIMULATeQCD_executable(rndSingleTest src/testing/main_rnd_single_test.cpp)
set_SIMULATeQCD_property(rndSingleTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(rndSingleTest PRIVATE HALODEPTH_1=1 HALODEPTH_0=1 DOUBLEPREC=1 SINGLEPREC=1 COMP_R18=1 ${ALL_NSTACK} ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(tests rndSingleTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_spinorHaloTest.cpp)
add_SIMULATeQCD_executable(spinorHaloTest src/testing/main_spinorHaloTest.cpp)
set_SIMULATeQCD_property(spinorHaloTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(spinorHaloTest PRIVATE HALODEPTH_1=1 HALODEPTH_2=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests spinorHaloTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_stackedSpinorTest.cpp src/spinor/spinorfield.cpp)
add_SIMULATeQCD_executable(stackedSpinorTest src/testing/main_stackedSpinorTest.cpp src/spinor/spinorfield.cpp)
set_SIMULATeQCD_property(stackedSpinorTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(stackedSpinorTest PRIVATE HALODEPTH_4=1 HALODEPTHSPIN_4=1 DOUBLEPREC=1 COMP_R18=1 SINGLEPREC=1 ${ALL_NSTACK} ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(tests stackedSpinorTest)

#----------------------------------------------------------------------------------- MOBIUS DOMAIN-WALL FERMIONS (MDWF)
# Sources in src/experimental/mdwf (overview of programs and tests: src/experimental/mdwf/USERGUIDE.md). The HMC
# (src/applications, parameter/applications) goes to <build>/applications, the other programs and the tests
# (src/testing, parameter/tests) to <build>/testing.
#   make mdwf        programs: HMC, residual mass, measurements, spectra, benchmarks
#   make mdwftests   test suite; run with scripts/runTestsMDWF.bash from <build>/testing
# The RHMC/EOFA targets (marked "Remez" in USERGUIDE.md) need GMP and MPFR, see below.
add_custom_target(mdwf)
add_custom_target(mdwftests)

# add_mdwf_executable(<target> <mdwf|mdwftests> <compile definitions>): src/testing/main_<target>.cpp, also part of
# the "tests" compound target.
FUNCTION(add_mdwf_executable TARGET GROUP)
    set_SIMULATeQCD_gpu_backend(src/testing/main_${TARGET}.cpp src/spinor/spinorfield.cpp)
    add_SIMULATeQCD_executable(${TARGET} src/testing/main_${TARGET}.cpp src/spinor/spinorfield.cpp)
    set_SIMULATeQCD_property(${TARGET} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
    SIMULATeQCD_target_compile_definitions(${TARGET} PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 ${ARGN})
    add_to_compound_SIMULATeQCD_target(${GROUP} ${TARGET})
    add_to_compound_SIMULATeQCD_target(tests ${TARGET})
ENDFUNCTION()

# add_mdwf_application(<target> <compile definitions>): src/applications/main_<target>.cpp, part of "mdwf" and
# "applications".
FUNCTION(add_mdwf_application TARGET)
    set_SIMULATeQCD_gpu_backend(src/applications/main_${TARGET}.cpp src/spinor/spinorfield.cpp)
    add_SIMULATeQCD_executable(${TARGET} src/applications/main_${TARGET}.cpp src/spinor/spinorfield.cpp)
    set_SIMULATeQCD_property(${TARGET} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
    SIMULATeQCD_target_compile_definitions(${TARGET} PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 ${ARGN})
    add_to_compound_SIMULATeQCD_target(mdwf ${TARGET})
    add_to_compound_SIMULATeQCD_target(applications ${TARGET})
ENDFUNCTION()

set(MDWF_DEFS NSTACKS_1=1 NSTACKS_8=1 LAYOUT_ALL=1)
set(MDWF_DEFS_EO NSTACKS_1=1 NSTACKS_8=1 LAYOUT_ALL=1 LAYOUT_EVEN=1 LAYOUT_ODD=1)
# Even/odd solves in double and single precision (mixed-precision Schur CG), Ls = 8 and 16.
set(MDWF_DEFS_SOLVE SINGLEPREC=1 NSTACKS_1=1 NSTACKS_8=1 NSTACKS_16=1 LAYOUT_ALL=1 LAYOUT_EVEN=1 LAYOUT_ODD=1)
# Production programs also take Ls = 24 (DSDR + EOFA HMC, measurements) and Ls = 12 (EOFA HMC without DSDR, measurements).
set(MDWF_DEFS_SOLVE_LS24 ${MDWF_DEFS_SOLVE} NSTACKS_12=1 NSTACKS_24=1)
set(MDWF_DEFS_BENCH SINGLEPREC=1 NSTACKS_1=1 NSTACKS_16=1 LAYOUT_ALL=1 LAYOUT_EVEN=1 LAYOUT_ODD=1)

# Programs
add_mdwf_executable(mdwfResidualMass mdwf ${MDWF_DEFS_SOLVE})
# Multigrid measurement solves (MDWFMultigridSolver.h, mg_solver = 1): dense coarse solve with cuSOLVER.
# OFF (default): mdwfMeasure is built exactly as before (mg_solver = 1 stops with an error).
option(MDWF_MG_CUSOLVER "Build mdwfMeasure with the multigrid solver (links cuSOLVER; default OFF)" OFF)
set(MDWF_MEASURE_DEFS ${MDWF_DEFS_SOLVE_LS24})
if (MDWF_MG_CUSOLVER AND USE_CUDA)
    list(APPEND MDWF_MEASURE_DEFS MDWF_MG_SOLVER=1 MDWF_TWOGRID_CUSOLVER=1)
endif()
add_mdwf_executable(mdwfMeasure mdwf ${MDWF_MEASURE_DEFS})
if (MDWF_MG_CUSOLVER AND USE_CUDA)
    target_link_libraries(mdwfMeasure CUDA::cusolver)
    target_link_libraries(_mdwfMeasure CUDA::cusolver)
endif()
add_mdwf_executable(mdwfDiracModes mdwf ${MDWF_DEFS_SOLVE})
add_mdwf_executable(mdwfKernelSpectrum mdwf ${MDWF_DEFS})
add_mdwf_executable(mdwfSpectralBounds mdwf ${MDWF_DEFS})
add_mdwf_executable(mdwfOperatorBench mdwf ${MDWF_DEFS_BENCH} NSTACKS_12=1 NSTACKS_24=1)
add_mdwf_executable(mdwfProfileBench mdwf ${MDWF_DEFS_BENCH})
# Deflation study: analysis of the HMC's defl_dump and its unit test.
add_mdwf_executable(mdwfDeflationStep0 mdwf ${MDWF_DEFS_SOLVE_LS24})
add_mdwf_executable(mdwfDeflationStep0Test mdwftests ${MDWF_DEFS_SOLVE_LS24})
# Multigrid: two-grid study, single rank. The dense coarse solve uses
# cuSOLVER; only this study target links it (production code must not depend on it).
set(MDWF_TWOGRID_DEFS ${MDWF_DEFS_SOLVE_LS24})
if (USE_CUDA)
    list(APPEND MDWF_TWOGRID_DEFS MDWF_TWOGRID_CUSOLVER=1)
endif()
add_mdwf_executable(mdwfTwoGridStudy mdwf ${MDWF_TWOGRID_DEFS})
if (USE_CUDA)
    target_link_libraries(mdwfTwoGridStudy CUDA::cusolver)
    target_link_libraries(_mdwfTwoGridStudy CUDA::cusolver)
endif()

# Tests: operator
add_mdwf_executable(mdwfWilsonKernelNormalizationTest mdwftests ${MDWF_DEFS})
add_mdwf_executable(mdwfWilsonKernelTest mdwftests ${MDWF_DEFS_SOLVE})
add_mdwf_executable(mdwfCloverAbelianFluxTest mdwftests ${MDWF_DEFS})
add_mdwf_executable(mdwfMobiusCloverMappingTest mdwftests ${MDWF_DEFS})
add_mdwf_executable(mdwfMobiusAdjointMappingTest mdwftests ${MDWF_DEFS})
add_mdwf_executable(mdwfMobiusEvenOddTest mdwftests ${MDWF_DEFS_EO})
add_mdwf_executable(mdwfKernelSmearingTest mdwftests ${MDWF_DEFS})
add_mdwf_executable(mdwfEffectiveOperatorTest mdwftests ${MDWF_DEFS_EO})
# Tests: solvers
add_mdwf_executable(mdwfMobiusNormalSolveTest mdwftests ${MDWF_DEFS})
add_mdwf_executable(mdwfSimultaneousMultiShiftCGTest mdwftests ${MDWF_DEFS})
# Tests: actions and forces
add_mdwf_executable(mdwfMobiusRationalActionTest mdwftests ${MDWF_DEFS})
add_mdwf_executable(mdwfMobiusFiniteDifferenceTest mdwftests ${MDWF_DEFS})
add_mdwf_executable(mdwfMobiusForceContractionTest mdwftests ${MDWF_DEFS})
add_mdwf_executable(mdwfMobiusAllLinkForceStorageTest mdwftests ${MDWF_DEFS})
add_mdwf_executable(mdwfDeviceForceStorageTest mdwftests ${MDWF_DEFS})
add_mdwf_executable(mdwfPauliVillarsActionTest mdwftests ${MDWF_DEFS})
# Tests: HMC
add_mdwf_executable(mdwfMobiusHmcConventionTest mdwftests ${MDWF_DEFS})
add_mdwf_executable(mdwfSymanzikGaugeForceTest mdwftests ${MDWF_DEFS})
add_mdwf_executable(mdwfHmcTrajectoryTest mdwftests ${MDWF_DEFS})
add_mdwf_executable(mdwfPauliVillarsHmcTrajectoryTest mdwftests ${MDWF_DEFS})
add_mdwf_executable(mdwfPauliVillarsMultiscaleTest mdwftests ${MDWF_DEFS})

# MDWF RHMC rational approximations: AlgRemez (src/tools/rational_approx, unchanged) behind the
# host-only wrapper src/experimental/mdwf/MDWFRemez.cpp. Needs GMP and MPFR. Besides the system paths
# and CMAKE_PREFIX_PATH, the installation prefixes can be given as GMP_ROOT / MPFR_ROOT (CMake or
# environment variables) or come from the EasyBuild modules (EBROOTGMP / EBROOTMPFR). Without them
# only the Remez targets are skipped.
set(MDWF_GMP_HINTS ${GMP_ROOT} $ENV{GMP_ROOT} $ENV{EBROOTGMP})
set(MDWF_MPFR_HINTS ${MPFR_ROOT} $ENV{MPFR_ROOT} $ENV{EBROOTMPFR})
find_path(MDWF_GMP_INCLUDE_DIR gmp.h HINTS ${MDWF_GMP_HINTS} PATH_SUFFIXES include)
find_path(MDWF_MPFR_INCLUDE_DIR mpf2mpfr.h HINTS ${MDWF_MPFR_HINTS} PATH_SUFFIXES include)
find_library(MDWF_GMP_LIBRARY gmp HINTS ${MDWF_GMP_HINTS} PATH_SUFFIXES lib lib64)
find_library(MDWF_MPFR_LIBRARY mpfr HINTS ${MDWF_MPFR_HINTS} PATH_SUFFIXES lib lib64)
set(MDWF_REMEZ_MISSING "")
if (NOT MDWF_GMP_INCLUDE_DIR)
    list(APPEND MDWF_REMEZ_MISSING "GMP header gmp.h")
endif()
if (NOT MDWF_MPFR_INCLUDE_DIR)
    list(APPEND MDWF_REMEZ_MISSING "MPFR header mpf2mpfr.h")
endif()
if (NOT MDWF_GMP_LIBRARY)
    list(APPEND MDWF_REMEZ_MISSING "GMP library libgmp")
endif()
if (NOT MDWF_MPFR_LIBRARY)
    list(APPEND MDWF_REMEZ_MISSING "MPFR library libmpfr")
endif()
if (NOT MDWF_REMEZ_MISSING)
    message(STATUS "MDWF Remez: GMP ${MDWF_GMP_LIBRARY}, MPFR ${MDWF_MPFR_LIBRARY}")
    add_executable(mdwfRemezTest
                   src/testing/main_mdwfRemezTest.cpp
                   src/experimental/mdwf/MDWFRemez.cpp
                   src/tools/rational_approx/alg_remez.C)
    target_include_directories(mdwfRemezTest PRIVATE ${MDWF_GMP_INCLUDE_DIR} ${MDWF_MPFR_INCLUDE_DIR}
                               ${CMAKE_CURRENT_SOURCE_DIR}/src/tools/rational_approx)
    target_link_libraries(mdwfRemezTest PRIVATE ${MDWF_MPFR_LIBRARY} ${MDWF_GMP_LIBRARY})
    set_target_properties(mdwfRemezTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")

    # The same two host sources as a static library for the GPU RHMC targets (MDWFRhmcFermionActions.h).
    # Linked with the plain target_link_libraries signature, which add_SIMULATeQCD_executable also uses.
    add_library(mdwfRemez STATIC
                src/experimental/mdwf/MDWFRemez.cpp
                src/tools/rational_approx/alg_remez.C)
    target_include_directories(mdwfRemez PRIVATE ${MDWF_GMP_INCLUDE_DIR} ${MDWF_MPFR_INCLUDE_DIR}
                               ${CMAKE_CURRENT_SOURCE_DIR}/src/tools/rational_approx)
    target_link_libraries(mdwfRemez ${MDWF_MPFR_LIBRARY} ${MDWF_GMP_LIBRARY})
    set_target_properties(mdwfRemez PROPERTIES POSITION_INDEPENDENT_CODE ON)

    add_dependencies(mdwftests mdwfRemezTest)

    # Targets with the RHMC strange quark, EOFA, Hasenbusch or DSDR: link the Remez library.
    # HMC multigrid rescue (MDWFHmcMGRescue.h; runtime switch MDWF_HMC_MG_RESCUE=1, off = bit-identical).
    # OFF (default): mdwfTwoPlusOneHmcRun is built exactly as before.
    option(MDWF_HMC_MG_RESCUE "Build mdwfTwoPlusOneHmcRun with the multigrid rescue of stalled light solves (links cuSOLVER)" OFF)
    set(MDWF_HMC_DEFS ${MDWF_DEFS_SOLVE_LS24})
    if (MDWF_HMC_MG_RESCUE AND USE_CUDA)
        list(APPEND MDWF_HMC_DEFS MDWF_HMC_MG_RESCUE=1 MDWF_TWOGRID_CUSOLVER=1)
    endif()
    add_mdwf_application(mdwfTwoPlusOneHmcRun ${MDWF_HMC_DEFS})
    if (MDWF_HMC_MG_RESCUE AND USE_CUDA)
        target_link_libraries(mdwfTwoPlusOneHmcRun CUDA::cusolver)
        target_link_libraries(_mdwfTwoPlusOneHmcRun CUDA::cusolver)
    endif()
    add_mdwf_executable(mdwfOneFlavorRhmcActionTest mdwftests ${MDWF_DEFS})
    add_mdwf_executable(mdwfTwoPlusOneHmcTrajectoryTest mdwftests ${MDWF_DEFS})
    add_mdwf_executable(mdwfEvenOddActionTest mdwftests SINGLEPREC=1 ${MDWF_DEFS_EO})
    add_mdwf_executable(mdwfEvenOddTwoPlusOneTrajectoryTest mdwftests SINGLEPREC=1 ${MDWF_DEFS_EO})
    add_mdwf_executable(mdwfAntiperiodicHmcTest mdwftests SINGLEPREC=1 ${MDWF_DEFS_EO})
    add_mdwf_executable(mdwfHasenbuschTest mdwftests SINGLEPREC=1 ${MDWF_DEFS_EO})
    # mode = eofa runs Ls = 8 or 16.
    add_mdwf_executable(mdwfDSDRTest mdwftests ${MDWF_DEFS_SOLVE})
    foreach(MDWF_RHMC_TARGET mdwfTwoPlusOneHmcRun mdwfOneFlavorRhmcActionTest mdwfTwoPlusOneHmcTrajectoryTest
                             mdwfEvenOddActionTest mdwfEvenOddTwoPlusOneTrajectoryTest mdwfAntiperiodicHmcTest
                             mdwfHasenbuschTest mdwfDSDRTest)
        target_link_libraries(${MDWF_RHMC_TARGET} mdwfRemez)
        target_link_libraries(_${MDWF_RHMC_TARGET} mdwfRemez)
    endforeach()
else()
    string(REPLACE ";" ", " MDWF_REMEZ_MISSING "${MDWF_REMEZ_MISSING}")
    message(WARNING "MDWF Remez: not found: ${MDWF_REMEZ_MISSING}. mdwfRemezTest and the MDWF RHMC "
                    "targets are disabled. Give the installation prefixes with -DCMAKE_PREFIX_PATH=<prefix>, "
                    "-DGMP_ROOT=<prefix> or -DMPFR_ROOT=<prefix>.")
endif()

set_SIMULATeQCD_gpu_backend(src/testing/main_taylorMeasurementTest.cpp src/modules/observables/dslashDerivative.cpp src/spinor/spinorfield.cpp)
add_SIMULATeQCD_executable(taylorMeasurementTest src/testing/main_taylorMeasurementTest.cpp src/modules/dslash/dslash.cpp src/modules/inverter/inverter.cpp 
src/modules/hisq/hisqSmearing.cpp src/spinor/spinorfield.cpp src/modules/observables/dslashDerivative.cpp)
set_SIMULATeQCD_property(taylorMeasurementTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(taylorMeasurementTest PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_4=1 DOUBLEPREC=1 COMP_R18=1 ${ALL_NSTACK} NSTACKS_32=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(tests taylorMeasurementTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_cudaAwareMPITest.cpp)
add_SIMULATeQCD_executable(cudaAwareMPITest src/testing/main_cudaAwareMPITest.cpp)
set_SIMULATeQCD_property(cudaAwareMPITest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(cudaAwareMPITest PRIVATE HALODEPTH_1=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tests cudaAwareMPITest)

# This one is special because it does not need the CodeBase
set_SIMULATeQCD_gpu_backend(src/testing/main_simpleFunctorTest.cpp)
if (USE_CUDA)
    add_executable(simpleFunctorTest src/testing/main_simpleFunctorTest.cpp src/base/communication/communicationBase_mpi.cpp src/base/gutils.cpp)
    add_executable(_simpleFunctorTest src/testing/main_simpleFunctorTest.cpp src/base/communication/communicationBase_mpi.cpp src/base/gutils.cpp)
    set_target_properties(simpleFunctorTest _simpleFunctorTest PROPERTIES COMPILE_FLAGS "${MPI_COMPILE_FLAGS}" LINK_FLAGS "${MPI_LINK_FLAGS}" LINKER_LANGUAGE CUDA CUDA_RESOLVE_DEVICE_SYMBOLS ON CUDA_SEPARABLE_COMPILATION ON RUNTIME_OUTPUT_DIRECTORY "testing")
elseif (USE_HIP_AMD)
    add_executable(simpleFunctorTest src/testing/main_simpleFunctorTest.cpp src/base/communication/communicationBase_mpi.cpp src/base/gutils.cpp)
    add_executable(_simpleFunctorTest src/testing/main_simpleFunctorTest.cpp src/base/communication/communicationBase_mpi.cpp src/base/gutils.cpp)
    set_target_properties(simpleFunctorTest _simpleFunctorTest PROPERTIES 
        COMPILE_FLAGS "${MPI_COMPILE_FLAGS}" LINK_FLAGS "${MPI_LINK_FLAGS}" HIP_SEPARABLE_COMPILATION ON LINKER_LANGUAGE CXX HIP_RESOLVE_DEVICE_SYMBOLS ON RUNTIME_OUTPUT_DIRECTORY "testing")
elseif (USE_HIP_NVIDIA)
    add_executable(simpleFunctorTest src/testing/main_simpleFunctorTest.cpp src/base/communication/communicationBase_mpi.cpp src/base/gutils.cpp)
    add_executable(_simpleFunctorTest src/testing/main_simpleFunctorTest.cpp src/base/communication/communicationBase_mpi.cpp src/base/gutils.cpp)
    set_target_properties(simpleFunctorTest _simpleFunctorTest PROPERTIES 
        COMPILE_FLAGS "${MPI_COMPILE_FLAGS}" LINK_FLAGS "${MPI_LINK_FLAGS}"  HIP_SEPARABLE_COMPILATION ON CUDA_SEPARABLE_COMPILATION ON LINKER_LANGUAGE CUDA CUDA_RESOLVE_DEVICE_SYMBOLS ON RUNTIME_OUTPUT_DIRECTORY "testing")
endif()
target_compile_definitions(simpleFunctorTest PRIVATE HALODEPTH_0=1 DOUBLEPREC=1 SINGLEPREC=1 ARCHITECTURE=${ARCHITECTURE} GIT_HASH="${GIT_HASH}")
target_compile_definitions(_simpleFunctorTest PRIVATE HALODEPTH_0=1 DOUBLEPREC=1 SINGLEPREC=1 ARCHITECTURE=${ARCHITECTURE} GIT_HASH="${GIT_HASH}")
add_to_compound_SIMULATeQCD_target(tests simpleFunctorTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_utimesUdaggerTest.cpp)
add_SIMULATeQCD_executable(utimesUdaggerTest src/testing/main_utimesUdaggerTest.cpp)
set_SIMULATeQCD_property(utimesUdaggerTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(utimesUdaggerTest PRIVATE HALODEPTH_0=1 HALODEPTH_1=1 HALODEPTH_2=1 DOUBLEPREC=1 COMP_R18=1 SINGLEPREC=1 ${ALL_NSTACK} ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(tests utimesUdaggerTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_weinbergTopTest.cpp src/modules/observables/topology.cpp src/modules/observables/weinberg.cpp src/modules/gauge_updates/pureGaugeUpdates.cpp)
add_SIMULATeQCD_executable(weinbergTopTest src/testing/main_weinbergTopTest.cpp src/modules/observables/topology.cpp src/modules/observables/weinberg.cpp src/modules/gauge_updates/pureGaugeUpdates.cpp)
set_SIMULATeQCD_property(weinbergTopTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(weinbergTopTest PRIVATE HALODEPTH_1=1 HALODEPTH_2=1 HALODEPTH_3=1 SINGLEPREC=1 DOUBLEPREC=1 COMP_R18=1 WILSON_FLOW=1 ZEUTHEN_FLOW=0 FIXED_STEPSIZE=1 ADAPTIVE_STEPSIZE=0)
add_to_compound_SIMULATeQCD_target(tests weinbergTopTest)

set_SIMULATeQCD_gpu_backend(src/testing/main_wilsonLinesCorrelatorTest.cpp src/modules/gaugeFixing/gfix.cpp src/modules/observables/wilsonLineCorrelatorMultiGPU.cpp)
add_SIMULATeQCD_executable(wilsonLinesCorrelatorTest src/testing/main_wilsonLinesCorrelatorTest.cpp src/modules/gaugeFixing/gfix.cpp src/modules/observables/wilsonLineCorrelatorMultiGPU.cpp )
set_SIMULATeQCD_property(wilsonLinesCorrelatorTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(wilsonLinesCorrelatorTest PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 LAYOUT_ALL=1 WILSON_FLOW=1 FIXED_STEPSIZE=1)
add_to_compound_SIMULATeQCD_target(tests wilsonLinesCorrelatorTest)


set_SIMULATeQCD_gpu_backend(src/testing/main_maximalCenterGaugeFixingTest.cpp)
add_SIMULATeQCD_executable(maximalCenterGaugeFixingTest src/testing/main_maximalCenterGaugeFixingTest.cpp ${SOURCE_FILES_GFIX})
set_SIMULATeQCD_property(maximalCenterGaugeFixingTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(maximalCenterGaugeFixingTest PRIVATE HALODEPTH_0=1 HALODEPTH_2=1 DOUBLEPREC=1 COMP_R18=1 WILSON_FLOW=1 FIXED_STEPSIZE=1)
add_to_compound_SIMULATeQCD_target(tests maximalCenterGaugeFixingTest)


#set_SIMULATeQCD_gpu_backend(src/testing/main_mesonsWilsonCloverWaveP_test.cpp src/experimental/DWilson.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp src/modules/hyp/hypSmearing.cpp src/experimental/fourierNon2.cpp src/modules/gaugeFixing/gfix.cpp)
#add_SIMULATeQCD_executable(MesonsWilsonCloverWaveP_test src/testing/main_mesonsWilsonCloverWaveP_test.cpp src/experimental/DWilson.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp src/modules/hyp/hypSmearing.cpp src/experimental/fourierNon2.cpp src/modules/gaugeFixing/gfix.cpp)
#set_SIMULATeQCD_property(MesonsWilsonCloverWaveP_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
#SIMULATeQCD_target_compile_definitions(MesonsWilsonCloverWaveP_test PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 NSTACKS_4=1 NSTACKS_12=1 WILSON_FLOW=1 FIXED_STEPSIZE=1 ${ALL_LAYOUTS})
#add_to_compound_SIMULATeQCD_target(applications MesonsWilsonCloverWaveP_test)

set_SIMULATeQCD_gpu_backend(src/testing/main_MesonsWilsonCloverP_test.cpp src/experimental/fourierNon2.cpp src/experimental/DWilson.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp src/modules/hyp/hypSmearing.cpp)
add_SIMULATeQCD_executable(MesonsWilsonCloverP_test src/testing/main_MesonsWilsonCloverP_test.cpp src/experimental/fourierNon2.cpp src/experimental/DWilson.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp src/modules/hyp/hypSmearing.cpp)
set_SIMULATeQCD_property(MesonsWilsonCloverP_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "testing")
SIMULATeQCD_target_compile_definitions(MesonsWilsonCloverP_test PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 NSTACKS_4=1 NSTACKS_12=1 WILSON_FLOW=1 FIXED_STEPSIZE=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(applications MesonsWilsonCloverP_test)


#-------------------------------------------------------------------------------------COMPILATION DEFINITIONS: PROFILING


set_SIMULATeQCD_gpu_backend(src/profiling/main_colorElectricMagneticCloverBenchmark.cpp ${SOURCE_FILES_COLORELECTRICMAGNETICCLOVERTEST})
add_SIMULATeQCD_executable(colorElectricMagneticCloverBenchmark src/profiling/main_colorElectricMagneticCloverBenchmark.cpp ${SOURCE_FILES_COLORELECTRICMAGNETICCLOVERTEST})
set_SIMULATeQCD_property(colorElectricMagneticCloverBenchmark PROPERTIES RUNTIME_OUTPUT_DIRECTORY "profiling")
SIMULATeQCD_target_compile_definitions(colorElectricMagneticCloverBenchmark PRIVATE HALODEPTH_1=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(profilers colorElectricMagneticCloverBenchmark)

set_SIMULATeQCD_gpu_backend(src/profiling/main_fieldStrengthTensorBenchmark.cpp)
add_SIMULATeQCD_executable(fieldStrengthTensorBenchmark src/profiling/main_fieldStrengthTensorBenchmark.cpp)
set_SIMULATeQCD_property(fieldStrengthTensorBenchmark PROPERTIES RUNTIME_OUTPUT_DIRECTORY "profiling")
SIMULATeQCD_target_compile_definitions(fieldStrengthTensorBenchmark PRIVATE HALODEPTH_1=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(profilers fieldStrengthTensorBenchmark)

set_SIMULATeQCD_gpu_backend(src/profiling/main_forceProfiling.cpp ${SOURCE_FILES_DSLASH} src/modules/inverter/inverter.cpp src/modules/hisq/hisqForce.cpp)
add_SIMULATeQCD_executable(forceProfiling src/profiling/main_forceProfiling.cpp ${SOURCE_FILES_DSLASH} src/modules/inverter/inverter.cpp src/modules/hisq/hisqForce.cpp)
set_SIMULATeQCD_property(forceProfiling PROPERTIES RUNTIME_OUTPUT_DIRECTORY "profiling")
SIMULATeQCD_target_compile_definitions(forceProfiling PRIVATE HALODEPTHSPIN_4=1 HALODEPTH_2=1 SINGLEPREC=1 COMP_R18=1 COMP_R14=1 COMP_U3R14=1 NSTACKS_1=1 NSTACKS_12=1 NSTACKS_14=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(profilers forceProfiling)

set_SIMULATeQCD_gpu_backend(src/profiling/main_7linkprof.cpp ${SOURCE_FILES_DSLASH})
add_SIMULATeQCD_executable(7linkprof src/profiling/main_7linkprof.cpp ${SOURCE_FILES_DSLASH})
set_SIMULATeQCD_property(7linkprof PROPERTIES RUNTIME_OUTPUT_DIRECTORY "profiling")
SIMULATeQCD_target_compile_definitions(7linkprof PRIVATE HALODEPTHSPIN_4=1 HALODEPTH_2=1 SINGLEPREC=1 DOUBLEPREC=1 COMP_R18=1 COMP_R14=1 COMP_U3R14=1 NSTACKS_1=1 NSTACKS_12=1 NSTACKS_14=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(profilers 7linkprof)

set_SIMULATeQCD_gpu_backend(src/profiling/main_axpy.cpp src/spinor/spinorfield.cpp)
add_SIMULATeQCD_executable(axpy src/profiling/main_axpy.cpp src/spinor/spinorfield.cpp)
set_SIMULATeQCD_property(axpy PROPERTIES RUNTIME_OUTPUT_DIRECTORY "profiling")
SIMULATeQCD_target_compile_definitions(axpy PRIVATE HALODEPTHSPIN_4=1 HALODEPTH_2=1  SINGLEPREC=1 COMP_R18=1 COMP_R14=1 COMP_U3R14=1 NSTACKS_1=1 NSTACKS_12=1 NSTACKS_14=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(profilers axpy)



set_SIMULATeQCD_gpu_backend(src/profiling/main_triad.cpp src/spinor/spinorfield.cpp)
add_SIMULATeQCD_executable(triad src/profiling/main_triad.cpp src/spinor/spinorfield.cpp)
set_SIMULATeQCD_property(triad PROPERTIES RUNTIME_OUTPUT_DIRECTORY "profiling")
SIMULATeQCD_target_compile_definitions(triad PRIVATE HALODEPTHSPIN_2=1 HALODEPTH_2=1 SINGLEPREC=1 DOUBLEPREC=1 COMP_R18=1 COMP_R14=1 COMP_U3R14=1 NSTACKS_1=1 NSTACKS_12=1 NSTACKS_14=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(profilers triad)

set_SIMULATeQCD_gpu_backend(src/profiling/main_hbor_benchmark.cpp src/modules/gauge_updates/pureGaugeUpdates.cpp)
add_SIMULATeQCD_executable(hbor_benchmark src/profiling/main_hbor_benchmark.cpp src/modules/gauge_updates/pureGaugeUpdates.cpp)
set_SIMULATeQCD_property(hbor_benchmark PROPERTIES RUNTIME_OUTPUT_DIRECTORY "profiling")
SIMULATeQCD_target_compile_definitions(hbor_benchmark PRIVATE HALODEPTH_1=1 DOUBLEPREC=1 SINGLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(profilers hbor_benchmark)

set_SIMULATeQCD_gpu_backend(src/profiling/main_inverterProfiling.cpp ${SOURCE_FILES_DSLASH} src/modules/inverter/inverter.cpp) 
add_SIMULATeQCD_executable(inverterProf src/profiling/main_inverterProfiling.cpp ${SOURCE_FILES_DSLASH} src/modules/inverter/inverter.cpp) 
set_SIMULATeQCD_property(inverterProf PROPERTIES RUNTIME_OUTPUT_DIRECTORY "profiling")
SIMULATeQCD_target_compile_definitions(inverterProf PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_4=1 DOUBLEPREC=1 COMP_R18=1 COMP_U3R14=1 COMP_R14=1 SINGLEPREC=1 NSTACKS_1=1 NSTACKS_14=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(profilers inverterProf)

set_SIMULATeQCD_gpu_backend(src/profiling/main_cgprofiling.cpp src/modules/dslash/dslash.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp) 
add_SIMULATeQCD_executable(cgProf src/profiling/main_cgprofiling.cpp  src/modules/dslash/dslash.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp) 
set_SIMULATeQCD_property(cgProf PROPERTIES RUNTIME_OUTPUT_DIRECTORY "profiling")
SIMULATeQCD_target_compile_definitions(cgProf PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_4=1 DOUBLEPREC=1 COMP_R18=1 COMP_U3R14=1 COMP_R14=1 SINGLEPREC=1 NSTACKS_1=1 NSTACKS_14=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(profilers cgProf)


if (USE_TILED_MULTIRHS)
set_SIMULATeQCD_gpu_backend(src/profiling/main_mrhsDSlashProf.cpp src/modules/dslash/dslash.cpp src/spinor/spinorfield.cpp) 
add_SIMULATeQCD_executable(multiRHSProf src/profiling/main_mrhsDSlashProf.cpp src/modules/dslash/dslash.cpp src/spinor/spinorfield.cpp)
set_SIMULATeQCD_property(multiRHSProf PROPERTIES RUNTIME_OUTPUT_DIRECTORY "profiling")
SIMULATeQCD_target_compile_definitions(multiRHSProf PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_4=1 COMP_R18=1 COMP_U3R14=1 SINGLEPREC=1 DOUBLEPREC=1 NSTACKS_1=1 NSTACKS_2=1 NSTACKS_3=1 NSTACKS_4=1 NSTACKS_5=1 NSTACKS_6=1 NSTACKS_8=1 NSTACKS_10=1 NSTACKS_12=1 NSTACKS_15=1 NSTACKS_16=1 ${ALL_NSTACK_BLOCK} LAYOUT_EVEN=1 LAYOUT_ODD=1 GIT_HASH="${GIT_HASH}")
add_to_compound_SIMULATeQCD_target(profilers multiRHSProf)
else()
set_SIMULATeQCD_gpu_backend(src/profiling/main_mrhsDSlashProf.cpp src/modules/dslash/dslash.cpp src/spinor/spinorfield.cpp) 
add_SIMULATeQCD_executable(multiRHSProf src/profiling/main_mrhsDSlashProf.cpp src/modules/dslash/dslash.cpp src/spinor/spinorfield.cpp)
set_SIMULATeQCD_property(multiRHSProf PROPERTIES RUNTIME_OUTPUT_DIRECTORY "profiling")
SIMULATeQCD_target_compile_definitions(multiRHSProf PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_4=1 COMP_R18=1 COMP_U3R14=1 SINGLEPREC=1 NSTACKS_1=1 NSTACKS_4=1 NSTACKS_12=1 NSTACKS_BLOCK_1=1 NSTACKS_BLOCK_2=1 NSTACKS_BLOCK_4=1 LAYOUT_EVEN=1 LAYOUT_ODD=1 GIT_HASH="${GIT_HASH}")
add_to_compound_SIMULATeQCD_target(profilers multiRHSProf)
endif()



if (NOT USE_HIP)
set_SIMULATeQCD_gpu_backend(src/profiling/main_half_prec_dslash_profile.cpp ${SOURCE_FILES_DSLASH}) 
add_SIMULATeQCD_executable(multiRHSProf_half src/profiling/main_half_prec_dslash_profile.cpp ${SOURCE_FILES_DSLASH}) 
set_SIMULATeQCD_property(multiRHSProf_half PROPERTIES RUNTIME_OUTPUT_DIRECTORY "profiling")
SIMULATeQCD_target_compile_definitions(multiRHSProf_half PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_4=1 COMP_R18=1 COMP_U3R14=1 COMP_R14=1 SINGLEPREC=1 HALFPREC=1 ${ALL_NSTACK} ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(profilers multiRHSProf_half)
endif()


#--------------------------------------------------------------------------------------COMPILATION DEFINITIONS: EXAMPLES


set_SIMULATeQCD_gpu_backend(src/examples/main_gradientFlow_example.cpp)
add_SIMULATeQCD_executable(gradientFlow_example src/examples/main_gradientFlow_example.cpp)
set_SIMULATeQCD_property(gradientFlow_example PROPERTIES RUNTIME_OUTPUT_DIRECTORY "examples")
SIMULATeQCD_target_compile_definitions(gradientFlow_example PRIVATE HALODEPTH_3=1 DOUBLEPREC=1 COMP_R18=1 ADAPTIVE_STEPSIZE=1 ZEUTHEN_FLOW=1)
add_to_compound_SIMULATeQCD_target(examples gradientFlow_example)

set_SIMULATeQCD_gpu_backend(src/examples/main_plaquette.cpp)
add_SIMULATeQCD_executable(plaquette src/examples/main_plaquette.cpp)
set_SIMULATeQCD_property(plaquette PROPERTIES RUNTIME_OUTPUT_DIRECTORY "examples")
SIMULATeQCD_target_compile_definitions(plaquette PRIVATE HALODEPTH_1=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(examples plaquette)

set_SIMULATeQCD_gpu_backend(src/examples/main_polyakovloop.cpp)
add_SIMULATeQCD_executable(polyakovLoop src/examples/main_polyakovloop.cpp)
set_SIMULATeQCD_property(polyakovLoop PROPERTIES RUNTIME_OUTPUT_DIRECTORY "examples")
SIMULATeQCD_target_compile_definitions(polyakovLoop PRIVATE HALODEPTH_1=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(examples polyakovLoop)

set_SIMULATeQCD_gpu_backend(src/examples/main_wilson_lines_fields.cpp src/modules/gaugeFixing/gfix.cpp)
add_SIMULATeQCD_executable(wilsonLinesFields src/examples/main_wilson_lines_fields.cpp src/modules/gaugeFixing/gfix.cpp)
set_SIMULATeQCD_property(wilsonLinesFields PROPERTIES RUNTIME_OUTPUT_DIRECTORY "examples")
SIMULATeQCD_target_compile_definitions(wilsonLinesFields PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 LAYOUT_ALL=1)
add_to_compound_SIMULATeQCD_target(examples wilsonLinesFields)

set_SIMULATeQCD_gpu_backend(src/examples/main_wilson_lines_fields_stacked_shared.cpp src/modules/gaugeFixing/gfix.cpp)
add_SIMULATeQCD_executable(wilsonLinesFieldsShared src/examples/main_wilson_lines_fields_stacked_shared.cpp src/modules/gaugeFixing/gfix.cpp)
set_SIMULATeQCD_property(wilsonLinesFieldsShared PROPERTIES RUNTIME_OUTPUT_DIRECTORY "examples")
SIMULATeQCD_target_compile_definitions(wilsonLinesFieldsShared PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 LAYOUT_ALL=1)
add_to_compound_SIMULATeQCD_target(examples wilsonLinesFieldsShared)

#---------------------------------------------------------------------------COMPILATION TARGET DEFINITIONS: EXPERIMENTAL

set_SIMULATeQCD_gpu_backend(src/experimental/wilsonLoop/main_wilsonLoop.cpp src/modules/gaugeFixing/gfix.cpp src/modules/observables/wilsonLineCorrelatorMultiGPU.cpp)
add_SIMULATeQCD_executable(wilsonLoop src/experimental/wilsonLoop/main_wilsonLoop.cpp src/modules/gaugeFixing/gfix.cpp src/modules/observables/wilsonLineCorrelatorMultiGPU.cpp )
set_SIMULATeQCD_property(wilsonLoop PROPERTIES RUNTIME_OUTPUT_DIRECTORY "experimental")
SIMULATeQCD_target_compile_definitions(wilsonLoop PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 LAYOUT_ALL=1 WILSON_FLOW=1 FIXED_STEPSIZE=1)
add_to_compound_SIMULATeQCD_target(experimental wilsonLoop)

set_SIMULATeQCD_gpu_backend(src/experimental/wilsonDslash/main_wilsonTest.cpp src/experimental/wilsonDslash/fullSpinorfield.cpp src/spinor/spinorfield.cpp)
add_SIMULATeQCD_executable(wilsonTest src/experimental/wilsonDslash/main_wilsonTest.cpp src/experimental/wilsonDslash/fullSpinorfield.cpp src/spinor/spinorfield.cpp)
set_SIMULATeQCD_property(wilsonTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "experimental")
SIMULATeQCD_target_compile_definitions(wilsonTest PRIVATE HALODEPTH_0=1 DOUBLEPREC=1 COMP_R18=1 SINGLEPREC=1 NSTACKS_1=1 LAYOUT_ALL=1)
add_to_compound_SIMULATeQCD_target(experimental wilsonTest)

set_SIMULATeQCD_gpu_backend(src/experimental/wilsonDslash/main_printWilsonDslash.cpp src/experimental/wilsonDslash/fullSpinorfield.cpp src/spinor/spinorfield.cpp)
add_SIMULATeQCD_executable(printWilsonDslash src/experimental/wilsonDslash/main_printWilsonDslash.cpp src/experimental/wilsonDslash/fullSpinorfield.cpp src/spinor/spinorfield.cpp)
set_SIMULATeQCD_property(printWilsonDslash PROPERTIES RUNTIME_OUTPUT_DIRECTORY "experimental")
SIMULATeQCD_target_compile_definitions(printWilsonDslash PRIVATE HALODEPTH_0=1 DOUBLEPREC=1 COMP_R18=1 SINGLEPREC=1 NSTACKS_1=1 LAYOUT_ALL=1)
add_to_compound_SIMULATeQCD_target(experimental printWilsonDslash)

set_SIMULATeQCD_gpu_backend(src/experimental/main_wilsonTest.cpp src/experimental/DWilson.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp)
add_SIMULATeQCD_executable(wilsonClover src/experimental/main_wilsonTest.cpp src/experimental/DWilson.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp)
set_SIMULATeQCD_property(wilsonClover PROPERTIES RUNTIME_OUTPUT_DIRECTORY "experimental")
SIMULATeQCD_target_compile_definitions(wilsonClover PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 NSTACKS_12=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(experimental wilsonClover)

set_SIMULATeQCD_gpu_backend(src/experimental/main_wilsonCloverPionTest.cpp src/experimental/DWilson.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp)
add_SIMULATeQCD_executable(wilsonCloverPionTest src/experimental/main_wilsonCloverPionTest.cpp src/experimental/DWilson.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp)
set_SIMULATeQCD_property(wilsonCloverPionTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "experimental")
SIMULATeQCD_target_compile_definitions(wilsonCloverPionTest PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 NSTACKS_4=1 NSTACKS_12=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(experimental wilsonCloverPionTest)




#---------------------------------------------------------------------------COMPILATION TARGET DEFINITIONS: APPLICATIONS


set_SIMULATeQCD_gpu_backend(src/applications/main_configConverter.cpp)
add_SIMULATeQCD_executable(configConverter src/applications/main_configConverter.cpp) 
set_SIMULATeQCD_property(configConverter PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
SIMULATeQCD_target_compile_definitions(configConverter PRIVATE HALODEPTH_0=1 HALODEPTH_2=1 SINGLEPREC=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 LAYOUT_ALL=1)
add_to_compound_SIMULATeQCD_target(applications configConverter)

add_SIMULATeQCD_executable(checkConf src/applications/main_checkConf.cpp)
set_SIMULATeQCD_property(checkConf PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
SIMULATeQCD_target_compile_definitions(checkConf PRIVATE HALODEPTH_0=1 COMP_R18=1 SINGLEPREC=1 DOUBLEPREC=1 CPUONLY=1)
add_to_compound_SIMULATeQCD_target(applications checkConf)

add_SIMULATeQCD_executable(checkRand src/applications/main_checkRand.cpp)
set_SIMULATeQCD_property(checkRand PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
SIMULATeQCD_target_compile_definitions(checkRand PRIVATE HALODEPTH_0=1 CPUONLY=1)
add_to_compound_SIMULATeQCD_target(applications checkRand)

set_SIMULATeQCD_gpu_backend(src/applications/main_generateQuenched.cpp) 
add_SIMULATeQCD_executable(generateQuenched src/applications/main_generateQuenched.cpp ${SOURCE_FILES_GENERATEQUENCHED})
set_SIMULATeQCD_property(generateQuenched PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
SIMULATeQCD_target_compile_definitions(generateQuenched PRIVATE HALODEPTH_1=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(applications generateQuenched)

set_SIMULATeQCD_gpu_backend(src/applications/main_gaugeFixing.cpp) 
add_SIMULATeQCD_executable(gaugeFixing src/applications/main_gaugeFixing.cpp ${SOURCE_FILES_GFIX})
set_SIMULATeQCD_property(gaugeFixing PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
SIMULATeQCD_target_compile_definitions(gaugeFixing PRIVATE HALODEPTH_0=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(applications gaugeFixing)

set_SIMULATeQCD_gpu_backend(src/applications/main_gradientFlow.cpp)
add_SIMULATeQCD_executable(gradientFlow src/applications/main_gradientFlow.cpp ${SOURCE_FILES_GFLOW} ${SOURCE_FILES_GFIX})
set_SIMULATeQCD_property(gradientFlow PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications") 
SIMULATeQCD_target_compile_definitions(gradientFlow PRIVATE COMP_R18=1 HALODEPTH_1=1 HALODEPTH_2=1 HALODEPTH_3=1 DOUBLEPREC=1 WILSON_FLOW=1 ZEUTHEN_FLOW=1 FIXED_STEPSIZE=1 ADAPTIVE_STEPSIZE=1)
add_to_compound_SIMULATeQCD_target(applications gradientFlow)

set_SIMULATeQCD_gpu_backend(src/applications/main_measureHadrons.cpp)
add_SIMULATeQCD_executable(measureHadrons src/applications/main_measureHadrons.cpp ${SOURCE_FILES_MEASUREHADRONS})
set_SIMULATeQCD_property(measureHadrons PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
SIMULATeQCD_target_compile_definitions(measureHadrons PRIVATE COMP_R18=1 HALODEPTH_2=1 HALODEPTHSPIN_4=1 DOUBLEPREC=1 COMP_U3R14=1 COMP_R14=1 NSTACKS_1=1 NSTACKS_3=1 ${ALL_LAYOUTS})

set_SIMULATeQCD_gpu_backend(src/applications/main_polSuscRenorm.cpp)
add_SIMULATeQCD_executable(polSuscRenorm src/applications/main_polSuscRenorm.cpp src/modules/observables/polyakovLoop.cpp)
set_SIMULATeQCD_property(polSuscRenorm PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
SIMULATeQCD_target_compile_definitions(polSuscRenorm PRIVATE HALODEPTH_0=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(applications polSuscRenorm)

set_SIMULATeQCD_gpu_backend(src/applications/main_rhmc.cpp)
add_SIMULATeQCD_executable(rhmc src/applications/main_rhmc.cpp ${SOURCE_FILES_RHMC})
set_SIMULATeQCD_property(rhmc PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
SIMULATeQCD_target_compile_definitions(rhmc PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_4=1 DOUBLEPREC=1 SINGLEPREC=1 COMP_R18=1 COMP_R14=1 COMP_U3R14=1 NSTACKS_1=1 NSTACKS_10=1 NSTACKS_12=1 NSTACKS_14=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(applications rhmc)

set_SIMULATeQCD_gpu_backend(src/applications/main_sampleTopology.cpp)
add_SIMULATeQCD_executable(sampleTopology src/applications/main_sampleTopology.cpp ${SOURCE_FILES_GFLOW} ${SOURCE_FILES_GENERATEQUENCHED})
set_SIMULATeQCD_property(sampleTopology PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
SIMULATeQCD_target_compile_definitions(sampleTopology PRIVATE COMP_R18=1 HALODEPTH_1=1 HALODEPTH_2=1 HALODEPTH_3=1 DOUBLEPREC=1 WILSON_FLOW=1 ZEUTHEN_FLOW=1 FIXED_STEPSIZE=1 ADAPTIVE_STEPSIZE=1)
add_to_compound_SIMULATeQCD_target(applications sampleTopology)

set_SIMULATeQCD_gpu_backend(src/applications/main_sublatticeUpdates.cpp)
add_SIMULATeQCD_executable(sublatticeUpdates src/applications/main_sublatticeUpdates.cpp ${SOURCE_FILES_SUBLATTICEUPDATES})
set_SIMULATeQCD_property(sublatticeUpdates PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
SIMULATeQCD_target_compile_definitions(sublatticeUpdates PRIVATE HALODEPTH_1=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(applications sublatticeUpdates)

set_SIMULATeQCD_gpu_backend(src/applications/main_wilsonLinesCorrelatorMultiGPUStacked.cpp src/modules/gaugeFixing/gfix.cpp src/modules/observables/wilsonLineCorrelatorMultiGPU.cpp src/modules/hyp/hypSmearing.cpp)
add_SIMULATeQCD_executable(wilsonLinesCorrelatorMultiGPUStacked src/applications/main_wilsonLinesCorrelatorMultiGPUStacked.cpp src/modules/gaugeFixing/gfix.cpp src/modules/observables/wilsonLineCorrelatorMultiGPU.cpp src/modules/hyp/hypSmearing.cpp)
set_SIMULATeQCD_property(wilsonLinesCorrelatorMultiGPUStacked PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
SIMULATeQCD_target_compile_definitions(wilsonLinesCorrelatorMultiGPUStacked PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 LAYOUT_ALL=1 WILSON_FLOW=1 FIXED_STEPSIZE=1)
add_to_compound_SIMULATeQCD_target(applications wilsonLinesCorrelatorMultiGPUStacked)


set_SIMULATeQCD_gpu_backend(src/applications/main_maximalCenterGaugeFixing.cpp)
add_SIMULATeQCD_executable(maximalCenterGaugeFixing src/applications/main_maximalCenterGaugeFixing.cpp ${SOURCE_FILES_GFIX})
set_SIMULATeQCD_property(maximalCenterGaugeFixing PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
SIMULATeQCD_target_compile_definitions(maximalCenterGaugeFixing PRIVATE HALODEPTH_0=1 HALODEPTH_2=1 DOUBLEPREC=1 COMP_R18=1 WILSON_FLOW=1 FIXED_STEPSIZE=1)
add_to_compound_SIMULATeQCD_target(applications maximalCenterGaugeFixing)


set_SIMULATeQCD_gpu_backend(src/applications/main_MesonsWilsonClover.cpp src/experimental/DWilson.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp src/modules/hyp/hypSmearing.cpp)
add_SIMULATeQCD_executable(MesonsWilsonClover src/applications/main_MesonsWilsonClover.cpp src/experimental/DWilson.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp src/modules/hyp/hypSmearing.cpp)
set_SIMULATeQCD_property(MesonsWilsonClover PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
SIMULATeQCD_target_compile_definitions(MesonsWilsonClover PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 NSTACKS_2=1 NSTACKS_4=1 NSTACKS_12=1 WILSON_FLOW=1 ZEUTHEN_FLOW=1 FIXED_STEPSIZE=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(applications MesonsWilsonClover)

set_SIMULATeQCD_gpu_backend(src/applications/main_MesonsWilsonCloverHost.cpp src/experimental/DWilson.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp src/modules/hyp/hypSmearing.cpp)
add_SIMULATeQCD_executable(MesonsWilsonCloverHost src/applications/main_MesonsWilsonCloverHost.cpp src/experimental/DWilson.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp src/modules/hyp/hypSmearing.cpp)
set_SIMULATeQCD_property(MesonsWilsonCloverHost PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
SIMULATeQCD_target_compile_definitions(MesonsWilsonCloverHost PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 NSTACKS_2=1 NSTACKS_4=1 NSTACKS_12=1 WILSON_FLOW=1 ZEUTHEN_FLOW=1 FIXED_STEPSIZE=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(applications MesonsWilsonCloverHost)


set_SIMULATeQCD_gpu_backend(src/applications/main_MesonsWilsonCloverP.cpp src/experimental/fourierNon2.cpp src/experimental/DWilson.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp src/modules/hyp/hypSmearing.cpp)
add_SIMULATeQCD_executable(MesonsWilsonCloverP src/applications/main_MesonsWilsonCloverP.cpp src/experimental/fourierNon2.cpp src/experimental/DWilson.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp src/modules/hyp/hypSmearing.cpp)
set_SIMULATeQCD_property(MesonsWilsonCloverP PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
SIMULATeQCD_target_compile_definitions(MesonsWilsonCloverP PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 NSTACKS_2=1 NSTACKS_4=1 NSTACKS_12=1 WILSON_FLOW=1 FIXED_STEPSIZE=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(applications MesonsWilsonCloverP)


set_SIMULATeQCD_gpu_backend(src/applications/main_mesonsWilsonCloverWave.cpp src/experimental/DWilson.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp src/modules/hyp/hypSmearing.cpp src/experimental/fourierNon2.cpp src/modules/gaugeFixing/gfix.cpp)
add_SIMULATeQCD_executable(MesonsWilsonCloverWave src/applications/main_mesonsWilsonCloverWave.cpp src/experimental/DWilson.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp src/modules/hyp/hypSmearing.cpp src/experimental/fourierNon2.cpp src/modules/gaugeFixing/gfix.cpp)
set_SIMULATeQCD_property(MesonsWilsonCloverWave PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
SIMULATeQCD_target_compile_definitions(MesonsWilsonCloverWave PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 NSTACKS_2=1 NSTACKS_4=1 NSTACKS_12=1 WILSON_FLOW=1 FIXED_STEPSIZE=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(applications MesonsWilsonCloverWave)

set_SIMULATeQCD_gpu_backend(src/applications/main_mesonsWilsonCloverWaveHost.cpp src/experimental/DWilson.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp src/modules/hyp/hypSmearing.cpp src/experimental/fourierNon2.cpp src/modules/gaugeFixing/gfix.cpp)
add_SIMULATeQCD_executable(MesonsWilsonCloverWaveHost src/applications/main_mesonsWilsonCloverWaveHost.cpp src/experimental/DWilson.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp src/modules/hyp/hypSmearing.cpp src/experimental/fourierNon2.cpp src/modules/gaugeFixing/gfix.cpp)
set_SIMULATeQCD_property(MesonsWilsonCloverWaveHost PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
SIMULATeQCD_target_compile_definitions(MesonsWilsonCloverWaveHost PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 NSTACKS_2=1 NSTACKS_4=1 NSTACKS_12=1 WILSON_FLOW=1 FIXED_STEPSIZE=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(applications MesonsWilsonCloverWaveHost)


set_SIMULATeQCD_gpu_backend(src/applications/main_mesonsWilsonCloverWaveP.cpp src/experimental/DWilson.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp src/modules/hyp/hypSmearing.cpp src/experimental/fourierNon2.cpp src/modules/gaugeFixing/gfix.cpp)
add_SIMULATeQCD_executable(MesonsWilsonCloverWaveP src/applications/main_mesonsWilsonCloverWaveP.cpp src/experimental/DWilson.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/modules/inverter/inverter.cpp src/modules/hyp/hypSmearing.cpp src/experimental/fourierNon2.cpp src/modules/gaugeFixing/gfix.cpp)
set_SIMULATeQCD_property(MesonsWilsonCloverWaveP PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
SIMULATeQCD_target_compile_definitions(MesonsWilsonCloverWaveP PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 NSTACKS_2=1 NSTACKS_4=1 NSTACKS_12=1 WILSON_FLOW=1 FIXED_STEPSIZE=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(applications MesonsWilsonCloverWaveP)


#set_SIMULATeQCD_gpu_backend(src/applications/main_fourier.cpp src/experimental/DWilson.cpp src/modules/inverter/inverter.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/experimental/fourier.cpp)
#add_SIMULATeQCD_executable(fourier src/applications/main_fourier.cpp src/experimental/DWilson.cpp src/modules/inverter/inverter.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/experimental/fourier.cpp)
#set_SIMULATeQCD_property(fourier PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
#SIMULATeQCD_target_compile_definitions(fourier PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 NSTACKS_4=1 NSTACKS_12=1 ${ALL_LAYOUTS})
#add_to_compound_SIMULATeQCD_target(applications fourier)

#set_SIMULATeQCD_gpu_backend(src/applications/main_fourier.cpp src/experimental/DWilson.cpp src/modules/inverter/inverter.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/experimental/fourierTime.cpp)
#add_SIMULATeQCD_executable(fourier src/applications/main_fourier.cpp src/experimental/DWilson.cpp src/modules/inverter/inverter.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/experimental/fourierTime.cpp)
#set_SIMULATeQCD_property(fourier PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
#SIMULATeQCD_target_compile_definitions(fourier PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 NSTACKS_4=1 NSTACKS_12=1 ${ALL_LAYOUTS})
#add_to_compound_SIMULATeQCD_target(applications fourier)

#set_SIMULATeQCD_gpu_backend(src/applications/main_fourier.cpp src/experimental/DWilson.cpp src/modules/inverter/inverter.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/experimental/fourierTimeSplit.cpp)
#add_SIMULATeQCD_executable(fourier src/applications/main_fourier.cpp src/experimental/DWilson.cpp src/modules/inverter/inverter.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/experimental/fourierTimeSplit.cpp)
#set_SIMULATeQCD_property(fourier PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
#SIMULATeQCD_target_compile_definitions(fourier PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 NSTACKS_4=1 NSTACKS_12=1 ${ALL_LAYOUTS})
#add_to_compound_SIMULATeQCD_target(applications fourier)

set_SIMULATeQCD_gpu_backend(src/applications/main_fourier.cpp src/experimental/DWilson.cpp src/modules/inverter/inverter.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/experimental/fourierNon2.cpp)
add_SIMULATeQCD_executable(fourier src/applications/main_fourier.cpp src/experimental/DWilson.cpp src/modules/inverter/inverter.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp src/experimental/fourierNon2.cpp)
set_SIMULATeQCD_property(fourier PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
SIMULATeQCD_target_compile_definitions(fourier PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 NSTACKS_4=1 NSTACKS_12=1 ${ALL_LAYOUTS})
add_to_compound_SIMULATeQCD_target(applications fourier)

#set_SIMULATeQCD_gpu_backend(src/applications/main_fourierTest.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp)
#add_SIMULATeQCD_executable(fourierTest src/applications/main_fourierTest.cpp src/experimental/source.cpp src/spinor/spinorfield.cpp)
#set_SIMULATeQCD_property(fourierTest PROPERTIES RUNTIME_OUTPUT_DIRECTORY "applications")
#SIMULATeQCD_target_compile_definitions(fourierTest PRIVATE HALODEPTH_2=1 HALODEPTHSPIN_2=1 DOUBLEPREC=1 COMP_R18=1 NSTACKS_1=1 ${ALL_LAYOUTS})
#add_to_compound_SIMULATeQCD_target(applications fourierTest)


#-----------------------------------------------------------------------------------------COMPILATION DEFINITIONS: TOOLS


set_SIMULATeQCD_gpu_backend(src/tools/main_createCorrelatorNorm.cpp)
add_SIMULATeQCD_executable(correlatorNorm src/tools/main_createCorrelatorNorm.cpp)
set_SIMULATeQCD_property(correlatorNorm PROPERTIES RUNTIME_OUTPUT_DIRECTORY "tools")
SIMULATeQCD_target_compile_definitions(correlatorNorm PRIVATE HALODEPTH_0=1 DOUBLEPREC=1 COMP_R18=1)
add_to_compound_SIMULATeQCD_target(tools correlatorNorm)


#------------------------------------------------------------------------ADDITIONAL FIND FUNCTIONS AND TARGETS FOR TOOLS


if(USE_MPFR)
    find_path(GMP_INCLUDE_DIR gmp.h gmpxx.h 
        PATHS ${GMP_PREFIX}/include /usr/include /usr/local/include )

    find_library(GMP_LIBRARY NAMES gmp libgmp 
        PATHS ${GMP_PREFIX}/lib /usr/lib /usr/local/lib)


    if(GMP_INCLUDE_DIR AND GMP_LIBRARY)
        get_filename_component(GMP_LIBRARY_DIR ${GMP_LIBRARY} PATH)
        set(GMP_FOUND TRUE)
    endif()

    if(GMP_FOUND)
        MESSAGE(STATUS "Found GMP: ${GMP_LIBRARY}")
    elseif(GMP_FOUND)
        message(WARNING "Could not find GMP")
    endif()

    # Find MPFR Library

    find_path(MPFR_INCLUDE_DIR mpf2mpfr.h mpfr.h 
        PATHS ${MPFR_PREFIX}/include /usr/include /usr/local/include )

    find_library(MPFR_LIBRARY NAMES mpfr libmpfr 
        PATHS ${MPFR_PREFIX}/lib /usr/lib /usr/local/lib)


    if(MPFR_INCLUDE_DIR AND MPFR_LIBRARY)
        get_filename_component(MPFR_LIBRARY_DIR ${MPFR_LIBRARY} PATH)
        set(MPFR_FOUND TRUE)
    endif()

    if(MPFR_FOUND)
        MESSAGE(STATUS "Found MPFR: ${MPFR_LIBRARY}")
    elseif(MPFR_FOUND)
        message(WARNING "Could not find MPFR")
    endif()

    add_executable(rat_approx src/tools/rational_approx/poly4.C src/tools/rational_approx/alg_remez.C)

    set_target_properties(rat_approx PROPERTIES RUNTIME_OUTPUT_DIRECTORY "tools")
    target_include_directories(rat_approx PUBLIC ${GMP_INCLUDE_DIR} ${MPFR_INCLUDE_DIR})
    target_link_libraries(rat_approx PUBLIC ${MPFR_LIBRARY} ${GMP_LIBRARY})
endif()


#-------------------------------------------------------------------------------------------------------------COPY FILES


file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/test_conf      DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/parameter      DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/scripts        DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
