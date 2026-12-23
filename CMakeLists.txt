cmake_minimum_required(VERSION 3.31)

project(
    iiLocalDiffusion
    VERSION 0.6.3
    DESCRIPTION "A local generative-model pipeline runtime"
    LANGUAGES CXX
)
include(./cmake/ModuleImports.cmake)
# File creation is owned by iiFileProvider.
find_package(iiFileProviderNative 0.8.2 CONFIG REQUIRED HINTS "$ENV{IIFILEPROVIDER_PREFIX}" "$ENV{HOME}/.local/SDK/iiFileProvider")
link_libraries(iiFileProvider::Native)
find_package(iiSDKCore 0.20 CONFIG REQUIRED COMPONENTS Contracts HINTS "$ENV{HOME}/.local/SDK/iiSDKCore")





if(PROJECT_IS_TOP_LEVEL AND CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(_sdk_home "$ENV{HOME}")
    if(_sdk_home STREQUAL "")
        set(_sdk_home "$ENV{USERPROFILE}")
    endif()
    set(CMAKE_INSTALL_PREFIX "${_sdk_home}/.local/SDK/iiLocalDiffusion"
        CACHE PATH "SDK installation prefix" FORCE)
    unset(_sdk_home)
endif()

include(GNUInstallDirs)
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/iiLocalDiffusion" COMPONENT Runtime)
include(CMakePackageConfigHelpers)
include(CheckCXXSourceCompiles)
include(CMakePushCheckState)
option(BUILD_SHARED_LIBS "Build selectable SDK components as shared libraries" ON)
if(EMSCRIPTEN AND BUILD_SHARED_LIBS)
    set_property(GLOBAL PROPERTY TARGET_SUPPORTS_SHARED_LIBS TRUE)
endif()
find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
set(IILD_PACKAGED_CRYPTO OFF)
if(CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND OPENSSL_CRYPTO_LIBRARY MATCHES "\\.dylib$")
    set(IILD_PACKAGED_CRYPTO ON)
    get_filename_component(IILD_CRYPTO_RUNTIME_NAME "${OPENSSL_CRYPTO_LIBRARY}" NAME)
endif()

find_package(json-c CONFIG QUIET)
if(TARGET json-c::json-c)
    set(IILD_JSON_C_TARGET json-c::json-c)
else()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(JSON_C REQUIRED IMPORTED_TARGET json-c>=0.18)
    set(IILD_JSON_C_TARGET PkgConfig::JSON_C)
endif()

cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_LIBRARIES ${IILD_JSON_C_TARGET})
check_cxx_source_compiles([[
#include <json-c/json_c_version.h>
#if JSON_C_VERSION_NUM < ((0 << 16) | (18 << 8))
#error json-c 0.18 or newer is required
#endif
int main() { return 0; }
]] IILD_JSON_C_VERSION_SUPPORTED)
cmake_pop_check_state()
if(NOT IILD_JSON_C_VERSION_SUPPORTED)
    message(FATAL_ERROR "iiLocalDiffusion requires json-c 0.18 or newer")
endif()

if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
endif()
include(cmake/IildTestWorkspace.cmake)
if(BUILD_TESTING)
    add_test(NAME MlxDeploymentTargetTests COMMAND "${CMAKE_COMMAND}"
        "-DIILD_TEST_COMPILER=${CMAKE_CXX_COMPILER}"
        "-DIILD_TEST_SYSROOT=${CMAKE_OSX_SYSROOT}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/MlxDeploymentTargetTests.cmake")
    add_test(NAME DefaultTargetsTests COMMAND "${CMAKE_COMMAND}"
        "-DBUILD_ROOT=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/DefaultTargetsTests.cmake")
endif()
if(WIN32 AND BUILD_TESTING)
    add_executable(WindowsThreadPowerTests tests/WindowsThreadPowerTests.cpp)
    target_compile_features(WindowsThreadPowerTests PRIVATE cxx_std_23)
    add_test(NAME WindowsThreadPowerTests COMMAND WindowsThreadPowerTests)
endif()

option(IILD_BUILD_TOOLS "Build iiLocalDiffusion command-line tools" ${PROJECT_IS_TOP_LEVEL})
option(IILD_INSTALL_PYTHON_REFERENCE "Install the Python generation/merge entry points and reference sources" ON)
if(CMAKE_CROSSCOMPILING)
    set(_iild_filter_python_default OFF)
else()
    set(_iild_filter_python_default ON)
endif()
option(IILD_BUILD_IMAGE_FILTER_PYTHON "Build native Python image-filter objects" ${_iild_filter_python_default})
option(IILD_ENABLE_COREML "Build the Apple Core ML component runtime" ${APPLE})
if(IILD_ENABLE_COREML AND NOT APPLE)
    message(FATAL_ERROR "Core ML requires an Apple platform; set IILD_ENABLE_COREML=OFF")
endif()
include(cmake/IildDependencyLayout.cmake)
include(cmake/IildMlx.cmake)
include(cmake/IildTorch.cmake)
include(cmake/IildNative.cmake)

add_library(iiLocalDiffusion SHARED
    src/Compute/ComputeRuntime.cpp
    src/Compute/CoreMLModel.cpp
    src/Compute/LinearLayer.cpp
    src/Compute/TorchLinearBackend.cpp
    src/Flux/FluxModelManifest.cpp
    src/Generation/GenerationIO.cpp
    src/Generation/ImageFilterGeneration.cpp
    src/Generation/NativeDiffusion.cpp
    src/Generation/NativeUpscaler.cpp
    src/Generation/NativeModelUpscaler.cpp
    src/Generation/NativeDecimal.cpp
    src/Generation/NativeSwinIR.cpp
    src/Generation/NativeUpscalerBridge.cpp
    src/Generation/NativeImageEngineReport.cpp
    src/Generation/NativeImageBridge.cpp
    src/Generation/NativeVideo.cpp
    src/Generation/NativeVideoBridge.cpp
    src/Generation/ImageWatermark.cpp
    src/Generation/PoseProcessing.cpp
    src/Generation/NativePose.cpp
    src/Generation/GenerationDefaults.cpp
    src/Generation/NativeModelInspection.cpp
    src/Generation/NativeVaeInspection.cpp
    src/Generation/NativeTextEncoderInspection.cpp
    src/Generation/NativeImagePackage.cpp
    src/Generation/ImagePackageBridge.cpp
    src/ModelManifest/DiffusionModelManifest.cpp
    src/ModelManifest/ModelManifest.cpp
    src/StableDiffusion/StableDiffusionModelManifest.cpp
)
add_library(iiLocalDiffusion::iiLocalDiffusion ALIAS iiLocalDiffusion)
target_link_libraries(iiLocalDiffusion PUBLIC iiSDKCore::Contracts)
target_compile_definitions(iiLocalDiffusion PRIVATE
    IILD_HAS_NATIVE_DIFFUSION=$<BOOL:${IILD_ENABLE_NATIVE_DIFFUSION}>
    IILD_HAS_MODEL_GPU=$<BOOL:${IILD_ENABLE_NATIVE_DIFFUSION}>
    IILD_MODEL_METAL_ENABLED=$<BOOL:${APPLE}>
    IILD_MODEL_VULKAN_ENABLED=$<BOOL:${SD_VULKAN}>
    IILD_MODEL_DIRECTX_ENABLED=$<BOOL:${IILD_MODEL_GPU_DIRECTX}>
    IILD_NATIVE_CPU_VAE=$<STREQUAL:${CMAKE_SYSTEM_NAME},iOS>)
target_compile_definitions(iiLocalDiffusion PRIVATE
    IILD_BUILD_LIBRARY_DIRECTORY="$<TARGET_FILE_DIR:iiLocalDiffusion>"
    IILD_BUILD_RESOURCE_DIRECTORY="${CMAKE_CURRENT_SOURCE_DIR}/resources/empty")
target_link_libraries(iiLocalDiffusion PRIVATE ${CMAKE_DL_LIBS})
if(IILD_ENABLE_NATIVE_DIFFUSION)
    target_sources(iiLocalDiffusion PRIVATE src/Generation/NativeModelGpu.cpp)
    target_link_libraries(iiLocalDiffusion PRIVATE stable-diffusion zip)
    if(APPLE)
        target_sources(iiLocalDiffusion PRIVATE src/Generation/NativeResources.mm)
        set_source_files_properties(src/Generation/NativeResources.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
        set_target_properties(iiLocalDiffusion PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED YES)
        target_link_libraries(iiLocalDiffusion PRIVATE "-framework Metal" "-framework Foundation")
    endif()
endif()
if(BUILD_TESTING AND NOT CMAKE_CROSSCOMPILING)
    add_executable(NativeDecimalTests tests/NativeDecimalTests.cpp src/Generation/NativeDecimal.cpp)
    target_include_directories(NativeDecimalTests PRIVATE src)
    target_compile_features(NativeDecimalTests PRIVATE cxx_std_23)
    add_test(NAME NativeDecimalTests COMMAND NativeDecimalTests)
    add_executable(NativeNoiseScheduleTests tests/NativeNoiseScheduleTests.cpp)
    target_include_directories(NativeNoiseScheduleTests PRIVATE src)
    target_compile_features(NativeNoiseScheduleTests PRIVATE cxx_std_23)
    add_test(NAME NativeNoiseScheduleTests COMMAND NativeNoiseScheduleTests)
    add_executable(NativeModelCancellationTests tests/NativeModelCancellationTests.cpp
        src/Generation/NativeUpscaler.cpp src/Generation/NativeModelUpscaler.cpp src/Generation/NativeDecimal.cpp src/Generation/NativeSwinIR.cpp)
    target_include_directories(NativeModelCancellationTests PRIVATE src)
    target_compile_features(NativeModelCancellationTests PRIVATE cxx_std_23)
    target_compile_definitions(NativeModelCancellationTests PRIVATE IILD_HAS_NATIVE_DIFFUSION=0 iiLocalDiffusion_EXPORTS)
    target_link_libraries(NativeModelCancellationTests PRIVATE Threads::Threads ${IILD_JSON_C_TARGET})
    iild_resource_test(NativeModelCancellationTests NativeModelCancellationTests "@WORK@")
    add_executable(NativeModelUpscalerTests tests/NativeModelUpscalerTests.cpp)
    target_compile_features(NativeModelUpscalerTests PRIVATE cxx_std_23)
    target_link_libraries(NativeModelUpscalerTests PRIVATE iiLocalDiffusion)
    iild_resource_test(NativeModelUpscalerTests NativeModelUpscalerTests "@WORK@")
    if(IILD_ENABLE_NATIVE_DIFFUSION AND (APPLE OR IILD_MODEL_GPU_DIRECTX OR IILD_MODEL_GPU_VULKAN) AND NOT CMAKE_CROSSCOMPILING)
        add_executable(NativeModelGpuTests tests/NativeModelGpuTests.cpp)
        target_compile_features(NativeModelGpuTests PRIVATE cxx_std_23)
        target_link_libraries(NativeModelGpuTests PRIVATE iiLocalDiffusion)
        if(APPLE)
            iild_resource_test(NativeModelGpuTests NativeModelGpuTests "@WORK@" metal)
            iild_resource_script_test(NativeModelMetalPythonTests "${CMAKE_COMMAND}" -E env
                "IILD_NATIVE_LIBRARY=$<TARGET_FILE:iiLocalDiffusion>" "IILD_TEST_WORKSPACE=@WORK@" "IILD_TEST_GPU=metal"
                "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/NativeModelGpuPythonTests.py")
        endif()
        if(IILD_MODEL_GPU_DIRECTX)
            iild_resource_test(NativeModelDirectXTests NativeModelGpuTests "@WORK@" directx)
            iild_resource_script_test(NativeModelDirectXPythonTests "${CMAKE_COMMAND}" -E env
                "IILD_NATIVE_LIBRARY=$<TARGET_FILE:iiLocalDiffusion>" "IILD_TEST_WORKSPACE=@WORK@" "IILD_TEST_GPU=directx"
                "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/NativeModelGpuPythonTests.py")
        endif()
        if(IILD_MODEL_GPU_VULKAN)
            iild_resource_test(NativeModelVulkanTests NativeModelGpuTests "@WORK@" vulkan)
            iild_resource_script_test(NativeModelVulkanPythonTests "${CMAKE_COMMAND}" -E env
                "IILD_NATIVE_LIBRARY=$<TARGET_FILE:iiLocalDiffusion>" "IILD_TEST_WORKSPACE=@WORK@" "IILD_TEST_GPU=vulkan"
                "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/NativeModelGpuPythonTests.py")
        endif()
    endif()
    if(TARGET ggml-webgpu AND NOT CMAKE_CROSSCOMPILING)
        add_executable(NativeDawnRegistryTests tests/NativeDawnRegistryTests.cpp)
        target_compile_features(NativeDawnRegistryTests PRIVATE cxx_std_23)
        target_compile_definitions(NativeDawnRegistryTests PRIVATE GGML_MAX_NAME=160)
        target_link_libraries(NativeDawnRegistryTests PRIVATE ggml)
        add_test(NAME NativeDawnRegistryTests COMMAND NativeDawnRegistryTests)
    endif()
    add_executable(NativeUpscalerTests tests/NativeUpscalerTests.cpp)
    target_compile_features(NativeUpscalerTests PRIVATE cxx_std_23)
    target_link_libraries(NativeUpscalerTests PRIVATE iiLocalDiffusion)
    add_test(NAME NativeUpscalerTests COMMAND NativeUpscalerTests)
    add_executable(NativeUpscalerNoNativeTests tests/NativeUpscalerTests.cpp src/Generation/NativeUpscaler.cpp)
    target_include_directories(NativeUpscalerNoNativeTests PRIVATE src)
    target_compile_features(NativeUpscalerNoNativeTests PRIVATE cxx_std_23)
    target_compile_definitions(NativeUpscalerNoNativeTests PRIVATE IILD_HAS_NATIVE_DIFFUSION=0 iiLocalDiffusion_EXPORTS)
    target_link_libraries(NativeUpscalerNoNativeTests PRIVATE Threads::Threads)
    add_test(NAME NativeUpscalerNoNativeTests COMMAND NativeUpscalerNoNativeTests)
    iild_resource_script_test(NativeUpscalerPythonTests "${CMAKE_COMMAND}" -E env
        "IILD_NATIVE_LIBRARY=$<TARGET_FILE:iiLocalDiffusion>" "IILD_TEST_WORKSPACE=@WORK@" "${Python3_EXECUTABLE}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/NativeUpscalerPythonTests.py")
    add_executable(PoseProcessingTests tests/PoseProcessingTests.cpp src/Generation/PoseProcessing.cpp)
    target_include_directories(PoseProcessingTests PRIVATE src)
    target_compile_features(PoseProcessingTests PRIVATE cxx_std_23)
    add_test(NAME PoseProcessingTests COMMAND PoseProcessingTests)
    add_executable(NativePoseTests tests/NativePoseTests.cpp)
    target_include_directories(NativePoseTests PRIVATE src)
    target_link_libraries(NativePoseTests PRIVATE iiLocalDiffusion)
    target_compile_features(NativePoseTests PRIVATE cxx_std_23)
    iild_resource_test(NativePoseTests NativePoseTests "@WORK@/native-pose-contract")
    add_executable(ImageParametersTests tests/ImageParametersTests.cpp)
    target_include_directories(ImageParametersTests PRIVATE src)
    target_compile_features(ImageParametersTests PRIVATE cxx_std_23)
    add_test(NAME ImageParametersTests COMMAND ImageParametersTests)
    add_executable(ImageWatermarkTests tests/ImageWatermarkTests.cpp)
    target_link_libraries(ImageWatermarkTests PRIVATE iiLocalDiffusion)
    add_test(NAME ImageWatermarkTests COMMAND ImageWatermarkTests)
    add_executable(NativeTelemetryTests tests/NativeTelemetryTests.cpp)
    target_include_directories(NativeTelemetryTests PRIVATE src)
    target_compile_features(NativeTelemetryTests PRIVATE cxx_std_23)
    target_link_libraries(NativeTelemetryTests PRIVATE Threads::Threads ${IILD_JSON_C_TARGET})
    iild_resource_test(NativeTelemetryTests NativeTelemetryTests "@WORK@/telemetry-contract")
    add_executable(NativeDiffusionTests tests/NativeDiffusionTests.cpp)
    target_link_libraries(NativeDiffusionTests PRIVATE iiLocalDiffusion)
    iild_resource_test(NativeDiffusionTests NativeDiffusionTests "@WORK@/native-contract")
    add_executable(NativeAnimaPackageTests tests/NativeAnimaPackageTests.cpp)
    target_link_libraries(NativeAnimaPackageTests PRIVATE iiLocalDiffusion iiLocalDiffusion::ModelPackaging)
    iild_resource_test(NativeAnimaPackageTests NativeAnimaPackageTests "@WORK@/native-anima-package")
    add_executable(NativeCachePolicyTests tests/NativeCachePolicyTests.cpp)
    target_include_directories(NativeCachePolicyTests PRIVATE src)
    target_compile_features(NativeCachePolicyTests PRIVATE cxx_std_20)
    iild_resource_test(NativeCachePolicyTests NativeCachePolicyTests "@WORK@/native-cache-contract")
    add_executable(NativeVaePolicyTests tests/NativeVaePolicyTests.cpp)
    target_include_directories(NativeVaePolicyTests PRIVATE src)
    target_compile_features(NativeVaePolicyTests PRIVATE cxx_std_20)
    add_test(NAME NativeVaePolicyTests COMMAND NativeVaePolicyTests)
    add_executable(NativeDiskCacheTests tests/NativeDiskCacheTests.cpp)
    target_include_directories(NativeDiskCacheTests PRIVATE src)
    target_compile_features(NativeDiskCacheTests PRIVATE cxx_std_20)
    iild_resource_test(NativeDiskCacheTests NativeDiskCacheTests "@WORK@/native-disk-cache-contract")
    add_executable(NativeCacheIntegration EXCLUDE_FROM_ALL tests/NativeCacheIntegration.cpp)
    target_link_libraries(NativeCacheIntegration PRIVATE iiLocalDiffusion)
    if(IILD_ENABLE_NATIVE_DIFFUSION)
        # Exercise the real backend after its disposable source has been
        # overwritten. File-backed controls prove the regression is detected.
        if(UNIX)
            add_executable(NativeCheckpointResidencyTests tests/NativeCheckpointResidencyTests.cpp)
            target_link_libraries(NativeCheckpointResidencyTests PRIVATE stable-diffusion ggml-cpu)
            target_compile_features(NativeCheckpointResidencyTests PRIVATE cxx_std_23)
            if(APPLE)
                # Linked only into the test executable: detect source-file I/O
                # even if a redundant read does not influence the result.
                add_library(NativeCheckpointReadAudit SHARED tests/NativeCheckpointReadAudit.cpp)
                target_compile_features(NativeCheckpointReadAudit PRIVATE cxx_std_23)
                target_link_libraries(NativeCheckpointResidencyTests PRIVATE ggml-metal NativeCheckpointReadAudit)
                target_compile_definitions(NativeCheckpointResidencyTests PRIVATE IILD_RESIDENCY_TEST_METAL=1)
            else()
                target_compile_definitions(NativeCheckpointResidencyTests PRIVATE IILD_RESIDENCY_TEST_METAL=0)
            endif()
            iild_resource_test(NativeCheckpointNoRereadCpu NativeCheckpointResidencyTests "@WORK@/checkpoint-cpu" cpu)
            if(APPLE)
                iild_resource_test(NativeCheckpointNoRereadMetal NativeCheckpointResidencyTests "@WORK@/checkpoint-metal" metal)
                iild_resource_test(NativeCheckpointNoRereadMetalPrivate NativeCheckpointResidencyTests "@WORK@/checkpoint-metal-private" metal)
                set_tests_properties(NativeCheckpointNoRereadMetalPrivate PROPERTIES ENVIRONMENT "GGML_METAL_SHARED_BUFFERS_DISABLE=1")
            endif()
        endif()
        # Exercise the production adapter against controlled C API results.
        # No model download or GPU inference is needed to cover output handling.
        foreach(result_test IN ITEMS NativeResultTests NativeMobileResultTests)
            add_executable(${result_test} tests/NativeResultTests.cpp src/Generation/ImageFilterGeneration.cpp src/Generation/NativeDiffusion.cpp src/Generation/NativeUpscaler.cpp src/Generation/NativeModelUpscaler.cpp src/Generation/NativeDecimal.cpp src/Generation/NativeSwinIR.cpp src/Generation/NativeUpscalerBridge.cpp src/Generation/NativeImageEngineReport.cpp src/Generation/NativeImageBridge.cpp src/Generation/GenerationDefaults.cpp src/Generation/NativeModelInspection.cpp)
            target_include_directories(${result_test} PRIVATE src
                $<TARGET_PROPERTY:stable-diffusion,INTERFACE_INCLUDE_DIRECTORIES>)
            target_compile_features(${result_test} PRIVATE cxx_std_23)
            target_compile_definitions(${result_test} PRIVATE IILD_HAS_NATIVE_DIFFUSION=1 iiLocalDiffusion_EXPORTS
                IILD_NATIVE_CPU_VAE=$<STREQUAL:${result_test},NativeMobileResultTests>
                IILD_BUILD_LIBRARY_DIRECTORY="$<TARGET_FILE_DIR:${result_test}>"
                IILD_BUILD_RESOURCE_DIRECTORY="${CMAKE_CURRENT_SOURCE_DIR}/resources/empty")
            target_link_libraries(${result_test} PRIVATE Threads::Threads ${IILD_JSON_C_TARGET} zip ${CMAKE_DL_LIBS})
            if(NOT CMAKE_CROSSCOMPILING AND (APPLE OR IILD_MODEL_GPU_DIRECTX OR IILD_MODEL_GPU_VULKAN))
                if(APPLE)
                    set(iild_test_gpu_device 2)
                elseif(IILD_MODEL_GPU_DIRECTX)
                    set(iild_test_gpu_device 3)
                else()
                    set(iild_test_gpu_device 4)
                endif()
                target_sources(${result_test} PRIVATE src/Generation/NativeModelGpu.cpp)
                target_compile_definitions(${result_test} PRIVATE IILD_HAS_MODEL_GPU=1 IILD_TEST_GPU_HIRES=1
                    IILD_TEST_GPU_DEVICE=${iild_test_gpu_device} IILD_MODEL_METAL_ENABLED=$<BOOL:${APPLE}>
                    IILD_MODEL_VULKAN_ENABLED=$<BOOL:${SD_VULKAN}> IILD_MODEL_DIRECTX_ENABLED=$<BOOL:${IILD_MODEL_GPU_DIRECTX}> GGML_MAX_NAME=160)
                target_link_libraries(${result_test} PRIVATE ggml)
            endif()
            iild_resource_test(${result_test} ${result_test} "@WORK@/${result_test}-contract")
            # Preserve the existing explicit-catalog modifier/fallback tests;
            # the shipped empty catalog has its own native contract test.
            set_tests_properties(${result_test} PROPERTIES
                ENVIRONMENT "IILD_GENERATION_RESOURCES=${CMAKE_CURRENT_SOURCE_DIR}/resources")
        endforeach()
        if(IILD_MODEL_GPU_VULKAN AND (APPLE OR IILD_MODEL_GPU_DIRECTX) AND NOT CMAKE_CROSSCOMPILING)
            iild_resource_test(NativeResultVulkanTests NativeResultTests "@WORK@/native-vulkan-hires-contract")
            set_tests_properties(NativeResultVulkanTests PROPERTIES ENVIRONMENT "IILD_TEST_GPU_DEVICE=vulkan")
        endif()
        add_executable(NativeVideoResultTests tests/NativeVideoResultTests.cpp
            src/Generation/NativeVideo.cpp src/Generation/NativeVideoBridge.cpp)
        target_include_directories(NativeVideoResultTests PRIVATE src
            $<TARGET_PROPERTY:stable-diffusion,INTERFACE_INCLUDE_DIRECTORIES>)
        target_compile_features(NativeVideoResultTests PRIVATE cxx_std_23)
        target_compile_definitions(NativeVideoResultTests PRIVATE IILD_HAS_NATIVE_DIFFUSION=1 IILD_NATIVE_CPU_VAE=0 iiLocalDiffusion_EXPORTS)
        target_link_libraries(NativeVideoResultTests PRIVATE iiLocalDiffusion::ModelPackaging iiFileProvider::Native Threads::Threads ${IILD_JSON_C_TARGET})
        iild_resource_test(NativeVideoResultTests NativeVideoResultTests "@WORK@/native-video-results")
        add_executable(NativeVaeConfigTests tests/NativeVaeConfigTests.cpp src/Generation/GenerationDefaults.cpp)
        target_include_directories(NativeVaeConfigTests PRIVATE src)
        target_compile_features(NativeVaeConfigTests PRIVATE cxx_std_20)
        target_link_libraries(NativeVaeConfigTests PRIVATE ${IILD_JSON_C_TARGET} ${CMAKE_DL_LIBS})
        iild_resource_test(NativeVaeConfigTests NativeVaeConfigTests
            "${CMAKE_CURRENT_SOURCE_DIR}/resources" "@WORK@/native-vae-config-contract")
        add_executable(NativeBulkReadTests tests/NativeBulkReadTests.cpp)
        add_executable(NativeControlPreprocessingTests tests/NativeControlPreprocessingTests.cpp)
        target_link_libraries(NativeControlPreprocessingTests PRIVATE stable-diffusion)
        target_compile_features(NativeControlPreprocessingTests PRIVATE cxx_std_23)
        add_test(NAME NativeControlPreprocessingTests COMMAND NativeControlPreprocessingTests)
        add_executable(NativePixelUpscalerTests tests/NativePixelUpscalerTests.cpp)
        get_target_property(iild_backend_source stable-diffusion SOURCE_DIR)
        add_executable(NativeControlMaskTests tests/NativeControlMaskTests.cpp)
        target_include_directories(NativeControlMaskTests PRIVATE "${iild_backend_source}/src"
            $<TARGET_PROPERTY:stable-diffusion,INCLUDE_DIRECTORIES>)
        target_link_libraries(NativeControlMaskTests PRIVATE stable-diffusion)
        target_compile_features(NativeControlMaskTests PRIVATE cxx_std_23)
        add_test(NAME NativeControlMaskTests COMMAND NativeControlMaskTests)
        add_executable(NativeMultiControlTests tests/NativeMultiControlTests.cpp)
        target_include_directories(NativeMultiControlTests PRIVATE "${iild_backend_source}/src"
            $<TARGET_PROPERTY:stable-diffusion,INCLUDE_DIRECTORIES>)
        target_link_libraries(NativeMultiControlTests PRIVATE stable-diffusion)
        target_compile_features(NativeMultiControlTests PRIVATE cxx_std_23)
        add_test(NAME NativeMultiControlTests COMMAND NativeMultiControlTests)
        add_executable(NativeIPAdapterTests tests/NativeIPAdapterTests.cpp)
        target_include_directories(NativeIPAdapterTests PRIVATE "${iild_backend_source}/src"
            $<TARGET_PROPERTY:stable-diffusion,INCLUDE_DIRECTORIES>)
        target_link_libraries(NativeIPAdapterTests PRIVATE stable-diffusion)
        target_compile_features(NativeIPAdapterTests PRIVATE cxx_std_23)
        add_test(NAME NativeIPAdapterTests COMMAND NativeIPAdapterTests)
        add_executable(NativeIPResourceTests tests/NativeIPResourceTests.cpp)
        target_include_directories(NativeIPResourceTests PRIVATE "${iild_backend_source}/src"
            $<TARGET_PROPERTY:stable-diffusion,INCLUDE_DIRECTORIES>)
        target_link_libraries(NativeIPResourceTests PRIVATE stable-diffusion)
        target_compile_features(NativeIPResourceTests PRIVATE cxx_std_23)
        iild_resource_test(NativeIPResourceTests NativeIPResourceTests "@WORK@/native-ip-resource-contract")
        add_executable(NativeRefinerTests tests/NativeRefinerTests.cpp)
        target_include_directories(NativeRefinerTests PRIVATE "${iild_backend_source}/src"
            $<TARGET_PROPERTY:stable-diffusion,INCLUDE_DIRECTORIES>)
        target_link_libraries(NativeRefinerTests PRIVATE stable-diffusion)
        target_compile_features(NativeRefinerTests PRIVATE cxx_std_23)
        add_test(NAME NativeRefinerTests COMMAND NativeRefinerTests)
        add_executable(NativeRefinerSamplingTests tests/NativeRefinerSamplingTests.cpp)
        target_include_directories(NativeRefinerSamplingTests PRIVATE "${iild_backend_source}/src"
            $<TARGET_PROPERTY:stable-diffusion,INCLUDE_DIRECTORIES>)
        target_compile_definitions(NativeRefinerSamplingTests PRIVATE
            $<TARGET_PROPERTY:stable-diffusion,COMPILE_DEFINITIONS>)
        target_link_libraries(NativeRefinerSamplingTests PRIVATE stable-diffusion)
        target_compile_features(NativeRefinerSamplingTests PRIVATE cxx_std_23)
        add_test(NAME NativeRefinerSamplingTests COMMAND NativeRefinerSamplingTests)
        add_executable(NativeDetailerTests tests/NativeDetailerTests.cpp)
        target_include_directories(NativeDetailerTests PRIVATE "${iild_backend_source}/src"
            $<TARGET_PROPERTY:stable-diffusion,INCLUDE_DIRECTORIES>)
        target_link_libraries(NativeDetailerTests PRIVATE stable-diffusion)
        target_compile_features(NativeDetailerTests PRIVATE cxx_std_23)
        iild_resource_test(NativeDetailerTests NativeDetailerTests "@WORK@/native-detailer-contract")
        add_executable(NativeUpscalerLearnedTests tests/NativeUpscalerLearnedTests.cpp)
        target_compile_features(NativeUpscalerLearnedTests PRIVATE cxx_std_23)
        target_link_libraries(NativeUpscalerLearnedTests PRIVATE iiLocalDiffusion)
        iild_resource_test(NativeUpscalerLearnedTests NativeUpscalerLearnedTests "@WORK@/upscaler")
        add_executable(NativeLearnedUpscalerTests tests/NativeLearnedUpscalerTests.cpp)
        target_include_directories(NativeLearnedUpscalerTests PRIVATE "${iild_backend_source}/src"
            $<TARGET_PROPERTY:stable-diffusion,INCLUDE_DIRECTORIES>)
        target_link_libraries(NativeLearnedUpscalerTests PRIVATE stable-diffusion)
        target_compile_features(NativeLearnedUpscalerTests PRIVATE cxx_std_23)
        iild_resource_test(NativeLearnedUpscalerTests NativeLearnedUpscalerTests
            "@WORK@/native-learned-upscaler-contract")
        add_executable(NativeFreeUTests tests/NativeFreeUTests.cpp)
        target_include_directories(NativeFreeUTests PRIVATE "${iild_backend_source}/src"
            $<TARGET_PROPERTY:stable-diffusion,INCLUDE_DIRECTORIES>)
        target_link_libraries(NativeFreeUTests PRIVATE stable-diffusion)
        target_compile_features(NativeFreeUTests PRIVATE cxx_std_23)
        add_test(NAME NativeFreeUTests COMMAND NativeFreeUTests)
        target_include_directories(NativeControlPreprocessingTests PRIVATE "${iild_backend_source}/src"
            $<TARGET_PROPERTY:stable-diffusion,INCLUDE_DIRECTORIES>)
        target_include_directories(NativePixelUpscalerTests PRIVATE "${iild_backend_source}/src")
        target_link_libraries(NativePixelUpscalerTests PRIVATE stable-diffusion)
        target_compile_features(NativePixelUpscalerTests PRIVATE cxx_std_23)
        add_test(NAME NativePixelUpscalerTests COMMAND NativePixelUpscalerTests)
        add_executable(NativeTextConditioningTests tests/NativeTextConditioningTests.cpp)
        target_include_directories(NativeTextConditioningTests PRIVATE "${iild_backend_source}/src"
            $<TARGET_PROPERTY:stable-diffusion,INCLUDE_DIRECTORIES>)
        target_link_libraries(NativeTextConditioningTests PRIVATE stable-diffusion)
        target_compile_features(NativeTextConditioningTests PRIVATE cxx_std_23)
        iild_resource_test(NativeTextConditioningTests NativeTextConditioningTests
            "@WORK@/native-text-conditioning-contract")
        target_link_libraries(NativeBulkReadTests PRIVATE stable-diffusion)
        target_compile_features(NativeBulkReadTests PRIVATE cxx_std_23)
        iild_resource_test(NativeBulkReadTests NativeBulkReadTests "@WORK@/native-bulk-read.bin")
        add_executable(NativeKrea2NamesTests tests/NativeKrea2NamesTests.cpp)
        target_link_libraries(NativeKrea2NamesTests PRIVATE stable-diffusion)
        target_compile_features(NativeKrea2NamesTests PRIVATE cxx_std_23)
        iild_resource_test(NativeKrea2NamesTests NativeKrea2NamesTests
            "@WORK@/native-krea2-mount-contract")
        add_executable(NativeAnimaNamesTests tests/NativeAnimaNamesTests.cpp)
        target_link_libraries(NativeAnimaNamesTests PRIVATE stable-diffusion iiLocalDiffusion)
        target_compile_features(NativeAnimaNamesTests PRIVATE cxx_std_23)
        iild_resource_test(NativeAnimaNamesTests NativeAnimaNamesTests
            "@WORK@/native-anima-names-contract")
        add_executable(NativeWanNamesTests tests/NativeWanNamesTests.cpp)
        target_link_libraries(NativeWanNamesTests PRIVATE stable-diffusion iiLocalDiffusion::ModelPackaging)
        target_compile_features(NativeWanNamesTests PRIVATE cxx_std_23)
        iild_resource_test(NativeWanNamesTests NativeWanNamesTests "@WORK@/native-wan-names")
        add_executable(NativeLlmConfigTests tests/NativeLlmConfigTests.cpp src/Generation/GenerationDefaults.cpp)
        target_include_directories(NativeLlmConfigTests PRIVATE src)
        target_compile_features(NativeLlmConfigTests PRIVATE cxx_std_23)
        target_link_libraries(NativeLlmConfigTests PRIVATE ${IILD_JSON_C_TARGET} ${CMAKE_DL_LIBS})
        iild_resource_test(NativeLlmConfigTests NativeLlmConfigTests
            "@WORK@/native-llm-config-contract")
        add_executable(NativeComponentMountIntegration EXCLUDE_FROM_ALL tests/NativeComponentMountIntegration.cpp)
        target_link_libraries(NativeComponentMountIntegration PRIVATE iiLocalDiffusion)
        target_compile_features(NativeComponentMountIntegration PRIVATE cxx_std_23)
        add_executable(NativeLoggingTests tests/NativeLoggingTests.cpp)
        target_link_libraries(NativeLoggingTests PRIVATE stable-diffusion)
        add_test(NAME NativeLoggingTests COMMAND NativeLoggingTests)
        add_executable(NativeMixedPrecisionTests tests/NativeMixedPrecisionTests.cpp)
        target_link_libraries(NativeMixedPrecisionTests PRIVATE stable-diffusion)
        target_compile_features(NativeMixedPrecisionTests PRIVATE cxx_std_23)
        add_test(NAME NativeMixedPrecisionTests COMMAND NativeMixedPrecisionTests)
        add_executable(NativeVaeFallbackTests tests/NativeVaeFallbackTests.cpp)
        target_link_libraries(NativeVaeFallbackTests PRIVATE stable-diffusion)
        add_executable(NativeVaeDecodeProbe EXCLUDE_FROM_ALL tests/NativeVaeDecodeProbe.cpp)
        target_link_libraries(NativeVaeDecodeProbe PRIVATE stable-diffusion)
        add_executable(NativeVaeRoundTripProbe EXCLUDE_FROM_ALL tests/NativeVaeRoundTripProbe.cpp)
        target_link_libraries(NativeVaeRoundTripProbe PRIVATE stable-diffusion)
        target_compile_features(NativeVaeRoundTripProbe PRIVATE cxx_std_23)
        add_executable(NativeImg2ImgSmoke EXCLUDE_FROM_ALL tests/NativeImg2ImgSmoke.cpp)
        target_link_libraries(NativeImg2ImgSmoke PRIVATE iiLocalDiffusion)
        target_compile_features(NativeImg2ImgSmoke PRIVATE cxx_std_23)
        add_executable(NativeVaeSafetyTests tests/NativeVaeSafetyTests.cpp)
        target_link_libraries(NativeVaeSafetyTests PRIVATE stable-diffusion)
        add_test(NAME NativeVaeSafetyTests COMMAND NativeVaeSafetyTests)
        iild_resource_test(NativeVaeFallbackTests NativeVaeFallbackTests
            "@WORK@/native-vae-contract"
            "${CMAKE_CURRENT_SOURCE_DIR}/resources/vae")
        add_executable(NativeVaeInspectionTests tests/NativeVaeInspectionTests.cpp)
        target_link_libraries(NativeVaeInspectionTests PRIVATE iiLocalDiffusion)
        target_compile_features(NativeVaeInspectionTests PRIVATE cxx_std_23)
        iild_resource_test(NativeVaeInspectionTests NativeVaeInspectionTests
            "@WORK@/native-vae-inspection" "${CMAKE_CURRENT_SOURCE_DIR}/resources/vae")
        add_executable(NativePreparationTests tests/NativePreparationTests.cpp)
        target_link_libraries(NativePreparationTests PRIVATE iiLocalDiffusion)
        iild_resource_test(NativePreparationTests NativePreparationTests "@WORK@/native-preparation-contract")
    endif()
    if(APPLE AND IILD_ENABLE_NATIVE_DIFFUSION)
        add_executable(NativeWeightReadBenchmark EXCLUDE_FROM_ALL tests/NativeWeightReadBenchmark.cpp)
        target_link_libraries(NativeWeightReadBenchmark PRIVATE stable-diffusion ggml-metal)
        target_compile_features(NativeWeightReadBenchmark PRIVATE cxx_std_23)
        add_executable(NativeMetalUploadTests tests/NativeMetalUploadTests.cpp)
        target_link_libraries(NativeMetalUploadTests PRIVATE stable-diffusion ggml-metal)
        add_test(NAME NativeMetalSharedUpload COMMAND NativeMetalUploadTests)
        add_test(NAME NativeMetalPrivateBuffer COMMAND NativeMetalUploadTests --private)
        set_tests_properties(NativeMetalPrivateBuffer PROPERTIES ENVIRONMENT "GGML_METAL_SHARED_BUFFERS_DISABLE=1")
        add_executable(NativeMappedStorageTests tests/NativeMappedStorageTests.cpp)
        target_link_libraries(NativeMappedStorageTests PRIVATE stable-diffusion ggml-metal)
        iild_resource_test(NativeMappedMetalStorage NativeMappedStorageTests "@WORK@/native-mapped-shared-contract")
        iild_resource_test(NativeMappedPrivateStorage NativeMappedStorageTests "@WORK@/native-mapped-private-contract")
        set_tests_properties(NativeMappedPrivateStorage PROPERTIES ENVIRONMENT "GGML_METAL_SHARED_BUFFERS_DISABLE=1")
        add_executable(NativeMixedBackendTests tests/NativeMixedBackendTests.cpp)
        target_link_libraries(NativeMixedBackendTests PRIVATE stable-diffusion ggml-metal)
        add_test(NAME NativeMixedBackendStorage COMMAND NativeMixedBackendTests)
        add_executable(NativeFp8MetalTests tests/NativeFp8MetalTests.cpp)
        target_link_libraries(NativeFp8MetalTests PRIVATE stable-diffusion ggml-metal)
        add_test(NAME NativeFp8MetalTests COMMAND NativeFp8MetalTests)
        add_executable(NativeInt8MetalTests tests/NativeInt8MetalTests.cpp)
        target_link_libraries(NativeInt8MetalTests PRIVATE stable-diffusion ggml-metal)
        add_test(NAME NativeInt8MetalTests COMMAND NativeInt8MetalTests)
        add_executable(NativeLegacyMetalTests tests/NativeLegacyMetalTests.cpp)
        target_link_libraries(NativeLegacyMetalTests PRIVATE stable-diffusion ggml-metal)
        add_test(NAME NativeLegacyMetalStorage COMMAND NativeLegacyMetalTests)
    endif()
endif()

target_compile_features(iiLocalDiffusion PUBLIC cxx_std_23)
set_target_properties(iiLocalDiffusion PROPERTIES
    CXX_EXTENSIONS OFF
    CXX_VISIBILITY_PRESET hidden
    SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}
    VERSION ${PROJECT_VERSION}
    VISIBILITY_INLINES_HIDDEN YES
)

target_include_directories(iiLocalDiffusion
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_link_libraries(iiLocalDiffusion
    PRIVATE
        ${IILD_JSON_C_TARGET}
        Threads::Threads
)

if(IILD_BUILD_IMAGE_FILTER_PYTHON)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
    Python3_add_library(iild_image_filter MODULE WITH_SOABI src/Generation/ImageFilterPython.cpp)
    target_compile_features(iild_image_filter PRIVATE cxx_std_23)
    target_include_directories(iild_image_filter PRIVATE ThirdParty/pybind11/include)
    target_link_libraries(iild_image_filter PRIVATE iiLocalDiffusion)
    if(MSVC)
        target_compile_options(iild_image_filter PRIVATE /O1)
    else()
        target_compile_options(iild_image_filter PRIVATE -O1)
    endif()
    if(APPLE)
        set_target_properties(iild_image_filter PROPERTIES INSTALL_RPATH "@loader_path/../..")
    elseif(UNIX)
        set_target_properties(iild_image_filter PROPERTIES INSTALL_RPATH "$ORIGIN/../..")
    endif()
    if(WIN32)
        set(_iild_filter_python_dir "${CMAKE_INSTALL_BINDIR}/iiLocalDiffusion/python")
    else()
        set(_iild_filter_python_dir "${CMAKE_INSTALL_LIBDIR}/iiLocalDiffusion/python")
    endif()
    install(TARGETS iild_image_filter LIBRARY DESTINATION "${_iild_filter_python_dir}" COMPONENT Runtime
        RUNTIME DESTINATION "${_iild_filter_python_dir}" COMPONENT Runtime)
    if(BUILD_TESTING AND NOT CMAKE_CROSSCOMPILING)
        add_test(NAME ImageFilterPythonTests COMMAND "${CMAKE_COMMAND}" -E env
            "PYTHONPATH=$<TARGET_FILE_DIR:iild_image_filter>" "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/ImageFilterPythonTests.py")
    endif()
endif()

if(IILD_ENABLE_MLX)
    target_link_libraries(iiLocalDiffusion PRIVATE mlx)
    target_compile_definitions(iiLocalDiffusion PRIVATE IILD_HAS_MLX=1)
else()
    target_compile_definitions(iiLocalDiffusion PRIVATE IILD_HAS_MLX=0)
endif()
if(IILD_ENABLE_LIBTORCH)
    target_link_libraries(iiLocalDiffusion PRIVATE ${TORCH_LIBRARIES})
    target_include_directories(iiLocalDiffusion SYSTEM PRIVATE
        ${TORCH_INCLUDE_DIRS} "${iild_safetensors_cpp_SOURCE_DIR}")
    target_compile_options(iiLocalDiffusion PRIVATE ${iild_torch_compile_options})
    target_sources(iiLocalDiffusion PRIVATE src/Compute/TorchSafetensors.cpp)
    target_compile_definitions(iiLocalDiffusion PRIVATE IILD_HAS_LIBTORCH=1)
else()
    target_compile_definitions(iiLocalDiffusion PRIVATE IILD_HAS_LIBTORCH=0)
endif()
if(IILD_ENABLE_COREML)
    enable_language(OBJCXX)
    find_library(IILD_COREML_FRAMEWORK CoreML REQUIRED)
    find_library(IILD_FOUNDATION_FRAMEWORK Foundation REQUIRED)
    target_sources(iiLocalDiffusion PRIVATE src/Compute/CoreMLModel.mm)
    set_source_files_properties(src/Compute/CoreMLModel.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    set_target_properties(iiLocalDiffusion PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED YES
        OBJCXX_EXTENSIONS OFF OBJCXX_VISIBILITY_PRESET hidden)
    target_link_libraries(iiLocalDiffusion PRIVATE ${IILD_COREML_FRAMEWORK} ${IILD_FOUNDATION_FRAMEWORK})
    target_compile_definitions(iiLocalDiffusion PRIVATE IILD_HAS_COREML=1)
else()
    target_compile_definitions(iiLocalDiffusion PRIVATE IILD_HAS_COREML=0)
endif()
if(APPLE)
    set_property(TARGET iiLocalDiffusion PROPERTY INSTALL_RPATH "@loader_path")
else()
    set_property(TARGET iiLocalDiffusion PROPERTY INSTALL_RPATH "$ORIGIN")
endif()
if(IILD_ENABLE_LIBTORCH)
    # LibTorch/ROCm remains an externally installed SDK, not a bundled copy.
    set_property(TARGET iiLocalDiffusion APPEND PROPERTY INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib")
endif()

if(MSVC)
    set(IILD_WARNING_OPTIONS /W4 /permissive-)
else()
    set(IILD_WARNING_OPTIONS
        -Wall
        -Wextra
        -Wpedantic
        -Wconversion
        -Wsign-conversion
        -Wshadow
    )
endif()
target_compile_options(iiLocalDiffusion PRIVATE ${IILD_WARNING_OPTIONS})

# Packaging is a small, Qt/Torch/Python-independent C++23 module.
add_library(iiModelPackaging src/ModelPackaging/ModelPackaging.cpp src/ModelPackaging/ModelInspection.cpp
    src/ModelPackaging/ModelTorchCandidate.cpp)
add_library(iiLocalDiffusion::ModelPackaging ALIAS iiModelPackaging)
set_target_properties(iiModelPackaging PROPERTIES EXPORT_NAME ModelPackaging CXX_EXTENSIONS OFF WINDOWS_EXPORT_ALL_SYMBOLS ON)
if(BUILD_SHARED_LIBS)
    if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
        set_target_properties(iiModelPackaging PROPERTIES FRAMEWORK TRUE FRAMEWORK_VERSION A MACOSX_FRAMEWORK_IDENTIFIER "com.iisacc.iiModelPackaging")
    elseif(APPLE)
        set_property(TARGET iiModelPackaging APPEND PROPERTY INSTALL_RPATH "@loader_path")
    elseif(UNIX AND NOT EMSCRIPTEN)
        set_property(TARGET iiModelPackaging APPEND PROPERTY INSTALL_RPATH "$ORIGIN")
    endif()
    if(EMSCRIPTEN)
        target_compile_options(iiModelPackaging PRIVATE -fPIC -sSIDE_MODULE=1)
        target_link_options(iiModelPackaging PRIVATE -sSIDE_MODULE=1)
    endif()
endif()
target_compile_features(iiModelPackaging PUBLIC cxx_std_23)
target_include_directories(iiModelPackaging PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(iiModelPackaging PRIVATE ${IILD_JSON_C_TARGET}
    "$<BUILD_INTERFACE:OpenSSL::Crypto>"
    "$<INSTALL_INTERFACE:iiLocalDiffusion::CryptoRuntime>" iiFileProvider::Native)
set_target_properties(iiModelPackaging PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(iiLocalDiffusion PRIVATE iiLocalDiffusion::ModelPackaging)
foreach(iild_inspection_test IN ITEMS NativeResultTests NativeMobileResultTests)
    if(TARGET ${iild_inspection_test})
        target_link_libraries(${iild_inspection_test} PRIVATE iiLocalDiffusion::ModelPackaging)
    endif()
endforeach()
target_compile_options(iiModelPackaging PRIVATE ${IILD_WARNING_OPTIONS})

if(IILD_BUILD_TOOLS)
    add_executable(iild-model-package tools/iild-model-package/main.cpp)
    target_compile_features(iild-model-package PRIVATE cxx_std_23)
    target_link_libraries(iild-model-package PRIVATE iiLocalDiffusion::ModelPackaging)
    add_executable(iild-run
        tools/iild-run/ComputeCommands.cpp
        tools/iild-run/NeuralCommands.cpp
        tools/iild-run/main.cpp
    )

    target_compile_features(iild-run PRIVATE cxx_std_20)
    target_compile_options(iild-run PRIVATE ${IILD_WARNING_OPTIONS})
    target_link_libraries(iild-run PRIVATE iiLocalDiffusion::iiLocalDiffusion)
    file(RELATIVE_PATH iild_lib_from_bin
        "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_BINDIR}"
        "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}")
    if(APPLE)
        set_property(TARGET iild-run PROPERTY INSTALL_RPATH "@loader_path/${iild_lib_from_bin}")
        set_property(TARGET iild-model-package PROPERTY INSTALL_RPATH "@loader_path/${iild_lib_from_bin}")
    elseif(UNIX)
        set_property(TARGET iild-run PROPERTY INSTALL_RPATH "$ORIGIN/${iild_lib_from_bin}")
        set_property(TARGET iild-model-package PROPERTY INSTALL_RPATH "$ORIGIN/${iild_lib_from_bin}")
    endif()
endif()

if(PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
    add_executable(ImageFilterGenerationTests tests/ImageFilterGenerationTests.cpp
        tests/ImageFilterBackendStub.cpp src/Generation/ImageFilterGeneration.cpp)
    target_include_directories(ImageFilterGenerationTests PRIVATE src)
    target_compile_definitions(ImageFilterGenerationTests PRIVATE iiLocalDiffusion_EXPORTS)
    target_compile_features(ImageFilterGenerationTests PRIVATE cxx_std_23)
    add_test(NAME ImageFilterGenerationTests COMMAND ImageFilterGenerationTests)
    find_package(Python3 3.10 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME ImageFilterDocumentationTests COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/sync_image_filter_docs.py" --check)
    endif()
    add_executable(ModelInspectionCacheTests tests/ModelInspectionCacheTests.cpp)
    target_compile_features(ModelInspectionCacheTests PRIVATE cxx_std_23)
    target_link_libraries(ModelInspectionCacheTests PRIVATE iiLocalDiffusion::ModelPackaging iiFileProvider::Native)
    if(BUILD_SHARED_LIBS AND NOT CMAKE_CROSSCOMPILING)
        add_test(NAME iiLocalDiffusion.ModelPackagingSharedType COMMAND "${CMAKE_COMMAND}"
            "-DTARGET_TYPE=$<TARGET_PROPERTY:iiModelPackaging,TYPE>"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/shared_target_type.cmake")
        add_test(NAME iiLocalDiffusion.ModelPackagingSharedLink COMMAND "${CMAKE_COMMAND}"
            "-DIMAGE=$<TARGET_FILE:ModelInspectionCacheTests>" "-DEXPECTED=$<TARGET_FILE:iiModelPackaging>"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/shared_link.cmake")
    endif()
    iild_resource_test(ModelInspectionCacheTests ModelInspectionCacheTests "@WORK@/model-inspection-cache-tests")
    if(Python3_Interpreter_FOUND AND TARGET iild-model-package)
        add_test(NAME iiLocalDiffusion.ModelPackaging
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/ModelPackagingTests.py"
                "$<TARGET_FILE:iild-model-package>")
        set_tests_properties(iiLocalDiffusion.ModelPackaging PROPERTIES TIMEOUT 120)
        add_test(NAME iiLocalDiffusion.ModelInspection
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/ModelInspectionTests.py"
                "$<TARGET_FILE:iild-model-package>")
    endif()
    if(Python3_Interpreter_FOUND AND TARGET stable-diffusion AND NOT CMAKE_CROSSCOMPILING)
        get_target_property(iild_patch_source stable-diffusion SOURCE_DIR)
        add_test(NAME NativeIndexPatchTests COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/NativeIndexPatchTests.py" "${iild_patch_source}" "${GIT_EXECUTABLE}")
        add_test(NAME NativeFilterCapabilityPatchTests COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/NativeFilterCapabilityPatchTests.py" "${iild_patch_source}" "${GIT_EXECUTABLE}")
    endif()
    if(CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND NOT CMAKE_CROSSCOMPILING AND TARGET iild-model-package)
        iild_resource_script_test(iiLocalDiffusion.ModelPackagingComponentInstall
            "${CMAKE_COMMAND}"
                "-DBUILD_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}"
                "-DSTAGE_DIRECTORY=@WORK@/packaging-component-test"
                "-DBIN_DIRECTORY=${CMAKE_INSTALL_BINDIR}"
                "-DPYTHON_EXECUTABLE=${Python3_EXECUTABLE}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/ModelPackagingInstallTests.cmake")
    endif()
    if(UNIX AND Python3_Interpreter_FOUND)
        iild_resource_script_test(iiLocalDiffusion.InstallScript
            "${CMAKE_COMMAND}" -E env "IILD_PYTHON_EXECUTABLE=${Python3_EXECUTABLE}"
                "IILD_INSTALL_SCRIPT_TEST_DIRECTORY=@WORK@/install-script-test"
                bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/InstallScriptTest.sh")
    endif()

    add_executable(ModelManifestTests
        tests/ModelManifestTests.cpp
    )

    target_compile_features(ModelManifestTests PRIVATE cxx_std_20)
    target_compile_definitions(ModelManifestTests PRIVATE
        IILD_TEST_WORK_DIRECTORY="${CMAKE_CURRENT_SOURCE_DIR}/resources/test-workspaces/cross/test-work"
    )
    target_compile_options(ModelManifestTests PRIVATE ${IILD_WARNING_OPTIONS})
    target_link_libraries(ModelManifestTests PRIVATE iiLocalDiffusion::iiLocalDiffusion)

    iild_resource_test(ModelManifestTests ModelManifestTests)
    add_executable(GenerationIOTests tests/GenerationIOTests.cpp)
    target_compile_features(GenerationIOTests PRIVATE cxx_std_20)
    target_compile_options(GenerationIOTests PRIVATE ${IILD_WARNING_OPTIONS})
    target_link_libraries(GenerationIOTests PRIVATE iiLocalDiffusion::iiLocalDiffusion)
    add_test(NAME GenerationIOTests COMMAND GenerationIOTests)
    add_executable(ComputeTests tests/ComputeTests.cpp)
    target_compile_features(ComputeTests PRIVATE cxx_std_20)
    target_compile_options(ComputeTests PRIVATE ${IILD_WARNING_OPTIONS})
    target_compile_definitions(ComputeTests PRIVATE
        IILD_TEST_MLX_ENABLED=$<BOOL:${IILD_ENABLE_MLX}>
        IILD_COMPUTE_TEST_DIRECTORY="${CMAKE_CURRENT_SOURCE_DIR}/resources/test-workspaces/cross/compute-test-work")
    target_link_libraries(ComputeTests PRIVATE iiLocalDiffusion::iiLocalDiffusion Threads::Threads)
    if(IILD_ENABLE_MLX)
        target_link_libraries(ComputeTests PRIVATE mlx)
    endif()
    iild_resource_test(ComputeTests ComputeTests)
    add_executable(RocmTests tests/RocmTests.cpp)
    target_compile_features(RocmTests PRIVATE cxx_std_20)
    target_compile_options(RocmTests PRIVATE ${IILD_WARNING_OPTIONS})
    target_compile_definitions(RocmTests PRIVATE
        IILD_TEST_LIBTORCH_ENABLED=$<BOOL:${IILD_ENABLE_LIBTORCH}>
        IILD_ROCM_TEST_DIRECTORY="${CMAKE_CURRENT_SOURCE_DIR}/resources/test-workspaces/cross/rocm-test-work")
    target_link_libraries(RocmTests PRIVATE iiLocalDiffusion::iiLocalDiffusion Threads::Threads)
    if(IILD_ENABLE_LIBTORCH)
        target_link_libraries(RocmTests PRIVATE ${TORCH_LIBRARIES})
        target_include_directories(RocmTests SYSTEM PRIVATE ${TORCH_INCLUDE_DIRS})
        target_compile_options(RocmTests PRIVATE ${iild_torch_compile_options})
    endif()
    iild_resource_test(RocmTests RocmTests)
    add_executable(CoreMLTests tests/CoreMLTests.cpp)
    target_compile_features(CoreMLTests PRIVATE cxx_std_20)
    target_compile_options(CoreMLTests PRIVATE ${IILD_WARNING_OPTIONS})
    target_compile_definitions(CoreMLTests PRIVATE IILD_TEST_COREML_ENABLED=$<BOOL:${IILD_ENABLE_COREML}>)
    target_link_libraries(CoreMLTests PRIVATE iiLocalDiffusion::iiLocalDiffusion ${IILD_JSON_C_TARGET} Threads::Threads)
    add_test(NAME CoreMLTests COMMAND CoreMLTests)
    set(IILD_COREML_TEST_FIXTURE "" CACHE PATH "Optional converted Core ML model/oracle fixture directory")
    if(IILD_ENABLE_COREML AND IILD_COREML_TEST_FIXTURE)
        add_test(NAME CoreMLFixtureTests COMMAND CoreMLTests --fixture "${IILD_COREML_TEST_FIXTURE}")
    endif()
    if(IILD_BUILD_TOOLS)
        add_test(
            NAME ComputeCliTests
            COMMAND "${CMAKE_COMMAND}" "-DCLI=$<TARGET_FILE:iild-run>"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/ComputeCliTests.cmake"
        )
        iild_resource_script_test(CliContractTests
                "${CMAKE_COMMAND}"
                "-DCLI=$<TARGET_FILE:iild-run>"
                "-DFIXTURE=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/sd-v1-manifest"
                "-DSDXL_FIXTURE=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/sdxl-base-manifest"
                "-DFLUX_FIXTURE=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/flux1-schnell-manifest"
                "-DWORK_DIRECTORY=@WORK@/cli-test-work"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/CliContractTests.cmake"
        )
    endif()

    iild_resource_script_test(InstallConsumerTests
            "${CMAKE_COMMAND}"
            "-DBUILD_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}"
            "-DWORK_DIRECTORY=@WORK@/install-consumer-test"
            "-DCONSUMER_BUILD_DIRECTORY=@BUILD_WORK@"
            "-DGENERATOR=${CMAKE_GENERATOR}"
            "-DCONFIG=$<CONFIG>"
            "-DEXECUTABLE_SUFFIX=${CMAKE_EXECUTABLE_SUFFIX}"
            "-DFIXTURE=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/sd-v1-manifest"
            "-DSDXL_FIXTURE=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/sdxl-base-manifest"
            "-DFLUX_FIXTURE=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/flux1-schnell-manifest"
            "-DMLX_BACKEND=${iild_gpu_backend}"
            "-DLIBTORCH_ENABLED=${IILD_ENABLE_LIBTORCH}"
            "-DCOREML_FIXTURE=${IILD_COREML_TEST_FIXTURE}"
            "-DBUILD_TOOLS=${IILD_BUILD_TOOLS}"
            "-DMLX_ENABLED=${IILD_ENABLE_MLX}"
            "-DPYTHON_REFERENCE_ENABLED=${IILD_INSTALL_PYTHON_REFERENCE}"
            "-DPYTHON_EXECUTABLE=${Python3_EXECUTABLE}"
            "-DBIN_DIRECTORY=${CMAKE_INSTALL_BINDIR}"
            "-DLIB_DIRECTORY=${CMAKE_INSTALL_LIBDIR}"
            "-DNATIVE_LIBRARY_NAME=$<TARGET_FILE_NAME:iiLocalDiffusion>"
            "-DNATIVE_LOAD_PROBE=${CMAKE_CURRENT_SOURCE_DIR}/tests/NativeLibraryLoadProbe.py"
            "-DDOC_DIRECTORY=${CMAKE_INSTALL_DOCDIR}"
            "-DREFERENCE_DIRECTORY=${CMAKE_INSTALL_DATADIR}/iiLocalDiffusion/reference"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/InstallConsumerTests.cmake"
    )

    if(Python3_Interpreter_FOUND)
        if(CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND NOT CMAKE_CROSSCOMPILING AND IILD_BUILD_TOOLS)
            add_test(NAME BuildFixtureLayoutTests COMMAND "${Python3_EXECUTABLE}" -B
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/BuildFixtureLayoutTests.py" "${CMAKE_CURRENT_BINARY_DIR}")
        endif()
        add_test(
            NAME ReferenceScriptsTests
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/ReferenceScriptsTests.py"
        )
        set_tests_properties(ReferenceScriptsTests PROPERTIES
            ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1"
        )

        add_test(
            NAME ModelLoadingTests
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/ModelLoadingTests.py"
        )
        set_tests_properties(ModelLoadingTests PROPERTIES
            ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1"
        )

        add_test(
            NAME HardwarePolicyTests
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/HardwarePolicyTests.py"
        )
        set_tests_properties(HardwarePolicyTests PROPERTIES
            ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1"
        )

        add_test(
            NAME TensorCorePolicyTests
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/TensorCorePolicyTests.py"
        )
        set_tests_properties(TensorCorePolicyTests PROPERTIES
            ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1"
        )
        add_test(NAME RocmPolicyTests
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/RocmPolicyTests.py")
        set_tests_properties(RocmPolicyTests PROPERTIES
            ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
        add_test(NAME ReferenceHardwareHelp
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/reference/diffusers/hardware.py" --help)

        add_test(
            NAME ResourcePolicyTests
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/ResourcePolicyTests.py"
        )
        set_tests_properties(ResourcePolicyTests PROPERTIES
            ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1"
        )

        foreach(generation_test IN ITEMS
                EmptyPretrainedParametersTests
                GenerationOptionsTests GenerationOutputTests GenerationSeedTests GenerationPreviewTests InferenceCacheTests InferenceWorkerFailureTests MetadataValidationTests PersistentModelHashTests ModelPreparationCacheTests ForegroundInferenceTests
                DeforumOptionsTests DeforumRuntimeTests DeforumMediaTests
                InterpolatorOptionsTests InterpolatorRuntimeTests InterpolatorMediaTests
                VideoOptionsTests VideoRuntimeTests VideoRoutingPolicyTests VideoInterpolationTests NativeVideoTests WanDirectoryRoutingTests ShardedSymlinkTests LocalGenerationTests StandaloneImageTests NativeImageTests
                ModelSourceTests RemoteGenerationTests
                GenericIOTests GenerationCompositionTests GenerationAdapterTests
                GenerationSchedulerTests GenerationTensorInputsTests EncoderCompatibilityTests
                ControlNetTests HiresOptionsTests HiresRuntimeTests HiresRepeatRuntimeTests HiresFluxControlNetTests
                TextEmbeddingOptionsTests TextEmbeddingRuntimeTests GenerationDefaultsTests VaeDefaultsTests VaeDefaultsRuntimeTests LongClipConditioningTests UniversalLoraTests)
            add_test(NAME ${generation_test}
                COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/${generation_test}.py")
            # Python may invoke the native metadata bridge even in an options
            # test. Pin that bridge to this build rather than a stale checkout.
            set_tests_properties(${generation_test} PROPERTIES
                ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1;IILD_NATIVE_LIBRARY=$<TARGET_FILE:iiLocalDiffusion>")
        endforeach()
        # This in-memory worker test needs no generated bytecode or test files.
        set_tests_properties(InferenceWorkerFailureTests PROPERTIES
            ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1;IILD_NATIVE_LIBRARY=$<TARGET_FILE:iiLocalDiffusion>")
        # The ABI test must load the library from this configuration, not an
        # unrelated or stale binary in the checkout's default build directory.
        set_tests_properties(NativeVideoTests WanDirectoryRoutingTests ShardedSymlinkTests PROPERTIES
            ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1;IILD_NATIVE_LIBRARY=$<TARGET_FILE:iiLocalDiffusion>")
        if(TARGET iild-model-package)
            set_property(TEST WanDirectoryRoutingTests APPEND PROPERTY ENVIRONMENT
                "IILD_MODEL_PACKAGING_TOOL=$<TARGET_FILE:iild-model-package>")
        endif()
        foreach(model_compatibility_test IN ITEMS
                CivitaiCatalogTests ModelFamilyTests GenericDiffusersTests ModelConfigDefaultsTests GenericControlIntegrationTests ProvisionedControlPreflightTests DepthPreprocessingTests DepthAnythingProvisionTests DepthPreprocessingRuntimeTests BackendRegistryTests Krea2ContractTests Krea2ProvisionTests Krea2PayloadTests Krea2RuntimeTests Krea2SingleFileRuntimeTests Krea2RegionsTests Krea2OstrisTests Krea2OstrisConditioningRuntimeTests Krea2TextEncoderTests Krea2TextEncoderRuntimeTests Krea2TokenizerTests Krea2TokenizerRuntimeTests MossControlTests MossControlRuntimeTests MossLoadingProgressTests MossSingleFileRuntimeTests MossInt8FormatTests MossConvRotRuntimeTests MossEncoderProvisionTests MossTransformerProvisionTests MossEncoderFallbackTests MossUpstreamRuntimeTests MossRapidTests MossRegionsTests MossRegionsRuntimeTests AnimaEncoderProvisionTests FluxTokenizerTests FluxT5StreamLoraTests FluxEncoderProvisionTests FluxTextEncoderTests FluxTextEncoderRuntimeTests Flux1SingleFileRuntimeTests FluxControlRuntimeTests Flux2ControlTests Flux2ControlRuntimeTests QwenControlRuntimeTests SD3ControlRuntimeTests
                ComfyUIRuntimeTests GenerationRouterTests RuntimeCompatibilityTests
                DownloadedModelTests CheckpointConversionTests GgufComponentRuntimeTests DiTConversionTests PythonLauncherTests DependencyImportProgressTests ModelMergeTests ModelMergeLoraTests ModelMergeSyntheticTests ModelMergeCommonLayerTests ModelMergeBaseLayoutTests ModelMergeCompatibilityTests UnifiedModelMergeTests UnifiedImageTests ComfyUIImageWorkflowTests
                LocalImageTests SetupComfyUITests ResourcePathsTests InstallResourcesTests SmokeLayoutTests)
            add_test(NAME ${model_compatibility_test}
                COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/${model_compatibility_test}.py")
            set_tests_properties(${model_compatibility_test} PROPERTIES
                ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1;IILD_NATIVE_LIBRARY=$<TARGET_FILE:iiLocalDiffusion>")
        endforeach()
        set_tests_properties(GgufComponentRuntimeTests PROPERTIES SKIP_REGULAR_EXPRESSION "skipped=1")
        foreach(moss_hires_test IN ITEMS MossHiresMathTests MossHiresRuntimeTests)
            add_test(NAME ${moss_hires_test} COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/MossHiresRuntimeTests.py" ${moss_hires_test} -v)
            set_tests_properties(${moss_hires_test} PROPERTIES ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1"
                SKIP_REGULAR_EXPRESSION "Install (torch|the reference runtime) for synthetic MOSS")
        endforeach()
        # Do not report a green payload audit when the selected Python lacks its runtime.
        set_tests_properties(Krea2PayloadTests PROPERTIES
            SKIP_REGULAR_EXPRESSION "Install torch and safetensors for payload auditing")
        set_tests_properties(ProvisionedControlPreflightTests PROPERTIES
            SKIP_REGULAR_EXPRESSION "Set IILD_VERIFY_CONTROL_PREFLIGHT=header or real")
        foreach(generation_preset IN ITEMS sd15 sdxl-base flux1-schnell sdxl illustrious
                noobai noobai-v-pred flux1-dev flux1-krea-dev sd15-compatible flux1-schnell-compatible)
            set(generation_fixture "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/sdxl-base-manifest")
            if(generation_preset MATCHES "^sd15")
                set(generation_fixture "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/sd-v1-manifest")
            elseif(generation_preset MATCHES "^flux1")
                set(generation_fixture "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/flux1-schnell-manifest")
            endif()
            add_test(NAME ReferenceGenerateConfig-${generation_preset}
                COMMAND "${Python3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/reference/diffusers/generate.py"
                    --preset ${generation_preset} --model "${generation_fixture}" --print-config)
            set_tests_properties(ReferenceGenerateConfig-${generation_preset} PROPERTIES
                ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
        endforeach()

        add_test(
            NAME MlxValidationTests
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/MlxValidationTests.py"
        )
        set_tests_properties(MlxValidationTests PROPERTIES
            ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1"
        )

        add_test(NAME CoreMLConversionTests
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/CoreMLConversionTests.py")
        set_tests_properties(CoreMLConversionTests PROPERTIES
            ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")

        add_test(
            NAME ReferenceGenerateHelp
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/reference/diffusers/generate.py" --help
        )
        add_test(
            NAME ReferenceInspectHelp
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/reference/diffusers/inspect_pipeline.py" --help
        )
    endif()

    if(APPLE)
        # A developer's installed SDK paths must not override the freshly built
        # library (or a relocated install) and hide or remove symbols under test.
        get_property(iild_project_tests DIRECTORY PROPERTY TESTS)
        set_tests_properties(${iild_project_tests} PROPERTIES ENVIRONMENT_MODIFICATION
            "DYLD_LIBRARY_PATH=unset:;DYLD_FALLBACK_LIBRARY_PATH=unset:;DYLD_FRAMEWORK_PATH=unset:;DYLD_FALLBACK_FRAMEWORK_PATH=unset:;DYLD_VERSIONED_LIBRARY_PATH=unset:;DYLD_VERSIONED_FRAMEWORK_PATH=unset:")
    endif()
endif()

install(
    TARGETS iiLocalDiffusion
    EXPORT iiLocalDiffusionTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT Runtime
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT Runtime
)

if(IILD_PACKAGED_CRYPTO)
    # Crypto can carry an @rpath install name, including when FindOpenSSL makes
    # it UNKNOWN_LIBRARY. Retain its symlink chain for direct Python loading and
    # for a separately installed ModelPackaging CLI.
    foreach(iild_crypto_component IN ITEMS Runtime ModelPackaging)
        install(CODE "file(INSTALL DESTINATION \"\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}\"
            TYPE SHARED_LIBRARY FOLLOW_SYMLINK_CHAIN FILES \"$<TARGET_FILE:OpenSSL::Crypto>\")"
            COMPONENT ${iild_crypto_component})
    endforeach()
endif()

if(WIN32 AND IILD_ENABLE_MLX)
    # MLX's Python-oriented install puts these DLLs at the prefix root. Native
    # SDK consumers search bin alongside iiLocalDiffusion.dll instead.
    install(FILES "$<TARGET_FILE:mlx>" DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT Runtime)
    FetchContent_GetProperties(openblas SOURCE_DIR iild_openblas_source)
    file(GLOB iild_openblas_runtime "${iild_openblas_source}/bin/*.dll")
    if(NOT iild_openblas_runtime)
        message(FATAL_ERROR "The MLX OpenBLAS runtime DLL is missing")
    endif()
    install(FILES ${iild_openblas_runtime} DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT Runtime)
endif()

if(IILD_BUILD_TOOLS)
    install(TARGETS iild-run RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(TARGETS iild-model-package RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT ModelPackaging)
endif()

install(TARGETS iiModelPackaging EXPORT iiLocalDiffusionTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT ModelPackaging
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT ModelPackaging
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT ModelPackaging
    FRAMEWORK DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT ModelPackaging)
install(FILES src/ModelPackaging/ModelPackaging.hpp src/ModelPackaging/ModelInspection.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/ModelPackaging COMPONENT ModelPackaging)
install(FILES src/ModelPackaging/python/iild_model_packaging.py
    DESTINATION ${CMAKE_INSTALL_DATADIR}/iiLocalDiffusion/python COMPONENT ModelPackaging)

install(FILES README.md THIRD_PARTY_NOTICES.md DESTINATION ${CMAKE_INSTALL_DOCDIR} COMPONENT Runtime)
install(FILES ThirdParty/pybind11/LICENSE DESTINATION ${CMAKE_INSTALL_DOCDIR}/licenses/pybind11 COMPONENT Runtime)
install(DIRECTORY docs DESTINATION ${CMAKE_INSTALL_DOCDIR} COMPONENT Runtime FILES_MATCHING PATTERN "*.md" PATTERN "*.json")
# Accommodate existing checkouts with either directory spelling, including
# case-sensitive filesystems where the tracked spelling is lowercase.
set(iild_license_source_dir "${CMAKE_CURRENT_SOURCE_DIR}/docs/Licenses")
if(NOT EXISTS "${iild_license_source_dir}/DWPose.txt")
    set(iild_license_source_dir "${CMAKE_CURRENT_SOURCE_DIR}/docs/licenses")
endif()
install(FILES "${iild_license_source_dir}/DWPose.txt" "${iild_license_source_dir}/SwinIR-Apache-2.0.txt"
    "${iild_license_source_dir}/Real-ESRGAN-BSD-3-Clause.txt" "${iild_license_source_dir}/Dawn-BSD-3-Clause.txt"
    DESTINATION ${CMAKE_INSTALL_DOCDIR}/docs/licenses COMPONENT Runtime)
install(CODE "set(IILD_RETIRE_DATA_DIR \"${CMAKE_INSTALL_DATADIR}\")\ninclude(\"${CMAKE_CURRENT_SOURCE_DIR}/cmake/IildRetireBundledWeights.cmake\")"
    COMPONENT Runtime)
install(FILES resources/empty/generation-defaults.json
    DESTINATION ${CMAKE_INSTALL_DATADIR}/iiLocalDiffusion/resources COMPONENT Runtime)
install(FILES scripts/provision_flux1_text_encoders.py scripts/provision_flux1_schnell.py scripts/provision_flux1_canny.py scripts/provision_anima_text_encoder.py
    scripts/provision_krea2.py scripts/provision_depth_anything_v2.py scripts/provision_moss_text_encoder.py
    scripts/provision_moss_transformer.py scripts/provision_moss_control.py
    DESTINATION ${CMAKE_INSTALL_DATADIR}/iiLocalDiffusion/scripts COMPONENT Runtime)
foreach(iild_model_config IN ITEMS moss-image-sft krea2-raw krea2-turbo flux1-schnell)
  foreach(iild_config_file IN ITEMS model_index.json scheduler/scheduler_config.json transformer/config.json)
    get_filename_component(iild_config_dir "${iild_config_file}" DIRECTORY)
    install(FILES "resources/model-configs/${iild_model_config}/${iild_config_file}"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/iiLocalDiffusion/resources/model-configs/${iild_model_config}/${iild_config_dir}"
        COMPONENT Runtime)
  endforeach()
endforeach()
install(FILES resources/model-configs/flux1-schnell/transformer-source-shapes.json
    DESTINATION ${CMAKE_INSTALL_DATADIR}/iiLocalDiffusion/resources/model-configs/flux1-schnell COMPONENT Runtime)
include(cmake/IildInstallResources.cmake)
iild_install_resources("${CMAKE_CURRENT_SOURCE_DIR}/resources" "${CMAKE_INSTALL_DATADIR}/iiLocalDiffusion/resources")
install(FILES cmake/IildGenerationResources.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/iiLocalDiffusion)

if(IILD_INSTALL_PYTHON_REFERENCE)
    set(iild_reference_directory "${CMAKE_INSTALL_DATADIR}/iiLocalDiffusion/reference")
    # Consumers can reject an older discovered worker without executing it.
    # This capability describes application policy, not model or numeric limits.
    install(FILES resources/generation-worker-capabilities.json
        DESTINATION ${CMAKE_INSTALL_BINDIR} RENAME iild-generate.capabilities.json COMPONENT Runtime)
    if(NOT EXISTS "${iiFileProviderNative_PYTHON_DIRECTORY}/ii_file_provider/__init__.py")
        message(FATAL_ERROR "The iiFileProviderNative package must include its Python worker adapter")
    endif()
    install(DIRECTORY "${iiFileProviderNative_PYTHON_DIRECTORY}/ii_file_provider"
        DESTINATION ${iild_reference_directory}/diffusers COMPONENT Runtime
        FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)
    file(RELATIVE_PATH IILD_REFERENCE_FROM_BINDIR
        "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_BINDIR}"
        "${CMAKE_INSTALL_PREFIX}/${iild_reference_directory}")
    foreach(iild_python_command IN ITEMS generate merge convert)
        set(IILD_PYTHON_ENTRY "${iild_python_command}.py")
        configure_file(cmake/iild-python.py.in "${CMAKE_CURRENT_BINARY_DIR}/iild-${iild_python_command}" @ONLY)
        install(PROGRAMS "${CMAKE_CURRENT_BINARY_DIR}/iild-${iild_python_command}"
            DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT Runtime)
        if(WIN32 AND IILD_BUILD_TOOLS)
            if(NOT Python3_EXECUTABLE)
                find_package(Python3 3.10 COMPONENTS Interpreter REQUIRED)
            endif()
            configure_file(cmake/iild-python.py.in "${CMAKE_CURRENT_BINARY_DIR}/iild-${iild_python_command}.py" @ONLY)
            add_executable(iild-${iild_python_command} src/Tools/PythonLauncherWindows.cpp)
            target_compile_features(iild-${iild_python_command} PRIVATE cxx_std_23)
            target_compile_definitions(iild-${iild_python_command} PRIVATE
                IILD_DEFAULT_PYTHON="${Python3_EXECUTABLE}"
                IILD_SCRIPT_FILENAME="iild-${iild_python_command}.py")
            if(MINGW)
                target_link_options(iild-${iild_python_command} PRIVATE -municode)
            endif()
            install(TARGETS iild-${iild_python_command} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT Runtime)
            install(FILES "${CMAKE_CURRENT_BINARY_DIR}/iild-${iild_python_command}.py"
                DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT Runtime)
        endif()
    endforeach()
    if(WIN32 AND IILD_BUILD_TOOLS AND BUILD_TESTING)
        add_test(NAME WindowsPythonLauncherTests COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/WindowsPythonLauncherTests.py" "$<TARGET_FILE:iild-merge>")
    endif()
    unset(IILD_PYTHON_ENTRY)
    install(FILES reference/generate.py reference/merge.py reference/convert.py reference/setup_comfyui.py
        DESTINATION ${iild_reference_directory} COMPONENT Runtime)
    install(DIRECTORY reference/diffusers DESTINATION ${iild_reference_directory} COMPONENT Runtime
        FILES_MATCHING PATTERN "*.py" PATTERN "*.json" PATTERN "requirements*.txt" PATTERN "README.md"
        PATTERN ".venv" EXCLUDE PATTERN "__pycache__" EXCLUDE)
    install(FILES reference/diffusers/vendor_moss/LICENSE.txt
        DESTINATION ${iild_reference_directory}/diffusers/vendor_moss COMPONENT Runtime)
    install(DIRECTORY reference/diffusers/configs DESTINATION ${iild_reference_directory}/diffusers COMPONENT Runtime)
endif()

get_target_property(iild_provider_kind iiFileProvider::Native TYPE)
get_target_property(iild_provider_imported iiFileProvider::Native IMPORTED)
foreach(iild_provider_component IN ITEMS Runtime ModelPackaging)
    if(iild_provider_imported AND iild_provider_kind STREQUAL "SHARED_LIBRARY")
        install(IMPORTED_RUNTIME_ARTIFACTS iiFileProvider::Native
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT ${iild_provider_component}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT ${iild_provider_component})
    endif()
    install(DIRECTORY "${iiFileProviderNative_LICENSE_DIRECTORY}/"
        DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/iiFileProviderNative COMPONENT ${iild_provider_component})
endforeach()

install(
    FILES
        src/Export.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(
    FILES
        src/Compute/ComputeRuntime.hpp
        src/Compute/CoreMLModel.hpp
        src/Compute/LinearLayer.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/Compute
)

install(
    FILES
        src/Flux/FluxModelManifest.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/Flux
)

install(
    FILES src/Generation/NativeUpscaler.hpp src/Generation/NativeUpscalerBridge.hpp src/Generation/GenerationIO.hpp src/Generation/NativeDiffusion.hpp src/Generation/ImageFilterGeneration.hpp src/Generation/NativeVaeInspection.hpp src/Generation/NativeTextEncoderInspection.hpp src/Generation/ImageModelRouting.hpp src/Generation/ImagePackageBridge.hpp src/Generation/NativeExecutionControl.hpp src/Generation/NativeImageBridge.hpp src/Generation/NativeVideo.hpp src/Generation/NativeVideoBridge.hpp src/Generation/ImageParameters.hpp src/Generation/ImageWatermark.hpp src/Generation/NativePose.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/Generation
)

install(
    FILES
        src/ModelManifest/DiffusionModelManifest.hpp
        src/ModelManifest/ModelManifest.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/ModelManifest
)

install(
    FILES
        src/StableDiffusion/StableDiffusionModelManifest.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/StableDiffusion
)

configure_package_config_file(
    cmake/iiLocalDiffusionConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/iiLocalDiffusionConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/iiLocalDiffusion
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/iiLocalDiffusionConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion
)

install(
    EXPORT iiLocalDiffusionTargets
    FILE iiLocalDiffusionTargets.cmake
    NAMESPACE iiLocalDiffusion::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/iiLocalDiffusion
    COMPONENT ModelPackaging
)

install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/iiLocalDiffusionConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/iiLocalDiffusionConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/iiLocalDiffusion
    COMPONENT ModelPackaging
)

configure_file(cmake/RemoveRetiredRuntimes.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/RemoveRetiredRuntimes.cmake" @ONLY)
install(SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/RemoveRetiredRuntimes.cmake")
