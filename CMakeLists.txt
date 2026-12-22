cmake_minimum_required(VERSION 3.24)
project(VoltaXceedDense VERSION 0.1.3 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(VXD_CUDA "Enable CUDA Volta sm_70 / Turing sm_75 / Ampere sm_80-86 GPU execution and FITQ-128 encoder" ON)
option(VXD_WERROR "Treat compiler warnings as errors" OFF)
option(VXD_PTXAS_AUDIT "Emit single-threaded -Xptxas=-v register/spill logs for zero-spill CI audit" OFF)

if(DEFINED AXD_CUDA AND NOT DEFINED VXD_CUDA_EXPLICIT)
  set(VXD_CUDA "${AXD_CUDA}")
endif()
if(DEFINED AXD_WERROR)
  set(VXD_WERROR "${AXD_WERROR}")
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(MSVC)
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/utf-8;/EHsc;/bigobj;/arch:AVX2>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/EHsc,/permissive-,/bigobj,/arch:AVX2,/wd4100,/wd4189,/wd4244,/wd4267,/wd4324,/wd4456,/wd4458>"
  )
  if(VXD_WERROR)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/WX>")
  endif()
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wno-unused-parameter;-mavx2;-mfma;-mf16c;-ffp-contract=off>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets;-Xcompiler=-mavx2,-mfma,-mf16c,-ffp-contract=off>"
  )
  if(VXD_WERROR)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Werror>")
  endif()
endif()
if(VXD_PTXAS_AUDIT)
  add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--threads;1;-Xptxas=-v>")
endif()

set(_VXD_BUILD_ID "0.1.3-sm70")
set_source_files_properties(
  src/platform/platform_common.cpp
  PROPERTIES COMPILE_DEFINITIONS "VX_BUILD_ID=\"${_VXD_BUILD_ID}\""
)
set_source_files_properties(
  src/probe/probe_host.cpp
  src/probe/probe_cuda.cu
  PROPERTIES COMPILE_DEFINITIONS
    "VX_VERSION_STR=\"${PROJECT_VERSION}\";CX_BRAND_NAME=\"VoltaXceed-Dense\";CX_BRAND_SLUG=\"voltaxceed-dense\""
)

if(VXD_CUDA)
  # Probe CUDAToolkit version before enable_language(CUDA):
  #   - CUDA 11.x / 12.x (standard on Linux Tesla V100 servers): native Volta `70-real` + Turing `75-real` + Ampere `80-real;86-real`
  #   - CUDA 13.x+ (dropped compute_70): default to `75-real;80-real;86-real` so local dev/converter builds cleanly
  find_package(CUDAToolkit REQUIRED)
  if(NOT DEFINED VXD_CUDA_ARCH)
    if(DEFINED AXD_CUDA_ARCH)
      set(VXD_CUDA_ARCH "${AXD_CUDA_ARCH}")
    elseif(CUDAToolkit_VERSION VERSION_LESS "13.0")
      set(VXD_CUDA_ARCH "70-real;75-real;80-real;86-real")
    else()
      message(STATUS "VoltaXceed-Dense: CUDA ${CUDAToolkit_VERSION} >= 13.0 detected (nvcc dropped sm_70); building sm_75/sm_80/sm_86 fatbin (use CUDA 12.x on V100 for native sm_70 SASS).")
      set(VXD_CUDA_ARCH "75-real;80-real;86-real")
    endif()
  endif()
  set(CMAKE_CUDA_ARCHITECTURES "${VXD_CUDA_ARCH}")
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  if(MSVC)
    if(NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
      set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
    endif()
    add_link_options(/NODEFAULTLIB:LIBCMT "$<$<CONFIG:Debug>:/NODEFAULTLIB:LIBCMTD>")
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  message(STATUS "VoltaXceed-Dense CUDA ${CUDAToolkit_VERSION} architectures: ${CMAKE_CUDA_ARCHITECTURES}")
endif()

add_library(vxdhost STATIC
  src/platform/platform_common.cpp
  src/platform/platform_linux.cpp
  src/platform/platform_windows.cpp
  src/core/ggml_types.cpp
  src/core/json.cpp
  src/gguf/gguf.cpp
  src/probe/probe_host.cpp
  src/quant/dequant.cpp
  src/tokenizer/tokenizer.cpp
  src/model/dense_model.cpp
  src/plan/dense_planner.cpp
  src/kern/cpu_fitq_avx2.cpp
  src/spec/json_grammar.cpp
  src/spec/prose.cpp
  src/spec/batch_scheduler.cpp
  src/ref/dense_ref.cpp
  src/lora/lora_adapter.cpp
  src/vision/vision_image.cpp
)
target_include_directories(vxdhost PUBLIC src third_party)
if(WIN32)
  target_link_libraries(vxdhost PUBLIC synchronization ws2_32 shell32 winhttp)
else()
  find_package(Threads REQUIRED)
  target_link_libraries(vxdhost PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
endif()

if(VXD_CUDA)
  target_compile_definitions(vxdhost PUBLIC AXD_HAVE_CUDA=1 VXD_HAVE_CUDA=1)
  add_library(vxdcuda STATIC
    src/probe/probe_cuda.cu
    src/quant/fitq_encoder_128.cu
    src/quant/vtq_encoder_sm70.cu
    src/engine/hybrid_engine.cu
    src/engine/tp2_engine.cu
    src/vision/vision_encoder.cu
    src/spec/dflash_drafter.cu
    src/spec/speculative.cpp
    src/server/openai_server.cpp
    src/cli/axd_kcheck.cu
  )
  target_compile_definitions(vxdcuda PUBLIC AXD_HAVE_CUDA=1 VXD_HAVE_CUDA=1 VX_HAVE_CUDA=1)
  if(DEFINED CUDAToolkit_LIBRARY_DIR AND NOT "${CUDAToolkit_LIBRARY_DIR}" STREQUAL "")
    target_compile_definitions(vxdcuda PUBLIC "VXD_CUDATOOLKIT_LIBDIR=\"${CUDAToolkit_LIBRARY_DIR}\"")
  endif()
  target_include_directories(vxdcuda PUBLIC src)
  target_link_libraries(vxdcuda PUBLIC vxdhost CUDA::cudart_static)
  target_link_libraries(vxdhost PUBLIC CUDA::cudart_static)

  add_library(fitq_encoder SHARED src/quant/fitq_encoder_128.cu)
  target_compile_definitions(fitq_encoder PRIVATE AXD_FITQ_DLL_EXPORT=1)
  target_link_libraries(fitq_encoder PRIVATE CUDA::cudart_static)

  add_library(vtq_encoder SHARED src/quant/vtq_encoder_sm70.cu)
  target_include_directories(vtq_encoder PRIVATE src)
  target_compile_definitions(vtq_encoder PRIVATE AXD_VTQ_DLL_EXPORT=1)
  target_link_libraries(vtq_encoder PRIVATE CUDA::cudart_static)
else()
  target_sources(vxdhost PRIVATE src/server/openai_server.cpp)
endif()

add_executable(vxd src/cli/axd_main.cpp)
if(VXD_CUDA)
  target_link_libraries(vxd PRIVATE vxdcuda vxdhost vxdcuda)
  if(UNIX AND DEFINED CUDAToolkit_LIBRARY_DIR AND NOT "${CUDAToolkit_LIBRARY_DIR}" STREQUAL "")
    set_target_properties(vxd PROPERTIES BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
  endif()
else()
  target_link_libraries(vxd PRIVATE vxdhost)
endif()

enable_testing()
add_executable(vxd-host-tests tests/test_axd_host.cpp)
if(VXD_CUDA)
  target_link_libraries(vxd-host-tests PRIVATE vxdcuda vxdhost vxdcuda)
else()
  target_link_libraries(vxd-host-tests PRIVATE vxdhost)
endif()
add_test(NAME vxd-host-tests COMMAND vxd-host-tests)

add_executable(vxd-hyper-w3-policy-fixture tests/hyper_w3_policy_fixture.cpp)
target_link_libraries(vxd-hyper-w3-policy-fixture PRIVATE vxdhost)
add_test(NAME vxd-hyper-w3-policy-fixture COMMAND vxd-hyper-w3-policy-fixture)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_test(
    NAME vxd-ptxas-audit-selftest
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_audit_ptxas_spills.py
      --script ${CMAKE_CURRENT_SOURCE_DIR}/scripts/audit_ptxas_spills.py
  )
endif()
