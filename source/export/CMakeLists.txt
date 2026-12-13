cmake_minimum_required(VERSION 3.13)
project(fused_graph_tool LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_RPATH_USE_ORIGIN TRUE)
set(FGT_SOURCE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
# Use installed SDK by default. Source trees remain explicit opt-in overrides.
set(RPPRT_ROOT "/usr/local/rpp" CACHE PATH "Installed RPPRT SDK or explicit source tree")
set(RPP_DRIVER_ROOT "/usr/local/rpp" CACHE PATH "Installed RPP driver SDK or explicit source tree")
option(FGT_HOST_ONLY "Build schema/manifest/comparison tests without SDK/device libraries" OFF)
set(YAML_ROOT "" CACHE PATH "Optional yaml-cpp installation prefix")
find_path(YAML_INCLUDE_DIR yaml-cpp/yaml.h HINTS "${YAML_ROOT}/include")
find_library(YAML_LIBRARY yaml-cpp HINTS "${YAML_ROOT}/lib" "${YAML_ROOT}/lib64")
if(NOT YAML_INCLUDE_DIR OR NOT YAML_LIBRARY)
 message(FATAL_ERROR "yaml-cpp is required; set YAML_INCLUDE_DIR and YAML_LIBRARY")
endif()
find_package(JPEG REQUIRED)
find_package(PNG REQUIRED)
add_library(fgt_config src/config.cpp src/compare.cpp src/presets.cpp src/preprocess.cpp src/image.cpp)
target_include_directories(fgt_config PUBLIC include ${YAML_INCLUDE_DIR})
target_link_libraries(fgt_config PUBLIC ${YAML_LIBRARY} JPEG::JPEG PNG::PNG)
if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9 AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
 target_link_libraries(fgt_config PUBLIC stdc++fs)
endif()
include(CTest)
# Shared CLI contract is host-testable without SDK libraries or a device.
add_library(fgt_cli src/cli.cpp)
target_link_libraries(fgt_cli PUBLIC fgt_config)
if(BUILD_TESTING)
 add_executable(fgt_cli_tests tests/cli_tests.cpp)
 target_link_libraries(fgt_cli_tests PRIVATE fgt_cli)
 add_test(NAME fgt_cli_tests COMMAND fgt_cli_tests)
 add_executable(fgt_host_tests tests/host_tests.cpp)
 target_link_libraries(fgt_host_tests PRIVATE fgt_config)
 add_test(NAME fgt_host_tests COMMAND fgt_host_tests)
 add_executable(fgt_image_tests tests/image_tests.cpp)
 target_link_libraries(fgt_image_tests PRIVATE fgt_config)
 add_test(NAME fgt_image_tests COMMAND fgt_image_tests)
 # Run the production supervisor against a fake runtime without any device SDK.
 add_executable(fgt_worker_test_driver src/main.cpp tests/worker_runtime_stub.cpp)
 target_link_libraries(fgt_worker_test_driver PRIVATE fgt_cli pthread)
 find_package(Python3 QUIET COMPONENTS Interpreter)
 if(Python3_Interpreter_FOUND)
  add_test(NAME fgt_worker_integration COMMAND ${Python3_EXECUTABLE}
   ${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_integration.py
   --program $<TARGET_FILE:fgt_worker_test_driver>)
 endif()
endif()
if(FGT_HOST_ONLY)
 return()
endif()
find_path(RPPRT_INCLUDE Infer.h HINTS "${RPPRT_ROOT}/include" NO_DEFAULT_PATH)
find_path(RPP_INCLUDE rpp_drv_api.h HINTS "${RPP_DRIVER_ROOT}/include" NO_DEFAULT_PATH)
find_library(RPPRT_LIBRARY RppRT HINTS "${RPPRT_ROOT}/lib" "${RPPRT_ROOT}/lib64" NO_DEFAULT_PATH)
find_library(ONNX_LIBRARY nvonnxparser HINTS "${RPPRT_ROOT}/lib" "${RPPRT_ROOT}/lib64" NO_DEFAULT_PATH)
find_library(RPP_LIBRARY urpp HINTS "${RPP_DRIVER_ROOT}/lib" "${RPP_DRIVER_ROOT}/lib64" "${RPP_DRIVER_ROOT}/build_ir/src/rpp_drv_client" NO_DEFAULT_PATH)
foreach(var RPPRT_INCLUDE RPP_INCLUDE RPPRT_LIBRARY ONNX_LIBRARY RPP_LIBRARY)
 if(NOT ${var})
  message(FATAL_ERROR "Missing ${var}; supply matching SDK or commons paths")
 endif()
endforeach()
message(STATUS "RPPRT SDK: ${RPPRT_ROOT}")
message(STATUS "RPPRT library: ${RPPRT_LIBRARY}")
message(STATUS "ONNX parser: ${ONNX_LIBRARY}")
message(STATUS "RPP driver SDK: ${RPP_DRIVER_ROOT}")
message(STATUS "RPP driver library: ${RPP_LIBRARY}")
set(RPP_KERNEL_COMPILER "/usr/local/bin/clang++" CACHE FILEPATH "RPP kernel compiler")
set(RPP_KERNEL_INCLUDE "${RPP_DRIVER_ROOT}/include" CACHE PATH "RPP compiler runtime headers")
if(NOT EXISTS "${RPP_KERNEL_COMPILER}")
 message(FATAL_ERROR "RPP_KERNEL_COMPILER is missing; set a compiler path or FGT_HOST_ONLY=ON")
endif()
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_INCLUDES ${RPP_INCLUDE})
set(CMAKE_REQUIRED_LIBRARIES ${RPP_LIBRARY})
check_cxx_source_compiles("#include <rpp_drv_api.h>
int main(){ RPP_GRAPH_IR_TENSOR_DESC t{}; RPPdeviceptr a{}; size_t b{}; return (int)rppGraphIRGetTensorDescByName(nullptr, \"x\", &t)+(int)rppGraphIRExecGetMemoryAddress(nullptr, t.memory, &a, &b); }" FGT_HAS_IR_MEMORY_API)
unset(CMAKE_REQUIRED_INCLUDES)
unset(CMAKE_REQUIRED_LIBRARIES)
if(NOT FGT_HAS_IR_MEMORY_API)
 message(FATAL_ERROR "Matching urpp/header with GraphIR tensor-description and memory-address APIs required")
endif()
set(CMAKE_REQUIRED_INCLUDES "${RPPRT_INCLUDE}" "${RPP_INCLUDE}")
check_cxx_source_compiles("#include <InferRuntimeCommon.h>
int main(){ infer1::IPluginV2SplitInputAxisExt* p=nullptr; return p!=nullptr; }" FGT_HAS_PLUGIN_SPLIT_INPUT_AXIS)
unset(CMAKE_REQUIRED_INCLUDES)
if(NOT FGT_HAS_PLUGIN_SPLIT_INPUT_AXIS)
 message(FATAL_ERROR "RPPRT needs the multi-output PreNMS split fix (IPluginV2SplitInputAxisExt); use matching SDK headers and libraries")
endif()
# Optional startup preload. No inference or replay target links against it.
set(AEOS_MODULE_DRIVER_INCLUDE_DIR "${RPP_INCLUDE}")
add_subdirectory(commons/aeos-plugin-utils)
# Build the actual commons plugin sources without aeosspdlog's GST dependency.
set(plugin_objects)
foreach(pair "aeos-ort-op/yuv2rgb" "aeos-nms-pre/nmspre")
 string(REPLACE "/" ";" fields "${pair}")
 list(GET fields 0 directory)
 list(GET fields 1 stem)
 set(object "${CMAKE_CURRENT_BINARY_DIR}/${stem}_kernel.o")
 add_custom_command(OUTPUT "${object}"
   COMMAND "${RPP_KERNEL_COMPILER}" -x cu -c
     "${FGT_SOURCE_ROOT}/commons/${directory}/src/${stem}_kernel.cu" -o "${object}"
     -fPIC -fno-unroll-loops -O3 -ffp-contract=off -nocudalib -nocudainc -save-temps -std=c++14 -gdwarf-4 -fno-ident "-ffile-prefix-map=${FGT_SOURCE_ROOT}=." -fdebug-compilation-dir=.
     "-I${FGT_SOURCE_ROOT}/commons/${directory}/includes" "-I${RPP_INCLUDE}" "-I${RPPRT_INCLUDE}" "-I${RPP_KERNEL_INCLUDE}"
   DEPENDS "${FGT_SOURCE_ROOT}/commons/${directory}/src/${stem}_kernel.cu"
           "${FGT_SOURCE_ROOT}/commons/${directory}/includes/${stem}_kernel.cuh"
   VERBATIM)
 set_source_files_properties("${object}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
 list(APPEND plugin_objects "${object}")
endforeach()
# Reuse the device-validated segmentation preparation kernels. Keep mask
# coefficients separate from the 80 class channels before the runtime NMS.
set(SEG_NMS_SOURCE "${FGT_SOURCE_ROOT}/commons/aeos-infer/graph/plugins")
set(SEG_NMS_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/seg_nms_prepare_kernel.o")
add_custom_command(OUTPUT "${SEG_NMS_OBJECT}"
 COMMAND "${RPP_KERNEL_COMPILER}" -x cu -c "${SEG_NMS_SOURCE}/seg_nms_prepare_kernel.cu" -o "${SEG_NMS_OBJECT}"
   -fPIC -fno-unroll-loops -O3 -ffp-contract=off -nocudalib -nocudainc -save-temps -std=c++14 -gdwarf-4 -fno-ident "-ffile-prefix-map=${FGT_SOURCE_ROOT}=." -fdebug-compilation-dir=.
   "-I${RPP_INCLUDE}" "-I${RPP_KERNEL_INCLUDE}"
 DEPENDS "${SEG_NMS_SOURCE}/seg_nms_prepare_kernel.cu" VERBATIM)
set_source_files_properties("${SEG_NMS_OBJECT}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(fgt_commons_plugins STATIC ${plugin_objects} "${SEG_NMS_OBJECT}"
 "${SEG_NMS_SOURCE}/seg_nms_prepare_plugin.cpp"
 "${FGT_SOURCE_ROOT}/commons/aeos-ort-op/src/yuv2rgb_plugin.cc"
 "${FGT_SOURCE_ROOT}/commons/aeos-nms-pre/src/nmspre_plugin.cc")
target_compile_definitions(fgt_commons_plugins PRIVATE AEOS_GRAPH_STANDALONE)
# Local plugin implementations must use their matching headers, not SDK copies.
target_include_directories(fgt_commons_plugins PUBLIC "${SEG_NMS_SOURCE}"
 "${FGT_SOURCE_ROOT}/commons/aeos-ort-op/includes" "${FGT_SOURCE_ROOT}/commons/aeos-nms-pre/includes"
 ${RPPRT_INCLUDE} ${RPP_INCLUDE})
target_link_libraries(fgt_commons_plugins PUBLIC ${RPP_LIBRARY} ${RPPRT_LIBRARY} ${CMAKE_DL_LIBS})
if(BUILD_TESTING)
 add_executable(fgt_seg_nms_prepare_config_test tests/seg_nms_prepare_config_test.cpp)
 target_link_libraries(fgt_seg_nms_prepare_config_test PRIVATE fgt_commons_plugins)
 add_test(NAME fgt_seg_nms_prepare_config_test COMMAND fgt_seg_nms_prepare_config_test)
 add_executable(fgt_nmspre_split_config_test tests/nmspre_split_config_test.cpp)
 target_link_libraries(fgt_nmspre_split_config_test PRIVATE fgt_commons_plugins)
 add_test(NAME fgt_nmspre_split_config_test COMMAND fgt_nmspre_split_config_test)
endif()
# No OpenStream top-level CMake or GStreamer package lookup.
add_subdirectory("${FGT_SOURCE_ROOT}/commons/aeos-infer/graph" "commons-graph")
add_library(fgt_metadata src/model_metadata.cpp)
target_link_libraries(fgt_metadata PUBLIC fgt_config aeosgraphbuild)
add_library(fgt_runtime src/runtime.cpp)
target_link_libraries(fgt_runtime PUBLIC fgt_config aeosgraphbuild ${RPP_LIBRARY} ${CMAKE_DL_LIBS})
set(FGT_PROGRAMS fused-graph-tool)
if(BUILD_TESTING)
 list(APPEND FGT_PROGRAMS fused-graph-ut)
endif()
foreach(program IN LISTS FGT_PROGRAMS)
 add_executable(${program} src/main.cpp)
 target_link_libraries(${program} PRIVATE fgt_cli fgt_runtime fgt_metadata pthread)
 target_compile_definitions(${program} PRIVATE FGT_MODEL_INSPECTION)
 if(program STREQUAL "fused-graph-ut")
  target_compile_definitions(${program} PRIVATE FGT_CLI_COMPARE_ONLY)
 endif()
endforeach()
# Device tests run explicitly with real YAML/input/model paths, never by default.
set(FGT_DEVICE_PACKAGE "" CACHE PATH "Export package for explicit device CTest")
if(BUILD_TESTING AND FGT_DEVICE_PACKAGE)
 add_test(NAME fgt_device_compare COMMAND fused-graph-ut --package ${FGT_DEVICE_PACKAGE})
 set_tests_properties(fgt_device_compare PROPERTIES LABELS device TIMEOUT 600)
endif()

if(BUILD_TESTING)
 add_library(fgt_ir_runtime src/runtime.cpp)
 target_compile_definitions(fgt_ir_runtime PRIVATE FGT_REPLAY_ONLY)
 target_include_directories(fgt_ir_runtime PRIVATE ${RPP_INCLUDE})
 target_link_libraries(fgt_ir_runtime PUBLIC fgt_config ${RPP_LIBRARY} ${CMAKE_DL_LIBS})
 add_executable(fused-graph-run src/main.cpp)
 target_link_libraries(fused-graph-run PRIVATE fgt_cli fgt_ir_runtime pthread)
 target_compile_definitions(fused-graph-run PRIVATE FGT_CLI_RUN_ONLY)
 add_test(NAME fgt_no_gstreamer_dependencies
  COMMAND ${CMAKE_COMMAND} -DPROGRAM=$<TARGET_FILE:fused-graph-tool>
  -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_dependencies.cmake)
 add_test(NAME fgt_replay_only_dependencies
  COMMAND ${CMAKE_COMMAND} -DPROGRAM=$<TARGET_FILE:fused-graph-run> -DREPLAY_ONLY=ON
  -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_dependencies.cmake)
endif()
# Model files are optional and never installed.
set(FGT_TEST_MODEL "" CACHE FILEPATH "Prepared YOLO11 segmentation ONNX for optional metadata tests")
if(BUILD_TESTING AND Python3_Interpreter_FOUND)
 add_test(NAME fgt_cli_integration COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_integration.py
  --tool $<TARGET_FILE:fused-graph-tool> --run $<TARGET_FILE:fused-graph-run>
  --ut $<TARGET_FILE:fused-graph-ut>)
 if(FGT_TEST_MODEL)
  add_test(NAME fgt_image_config_resolve COMMAND ${Python3_EXECUTABLE}
   ${CMAKE_CURRENT_SOURCE_DIR}/tests/image_config_resolve.py
   --tool $<TARGET_FILE:fused-graph-tool> --root ${FGT_SOURCE_ROOT} --model ${FGT_TEST_MODEL})
 endif()
 execute_process(COMMAND ${Python3_EXECUTABLE} -c "import cv2,numpy,onnxruntime"
                 RESULT_VARIABLE FGT_HAS_IMAGE_REFERENCE ERROR_QUIET)
 if(FGT_HAS_IMAGE_REFERENCE EQUAL 0)
  add_test(NAME fgt_image_reference COMMAND ${Python3_EXECUTABLE}
   ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_image_reference.py)
  execute_process(COMMAND ${Python3_EXECUTABLE} -c "import onnx,onnxsim"
                  RESULT_VARIABLE FGT_HAS_ONNX ERROR_QUIET)
  if(FGT_HAS_ONNX EQUAL 0)
   add_test(NAME fgt_graphir_export COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_graphir_export.py)
  endif()
 endif()
endif()

# The public launcher owns the conversion workflow. Native helpers stay private.
set_target_properties(fused-graph-tool PROPERTIES
 INSTALL_RPATH "/usr/local/rpp/lib;/usr/local/rpp/lib64")
install(PROGRAMS scripts/graphir_export.py DESTINATION . RENAME graphir-export)
install(TARGETS fused-graph-tool RUNTIME DESTINATION libexec)
install(FILES scripts/prepare_model.py scripts/cpu_reference.py scripts/verify_graph.py
              assets/test640.png DESTINATION libexec)
install(FILES README.md SUPPORTED_MODELS.md requirements.txt DESTINATION .)
set(CPACK_GENERATOR TGZ)
set(CPACK_PACKAGE_NAME "graphir-export")
set(CPACK_PACKAGE_VERSION "1.6.12.x")
set(CPACK_PACKAGE_FILE_NAME "${CPACK_PACKAGE_NAME}-${CPACK_PACKAGE_VERSION}-${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
set(CPACK_STRIP_FILES ON)
set(CPACK_PACKAGE_CHECKSUM SHA256)
include(CPack)
