cmake_minimum_required(VERSION 3.10)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(aeos_module_intercept LANGUAGES CXX)
endif()

find_path(AEOS_MODULE_DRIVER_INCLUDE_DIR rpp_drv_api.h HINTS /usr/local/rpp/include)
if(NOT AEOS_MODULE_DRIVER_INCLUDE_DIR)
    message(FATAL_ERROR "rpp_drv_api.h was not found; set AEOS_MODULE_DRIVER_INCLUDE_DIR")
endif()
find_package(Threads REQUIRED)

# This target is deliberately not linked to OpenStream or liburpp. It is only
# loaded by the launcher when the user requests module interception.
add_library(aeos_module_intercept SHARED src/module_load_interpose.cpp src/module_image_cache.cpp)
target_include_directories(aeos_module_intercept PRIVATE include)
target_include_directories(aeos_module_intercept SYSTEM PRIVATE ${AEOS_MODULE_DRIVER_INCLUDE_DIR})
target_compile_definitions(aeos_module_intercept PRIVATE _GNU_SOURCE)
target_compile_options(aeos_module_intercept PRIVATE -Wall -Wextra -Werror)
target_link_libraries(aeos_module_intercept PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)
set_target_properties(aeos_module_intercept PROPERTIES CXX_STANDARD 14 CXX_STANDARD_REQUIRED YES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
    LINK_FLAGS "-Wl,--no-undefined -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/module_intercept.exports"
    LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/module_intercept.exports")
install(TARGETS aeos_module_intercept LIBRARY DESTINATION libexec)
install(PROGRAMS ${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/run-fused-graph-tool.sh DESTINATION libexec)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/run-fused-graph-tool.sh
    ${CMAKE_BINARY_DIR}/scripts/run-fused-graph-tool.sh COPYONLY)
