# Independent commons network construction. No aeosinfer_context/GStreamer.
add_library(aeosgraphbuild src/aeos_graph_builder.cpp)
target_include_directories(aeosgraphbuild PUBLIC include
 "${FGT_SOURCE_ROOT}/commons/aeos-ort-op/includes" "${FGT_SOURCE_ROOT}/commons/aeos-nms-pre/includes"
 ${RPPRT_INCLUDE} ${RPP_INCLUDE} ${YAML_INCLUDE_DIR}
 PRIVATE plugins)
target_link_libraries(aeosgraphbuild PUBLIC ${RPPRT_LIBRARY} ${ONNX_LIBRARY} ${YAML_LIBRARY} fgt_commons_plugins)
