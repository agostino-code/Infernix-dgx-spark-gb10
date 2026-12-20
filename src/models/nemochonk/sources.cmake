# NemoChonk (Mistral 5 Nano, NemoChonkForCausalLM / model type nemochonk_text): its own model
# architecture. The config joins infernix_model_loading; execution and the Program join as they land.
target_sources(infernix_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/parameters.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/forward.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/decode.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/vision_tower.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/fast_paths.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/program.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/resources.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/image.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/prompt.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/frontend.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/output_session.cpp"
)
