infernix_add_test(infernix_deepseek_v41_config_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_config.cpp"
  LIBRARIES infernix_model_loading)
infernix_add_test(infernix_deepseek_v41_load_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_load.cpp"
  LIBRARIES infernix_model_loading)
set_tests_properties(infernix_deepseek_v41_load_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "real" TIMEOUT 600)

# The prefill forward on the real artifact against the reference dump of reference_dump.py.
infernix_add_test(infernix_deepseek_v41_forward_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_forward_real.cpp"
  LIBRARIES infernix_model_loading)
set_tests_properties(infernix_deepseek_v41_forward_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# The indexer selection on the real artifact (the layer-20 indexer weights, synthetic inputs).
infernix_add_test(infernix_deepseek_v41_indexer_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_indexer_real.cpp"
  LIBRARIES infernix_model_loading)
set_tests_properties(infernix_deepseek_v41_indexer_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# The DSpark drafter round on the real artifact (synthetic captured main_hidden).
infernix_add_test(infernix_deepseek_v41_draft_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_draft_real.cpp"
  LIBRARIES infernix_model_loading)
set_tests_properties(infernix_deepseek_v41_draft_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# The tokenizer against the ds4-dfm-rs reference ids (generate_tokenizer_golden.py).
infernix_add_test(infernix_deepseek_v41_tokenizer_golden_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tokenizer_golden_real.cpp"
  LIBRARIES infernix_model_loading infernix_model_runtime infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_deepseek_v41_tokenizer_golden_real_test PROPERTIES SKIP_RETURN_CODE 77)

# The DSML prompt renderer against the encoding oracle goldens (generate_prompt_golden.py).
infernix_add_test(infernix_deepseek_v41_prompt_golden_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prompt_golden.cpp"
  LIBRARIES infernix_model_loading infernix::json
  NEEDS_SOURCE_DIR)

# The decode step on the real artifact: the seeded state (prefill) then the decode steps against
# the full prefill's columns (design §8 chaos-level metrics) and determinism.
infernix_add_test(infernix_deepseek_v41_decode_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_decode_real.cpp"
  LIBRARIES infernix_model_loading)
set_tests_properties(infernix_deepseek_v41_decode_real_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "real" TIMEOUT 900)

# The DeepSeek-V4.1 frontend: PromptInput -> DSML -> token ids (the tokenizer resources).
infernix_add_test(infernix_deepseek_v41_frontend_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend_real.cpp"
  LIBRARIES infernix_model_loading)
set_tests_properties(infernix_deepseek_v41_frontend_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "real" TIMEOUT 300)

# The DeepSeek-V4.1 output session: channels, stops, thinking budget, DSML tool calls.
infernix_add_test(infernix_deepseek_v41_output_session_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_output_session_real.cpp"
  LIBRARIES infernix_model_loading)
set_tests_properties(infernix_deepseek_v41_output_session_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "real" TIMEOUT 300)

# The DeepSeek-V4.1 Program on the real artifact: plan/bind/prefill/decode/commit/finish driven
# directly as the EngineCore drives it, with the output session decoding the sampled tokens.
infernix_add_test(infernix_deepseek_v41_program_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_program_real.cpp"
  LIBRARIES infernix_model_loading)
set_tests_properties(infernix_deepseek_v41_program_real_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "real" TIMEOUT 900)

# DeepSeek-V4.1 through the public Engine: construction, prepare, submit, wait.
infernix_add_test(infernix_deepseek_v41_engine_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_real.cpp"
  LIBRARIES infernix_engine infernix_model_loading)
set_tests_properties(infernix_deepseek_v41_engine_real_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "real" TIMEOUT 900)
