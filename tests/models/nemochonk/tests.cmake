# The NemoChonk prefill forward on the real artifact (finite outputs; the last column's argmax).
infernix_add_test(infernix_nemochonk_forward_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_forward_real.cpp"
  LIBRARIES infernix_model_loading)
set_tests_properties(infernix_nemochonk_forward_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# The decode step on the real artifact: the seeded state (prefill) then one decode token against
# the full prefill's last column (the same argmax).
infernix_add_test(infernix_nemochonk_decode_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_decode_real.cpp"
  LIBRARIES infernix_model_loading)
set_tests_properties(infernix_nemochonk_decode_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)
