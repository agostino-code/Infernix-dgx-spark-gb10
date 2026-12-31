# Test declarations are included from tests/CMakeLists.txt so executable paths and
# CTest working directories stay under build/tests.
function(infernix_test_includes target)
  infernix_internal_includes(${target})
  target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/tests)
endfunction()

# ARGS are passed to the executable by the registered test of the same name.
function(infernix_add_test name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "NEEDS_SOURCE_DIR" "" "SOURCES;LIBRARIES;ARGS")
  add_executable(${name} ${arg_SOURCES})
  infernix_test_includes(${name})
  target_link_libraries(${name} PRIVATE ${arg_LIBRARIES})
  infernix_utf8_manifest(${name})
  if(arg_NEEDS_SOURCE_DIR)
    target_compile_definitions(${name} PRIVATE
      INFERNIX_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
      INFERNIX_PYTHON_EXECUTABLE="${Python3_EXECUTABLE}")
  endif()
  add_test(NAME ${name} COMMAND ${name} ${arg_ARGS})
endfunction()

# Apply these to the translation unit containing the oracle, including shared
# test support libraries. Executable options do not propagate into those libraries.
function(infernix_op_oracle_options target)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math>
      $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
  endif()
  if(CMAKE_CUDA_HOST_COMPILER_ID MATCHES "GNU|Clang" OR CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-fast-math>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
  endif()
endfunction()

# Each process that launches a kernel from libinfernix_ops.a's monolithic -rdc=true fatbin
# decompresses ~4.3 GiB of private dirty anonymous memory (~4.8 GiB UMA baseline per process).
# Derive CTest PROCESSORS weights from the host's logical core count so `ctest --parallel "$(nproc)"`
# runs at most 4 standard ops CUDA tests (or 2 heavy >= 9 GiB tests) concurrently regardless of
# core count (~35 GiB worst-case UMA on GB10) while leaving CPU-only tests at full parallelism.
cmake_host_system_information(RESULT _infernix_logical_cores QUERY NUMBER_OF_LOGICAL_CORES)
if(NOT _infernix_logical_cores OR _infernix_logical_cores LESS 1)
  set(_infernix_logical_cores 20)
endif()
math(EXPR INFERNIX_OPS_CUDA_TEST_PROCESSORS "(${_infernix_logical_cores} + 3) / 4")
math(EXPR INFERNIX_OPS_HEAVY_TEST_PROCESSORS "(${_infernix_logical_cores} + 1) / 2")

function(infernix_libraries_need_ops_cuda out_var)
  set(_needs FALSE)
  foreach(_lib IN LISTS ARGN)
    if(_lib MATCHES "^infernix_(ops|linear.*_test_support)$")
      set(_needs TRUE)
    endif()
  endforeach()
  set(${out_var} ${_needs} PARENT_SCOPE)
endfunction()

function(infernix_add_op_test name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "NEEDS_SOURCE_DIR" "" "SOURCES;LIBRARIES;ARGS")
  infernix_add_test(${name} ${ARGN})
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  infernix_libraries_need_ops_cuda(_needs_ops_cuda ${arg_LIBRARIES})
  if(_needs_ops_cuda)
    set_tests_properties(${name} PROPERTIES PROCESSORS ${INFERNIX_OPS_CUDA_TEST_PROCESSORS})
  endif()
  infernix_op_oracle_options(${name})
endfunction()

# Registers an extra CTest entry that invokes an existing family op executable (or Python wrapper
# around one), applying SKIP_RETURN_CODE 77 and the ops CUDA PROCESSORS weight automatically.
# Pass HEAVY for entries whose peak UMA exceeds ~9 GiB (e.g., wide/causal attention or large heads).
function(infernix_add_family_op_variant name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "HEAVY" "" "COMMAND")
  if(NOT arg_COMMAND)
    message(FATAL_ERROR "${name}: infernix_add_family_op_variant needs COMMAND")
  endif()
  if(arg_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "${name}: unexpected arguments to infernix_add_family_op_variant: ${arg_UNPARSED_ARGUMENTS}")
  endif()
  add_test(NAME ${name} COMMAND ${arg_COMMAND})
  if(arg_HEAVY)
    set(_procs ${INFERNIX_OPS_HEAVY_TEST_PROCESSORS})
  else()
    set(_procs ${INFERNIX_OPS_CUDA_TEST_PROCESSORS})
  endif()
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77 PROCESSORS ${_procs})
endfunction()

# The op tests under tests/ops link into one executable per family, infernix_ops_<family>_test
# (tests/ops/op_family.h), instead of one each: a test's sources and libraries join its family, its
# CTest entry runs `infernix_ops_<family>_test <name>` (name: the stem of infernix_<name>_test), and
# ${<test>_COMMAND} holds that command for further entries of the same test. NO_TEST adds the test to
# its family without an entry of its own. infernix_finish_op_families() creates the executables.
function(infernix_add_family_op_test name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "NO_TEST" "FAMILY" "SOURCES;LIBRARIES;ARGS")
  if(NOT arg_FAMILY)
    message(FATAL_ERROR "${name}: an op test needs its FAMILY")
  endif()
  string(REGEX REPLACE "^infernix_(.*)_test$" "\\1" member "${name}")
  set(target infernix_ops_${arg_FAMILY}_test)
  set_property(GLOBAL APPEND PROPERTY INFERNIX_OP_FAMILIES ${arg_FAMILY})
  set_property(GLOBAL APPEND PROPERTY INFERNIX_OP_FAMILY_${arg_FAMILY}_SOURCES ${arg_SOURCES})
  set_property(GLOBAL APPEND PROPERTY INFERNIX_OP_FAMILY_${arg_FAMILY}_LIBRARIES ${arg_LIBRARIES})
  if(NOT arg_NO_TEST)
    add_test(NAME ${name} COMMAND ${target} ${member} ${arg_ARGS})
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
    infernix_libraries_need_ops_cuda(_needs_ops_cuda ${arg_LIBRARIES})
    if(_needs_ops_cuda)
      set_tests_properties(${name} PROPERTIES PROCESSORS ${INFERNIX_OPS_CUDA_TEST_PROCESSORS})
    endif()
  endif()
  set(${name}_COMMAND ${target} ${member} PARENT_SCOPE)
endfunction()

function(infernix_finish_op_families)
  get_property(families GLOBAL PROPERTY INFERNIX_OP_FAMILIES)
  list(REMOVE_DUPLICATES families)
  foreach(family IN LISTS families)
    get_property(sources GLOBAL PROPERTY INFERNIX_OP_FAMILY_${family}_SOURCES)
    get_property(libraries GLOBAL PROPERTY INFERNIX_OP_FAMILY_${family}_LIBRARIES)
    list(REMOVE_DUPLICATES sources)
    list(REMOVE_DUPLICATES libraries)
    set(target infernix_ops_${family}_test)
    add_executable(${target} "${PROJECT_SOURCE_DIR}/tests/ops/op_family.cpp" ${sources})
    infernix_test_includes(${target})
    target_link_libraries(${target} PRIVATE ${libraries})
    infernix_op_oracle_options(${target})
    infernix_utf8_manifest(${target})
  endforeach()
endfunction()
