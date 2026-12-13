# The ALDRISE Q4-DSpark-16 drafter's Ops (include/infernix/ops/aldrise_dspark16.h): the
# tap5_hc4 conditioning, the WideEngram-56 hashed memory with the INT8 DP4A Markov modulation, and
# the sub-vocabulary top-k remap.
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/dspark16.cu")
