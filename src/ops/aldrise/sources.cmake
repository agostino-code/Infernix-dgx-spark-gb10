# The ALDRISE Q4-DSpark-16 drafter's Ops (include/infernix/ops/aldrise_dspark.h): the
# tap5_hc4 conditioning, the WideEngram-56 hashed memory with the INT8 DP4A Markov modulation, and
# the sub-vocabulary top-k remap; plus the opt-in Spancast-v28 recurrent proposer and its
# Spancast/PoE tree variant (include/infernix/ops/aldrise_spancast.h).
target_sources(infernix_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/dspark.cu"
  "${CMAKE_CURRENT_LIST_DIR}/spancast.cu"
  "${CMAKE_CURRENT_LIST_DIR}/spancast_poe.cu"
)
