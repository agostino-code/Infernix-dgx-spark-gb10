#include "runtime/expert_offload/prefix_pressure.h"

namespace infernix::runtime::paged_prefix {

HostPressure::HostPressure(PrefixCache*, int device, std::uint64_t reserve, bool, DiagnosticObserver, ExpertPressure)
    : monitor_(reserve, device) {}
void HostPressure::maintain(bool) {}

} // namespace infernix::runtime::paged_prefix
