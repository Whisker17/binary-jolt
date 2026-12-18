#include "scheduled_certificate.cuh"

extern "C" void binary_jolt_scheduled_certificate_host(
    const bjc_certificate::ScheduledCertificate* args, bjc_certificate::ScheduledOp op) {
  using namespace bjc_certificate;
  const ScheduledCertificate& a = *args;
  switch (op) {
  case ScheduledOp::Bind:
    for (uint64_t pair = 0; pair < a.expression.n[0] / 2; ++pair) scheduled_bind(a, pair);
    break;
  case ScheduledOp::Round: {
    F128 sums[COEFFICIENTS]{};
    for (uint64_t pair = 0; pair < a.expression.n[0] / 2; ++pair) scheduled_add(a, pair, sums);
    for (unsigned k = 0; k <= a.degree; ++k) scheduled_reply(a, k, sums[k]);
    break;
  }
  case ScheduledOp::Outputs:
    scheduled_outputs(a);
    break;
  }
}
