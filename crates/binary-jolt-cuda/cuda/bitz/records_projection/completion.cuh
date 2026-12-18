#pragma once

struct CompletionKey {
  uint64_t ticket, generation, source, primary, secondary;
};

BJC_BATCH unsigned completion_status(const ResidentNode& node, const unsigned* fault,
                                     CompletionKey key) {
  using bjc_bitz::Status;
  if (!fault) return unsigned(Status::BadPlan);
  if (*fault) return *fault;
  if (!key.ticket || !node.front || !node.cursor || node.generation != key.generation ||
      node.front->input.fault != fault) return unsigned(Status::Stale);
  const auto& front = *node.front;
  const auto& id = front.input.expected;
  if (id.proof != key.ticket || id.generation != key.generation || id.source != key.source ||
      front.input.bits.p[0] != key.primary || front.input.bits.p[3] != key.secondary)
    return unsigned(Status::Stale);
  const auto status = front.check(bjc_bitz::Step::Complete);
  if (status != Status::Ok) return unsigned(status);
  const auto& b = *node.cursor;
  if (node.op != ResidentOp::Normalize || b.stage != BatchStage::Complete ||
      !front.expected_jobs || front.completed != front.expected_jobs ||
      front.issued != front.completed || front.packet) return unsigned(Status::Order);
  return b.front == &front && batch_live(b) ? 0 : unsigned(Status::Stale);
}

#ifndef BJC_TREE_HOST
extern "C" size_t binary_jolt_bitz_packet_bytes() { return sizeof(ResidentNode); }

__global__ void finish_arithmetic(const ResidentNode* node, unsigned* fault,
                                  CompletionKey key, uint64_t* out) {
  const unsigned status = completion_status(*node,fault,key);
  if (status) bjc_records::latch(fault,status);
  out[0] = key.ticket;
  out[1] = *fault;
}

extern "C" int binary_jolt_bitz_complete(cudaStream_t stream, const void* node, uint64_t bytes,
                                         unsigned* fault, CompletionKey key, uint64_t* out) {
  if (!node || bytes < sizeof(ResidentNode) || uint64_t(node)%alignof(ResidentNode) ||
      !fault || !out || !key.ticket) return int(cudaErrorInvalidValue);
  finish_arithmetic<<<1,1,0,stream>>>(static_cast<const ResidentNode*>(node),fault,key,out);
  return int(cudaGetLastError());
}
#endif
