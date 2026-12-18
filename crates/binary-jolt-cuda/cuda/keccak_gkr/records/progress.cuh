#pragma once

namespace bjk::k2 {
// I publishes this slot with the Z history before each launch. It must stay
// immutable through the proof drain.
struct Invocation {
  uint64_t proof, cut, generation, history_token;
  uint32_t live[2];
  uint64_t revision;
};
enum Phase : unsigned { Native, Opened, Pending, Registered, Early, Done };
struct Progress {
  Invocation id;
  uint64_t source;
  uint32_t phase, placed, native, split, gathers[2];
  uint32_t products[12], binds[12], triples[12], rounds[2], early[2];
  uint32_t vector, nonce;
};
static_assert(sizeof(Invocation) == 48 && sizeof(Progress) == 248);
constexpr unsigned invalid = 0x4b000032;

BJK_LOCAL bool fresh(const Progress& p, uint64_t invocation) {
  if (!invocation || p.source != invocation) return false;
  const auto& i = *at<const Invocation>(invocation);
  return i.revision && i.revision == p.id.revision &&
         i.proof == p.id.proof && i.cut == p.id.cut && i.generation == p.id.generation &&
         i.history_token == p.id.history_token && i.live[0] == p.id.live[0] &&
         i.live[1] == p.id.live[1];
}

template<class T> BJK_LOCAL Progress& progress(const T& j) {
  return *at<Progress>(j.evaluations + 65536 - 12288);
}

template<class T> BJK_LOCAL void current(T& j) {
  if (!j.invocation) return;
  const auto& i = *at<const Invocation>(j.invocation);
  for (unsigned p=0; p<2; ++p) j.live[p] = i.live[p] <= j.live[p] ? i.live[p] : 0;
}

// The RAM replay publishes these four words only after the last seam and patch.
// Recheck from each projection CTA: thread zero cannot publish a latch
// to the rest of this ordinary grid without an extra kernel boundary.
template<class T> BJK_LOCAL unsigned replay_status(const T& j) {
  const auto* counts = at<const unsigned>(j.fault);
  if (counts[0]) return counts[0];
  const auto* done = at<const uint64_t>(j.completion);
  const auto& i = *at<const Invocation>(j.invocation);
  // Z leases exactly the rows it ranked. Never use the graph capacity
  // as the accessible length, even on a retry in the same generation.
  for (unsigned p = 0; p < 2; ++p) {
    const auto* slots = j.counters[p];
    if (uint64_t(counts[slots[0]]) + counts[slots[1]] != i.live[p] ||
        (i.live[p] && (!j.source[p].ranked || !j.source[p].history))) return invalid;
  }
  return done[0] == i.generation && !done[1] && done[2] == j.completion_magic &&
         i.revision && i.history_token && done[3] == i.history_token &&
         i.live[0] <= j.live[0] && i.live[1] <= j.live[1] ? 0 : invalid;
}

template<class T> BJK_LOCAL void begin(const T& j, unsigned* status) {
  auto& p = progress(j);
  p = Progress{};
  p.id = *at<const Invocation>(j.invocation);
  p.source = j.invocation;
  *status = replay_status(j);
}
template<class T> BJK_LOCAL void placed(const T& j) {
  if (j.invocation) ++progress(j).placed;
}

BJK_LOCAL unsigned live(uint64_t receipt, unsigned corner) {
  return at<const Progress>(receipt)->id.live[corner];
}

BJK_LOCAL void begin_early(uint64_t receipt, uint64_t invocation, unsigned* status) {
  if (!receipt || *status) return;
  auto& p = *at<Progress>(receipt);
  if (p.phase != Registered || !fresh(p,invocation)) *status = invalid;
  else p.phase = Early;
}
BJK_LOCAL void early_round(uint64_t receipt, unsigned corner) {
  if (receipt) ++at<Progress>(receipt)->rounds[corner];
}
BJK_LOCAL void member(uint64_t receipt, unsigned corner) {
  // finish checks all five claims, then the common close must succeed.
  if (receipt) ++at<Progress>(receipt)->early[corner];
}
BJK_LOCAL void end_early(uint64_t receipt, uint64_t invocation, unsigned* status) {
  if (!receipt || *status) return;
  auto& p = *at<Progress>(receipt);
  if (p.phase != Early || !fresh(p,invocation)) *status = invalid;
  else p.phase = Done;
}
} // namespace bjk::k2
