// Included in each replay and consumer namespace, including the host oracle.
namespace ranked {
#ifdef __CUDACC__
#define BJK_RANKED __host__ __device__
#else
#define BJK_RANKED
#endif
constexpr unsigned cycle_bits = 26;
BJK_RANKED constexpr uint32_t call_header(uint32_t cycle, unsigned flavour) {
  return cycle | (flavour << cycle_bits);
}
BJK_RANKED constexpr unsigned cycle(uint32_t header) {
  return header & ((1u << cycle_bits) - 1);
}
BJK_RANKED constexpr unsigned flavour(uint32_t header) {
  return header >> cycle_bits;
}
#undef BJK_RANKED
} // namespace ranked
