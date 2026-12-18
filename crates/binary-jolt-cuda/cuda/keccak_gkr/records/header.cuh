#pragma once
#include <cstdint>

namespace bjk::k2 {
struct Header {
  uint32_t cycle_flags, bases[3];
};
static_assert(sizeof(Header) == 16);
} // namespace bjk::k2
