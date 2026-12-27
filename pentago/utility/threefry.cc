// Threefry-2x64-20 from Salmon et al. 2011, Parallel random numbers: as easy as 1, 2, 3
//
// Bit for bit the same as threefry2x64 in https://github.com/DEShawResearch/random123.

#include "pentago/utility/threefry.h"
namespace pentago {

uint128_t threefry(uint128_t key, uint128_t ctr) {
  const uint64_t k[3] = {uint64_t(key), uint64_t(key >> 64),
                         0x1BD11BDAA9FC1A22 ^ uint64_t(key) ^ uint64_t(key >> 64)};
  uint64_t x = uint64_t(ctr) + k[0];
  uint64_t y = uint64_t(ctr >> 64) + k[1];
  const auto mix = [&](const int r) { x += y; y = (y << r | y >> (64 - r)) ^ x; };
  #pragma GCC unroll 5
  for (int i = 1; i <= 5; i++) {  // 4 rounds, then a key injection
    if (i & 1) { mix(16); mix(42); mix(12); mix(31); }
    else       { mix(16); mix(32); mix(24); mix(21); }
    x += k[i % 3];
    y += k[(i + 1) % 3] + i;
  }
  return uint128_t(y) << 64 | x;
}

}  // namespace pentago
