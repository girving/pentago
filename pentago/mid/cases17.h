// Exact values of real 17 stone positions, for tests
//
// Computing these takes 19 dense 18 stone midsolves per board, about 35 s, so they are stored.  To check
// them again against midsolve, run
//   build/release/tiled_test DISABLED_goldens17
#pragma once

#include "pentago/mid/midengine.h"
#include "pentago/utility/test_assert.h"
namespace pentago {

// Values are in midsolve's order (see midsolve_traverse), one of -0+ each: for each empty spot, the 8
// rotations of the placement and then the placement itself, and last the board
struct case17_t { raw_t raw; const char* values; };

// Positions from user traffic: two the cascade settles in well under a second, one that takes it several
// seconds, and one it gives up on by default (8 placements need a midsolve)
static const case17_t cases17[] = {
  {5061495148003858120ull,
   "++++++++-++++++++-++++++++-++++++++-++++++++-++++++++-++++++++-++++++++-++++++++-+++++"
   "+++-++++++++-++++++++-++++++++-++++++++-++++++++-++++++++-++++++++-++++++++-++++++++--"},
  {2978024040404418614ull,
   "++++++++-++++++++-++++++++-++++++++-++++++++-++++++++-++++++++-++++++++-++++++++-+++-+"
   "++++++++++++-++++++++-++++++++-++++++++-++++++++-++++++++-+++0++++0++++++++-++++++++-+"},
  {141300439400251708ull,
   "0+-++++++0+0-000++0+++++++0-++++++++++++++++-++++++++-0+++++++0++++++++-0+++++++00++++"
   "+++00+++++++00+++++++00+++++++0++++++++-00++++++000++++++000++++++0-++++++++-+++++++++"},
  {108387709992836170ull,
   "00+++++0000+++++000++++++0000++++000++++++++-+00000+00++++++++-00++++0000++++++00+0+++"
   "++0000+++++00+0+++++000++++++00+0+++++00++++++++-++++++++-++++++++-+0+++++000++++++000"},
};

// Check values from any solver, boards and order included
static inline void check17(const case17_t& c, const mid_values_t& values) {
  const auto root = high_board_t::from_raw(c.raw);
  PENTAGO_ASSERT_EQ(root.count(), 17);
  PENTAGO_ASSERT_EQ(values.size(), 1 + 19 + 19*8);
  int n = 0;
  const auto check = [&](const high_board_t board) {
    const auto& [raw, value] = values[n];
    PENTAGO_ASSERT_EQ(raw, board.raw());
    ASSERT_EQ("-0+"[value + 1], c.values[n]) << "root " << c.raw << ", board " << raw << ", entry " << n;
    n++;
  };
  for (const int bit : range(64)) {
    if (!(root.empty_mask() & side_t(1) << bit)) continue;
    const auto placed = root.place(bit);
    for (const int s : range(8))
      check(placed.rotate(s >> 1, s & 1 ? -1 : 1));
    check(placed);
  }
  check(root);
}

}  // namespace pentago
