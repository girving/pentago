// Scratch: the first 9 children of a 17 stone board with midsolve values, for a regression test
#include "pentago/high/board.h"
#include "pentago/mid/midengine.h"
#include <cstdio>
#include <cstdlib>
using namespace pentago;

int main(int argc, char** argv) {
  const auto board = high_board_t::from_raw(strtoull(argv[1], 0, 10));
  const auto workspace = midsolve_workspace(18);
  int n = 0;
  for (const int c : range(64)) {
    if (!(board.empty_mask() >> c & 1) || n >= 9) continue;
    const auto placed = board.place(c);
    if (placed.done()) continue;
    const auto values = midsolve(placed, workspace);
    for (const int r : range(8)) {
      if (n >= 9) break;
      const auto child = placed.rotate(r >> 1, r & 1 ? 1 : -1);
      if (child.done()) continue;
      for (const auto& [raw, v] : values)
        if (raw == child.raw()) printf("  {%lluull, %d, 0},\n", (unsigned long long)raw, v);
      n++;
    }
  }
  return 0;
}
