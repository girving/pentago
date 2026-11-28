// Scratch: midsolve values of boards (one raw per line)
#include "pentago/high/board.h"
#include "pentago/mid/midengine.h"
#include <cstdio>
using namespace pentago;
int main() {
  const auto workspace = midsolve_workspace(18);
  unsigned long long raw;
  while (scanf("%llu", &raw) == 1) {
    const auto board = high_board_t::from_raw(raw);
    for (const auto& [r, v] : midsolve(board, workspace))
      if (r == board.raw()) printf("%llu %d\n", raw, v);
    fflush(stdout);
  }
}
