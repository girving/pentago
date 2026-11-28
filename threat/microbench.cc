// Scratch: per-call cost of the superengine's hot primitives against their halfsuper counterparts.
#include "pentago/base/board.h"
#include "pentago/base/superscore.h"
#include "pentago/base/symmetry.h"
#include "pentago/mid/halfsuper.h"
#include "pentago/utility/random.h"
#include <chrono>
#include <cstdio>
#include <vector>
using namespace pentago;

template<class F> static double ns(const char* name, const int n, F f) {
  double best = 1e9;
  for (int rep = 0; rep < 5; rep++) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  printf("%-28s %6.1f ns\n", name, 1e9 * best / n);
  return best;
}

int main() {
  Random random(3);
  const int n = 1 << 20;
  std::vector<side_t> sides(n);
  std::vector<board_t> boards(n);
  for (int i = 0; i < n; i++) {
    boards[i] = random_board(random, 18);
    sides[i] = unpack(boards[i], 0);
  }
  volatile uint64_t sink = 0;
  ns("super_wins", n, [&]() { uint64_t s = 0; for (const auto x : sides) { const super_t w = super_wins(x); s += w.v[0] ^ w.v[3]; } sink = s; });
  ns("halfsuper_wins", n, [&]() { uint64_t s = 0; for (const auto x : sides) { const halfsuper_t w = halfsuper_wins(x, x & 1); s += w.s.x[0] ^ w.s.x[1]; } sink = s; });
  ns("rmax(super_t)", n, [&]() { super_t w = super_wins(sides[0]); uint64_t s = 0; for (int i = 0; i < n; i++) { w = rmax(w) ^ super_t(i, 0, 0, i); s += w.v[1]; } sink = s; });
  ns("rmax(halfsuper_t)", n, [&]() { halfsuper_t w = halfsuper_wins(sides[0], 0); uint64_t s = 0; for (int i = 0; i < n; i++) { w = rmax(w) ^ halfsuper_t(i, i); s += w.s.x[0]; } sink = s; });
  ns("superstandardize", n, [&]() { uint64_t s = 0; for (const auto b : boards) s += std::get<0>(superstandardize(b)); sink = s; });
  ns("standardize (global only)", n, [&]() { uint64_t s = 0; for (const auto b : boards) s += standardize(b); sink = s; });
  return 0;
}
