// Scratch: along random playouts from given boards, at what stone count do positions become dead
// (neither player can complete five in a row with its remaining stones, even with free rotations)?
//
// usage: dead <playouts> < boards   (lines "board value"; only ties are used)
#include "pentago/base/board.h"
#include "pentago/base/score.h"
#include "pentago/utility/random.h"
#include <cstdio>
#include <cstdlib>
using namespace pentago;

static bool dead(const side_t s0, const side_t s1, const int stones) {
  // Player to move at stones has ceil((36-stones)/2) placements left, the other floor
  const int left = 36 - stones, mover = stones & 1;
  const side_t s[2] = {s0, s1};
  for (const int p : {0, 1}) {
    const int mine = p == mover ? (left + 1) / 2 : left / 2;
    const int c = arbitrarily_rotated_win_closeness(s[p], s[!p]);
    if (c && 6 - (c >> 16) <= mine) return false;
  }
  return true;
}

int main(int argc, char** argv) {
  const int playouts = atoi(argv[1]);
  Random random(17);
  unsigned long long b;
  int v, hist[37] = {0}, done_early = 0, total = 0;
  while (scanf("%llu %d", &b, &v) == 2) {
    if (v != 0) continue;
    for (int k = 0; k < playouts; k++) {
      side_t s[2] = {unpack(board_t(b), 0), unpack(board_t(b), 1)};
      int stones = popcount(s[0] | s[1]);
      total++;
      for (;;) {
        if (dead(s[0], s[1], stones)) { hist[stones]++; break; }
        if (won(s[0]) || won(s[1]) || stones == 36) { done_early++; break; }
        // Random move: place, then rotate a random quadrant
        const int t = stones & 1;
        side_t empty = side_mask & ~(s[0] | s[1]);
        int j = random.uniform<int>(0, popcount(empty));
        while (j--) empty &= empty - 1;
        s[t] |= empty & -empty;
        stones++;
        if (won(s[t])) { done_early++; break; }
        const int q = random.uniform<int>(0, 4), d = random.uniform<int>(0, 2);
        for (const int p : {0, 1}) {
          const quadrant_t old = quadrant(s[p], q);
          s[p] ^= side_t(old ^ rotations[old][d]) << 16*q;
        }
      }
    }
  }
  printf("%d playouts from ties: %d ended by a win or full board before going dead\n", total, done_early);
  for (int i = 0; i <= 36; i++) if (hist[i]) printf("  dead at %2d stones: %5.1f%%\n", i, 100.0 * hist[i] / total);
  return 0;
}
