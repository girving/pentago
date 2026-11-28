// Scratch: time the rotation-abstracted forward superengine on 18 stone boards with known values.
//
// Reads lines "board value" (value for the player to move) on stdin, handles every boards[i] with
// i % stride == offset, and runs iterative deepening: at each depth, an aggressive search (proves a
// win within depth) and a passive search (proves a loss).  At full depth the pair proves a tie.
// Stops at the first proof or when cumulative time passes the cap.
//
// usage: super <stride> <offset> <cap seconds> < boards
#include "pentago/base/board.h"
#include "pentago/base/score.h"
#include "threat/search2/superengine.h"
#include "threat/search2/supertable.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace pentago;

int main(int argc, char** argv) {
  const int stride = atoi(argv[1]), offset = atoi(argv[2]);
  const double cap = atof(argv[3]);
  init_supertable(22, false);
  const bool parity = getenv("PARITY") && atoi(getenv("PARITY"));
  unsigned long long b;
  int v;
  for (int i = 0; scanf("%llu %d", &b, &v) == 2; i++) {
    if (i % stride != offset) continue;
    clear_supertable();
    const auto t0 = std::chrono::steady_clock::now();
    const int full = 36 - popcount(unpack(board_t(b), 0) | unpack(board_t(b), 1));
    int proven = 2, depth = 0;  // proven: -1, 0, 1 or 2 for unknown
    double t = 0;
    for (int d = 1; d <= full && proven == 2 && t < cap; d++) {
      depth = d;
      // With PARITY, search for wins only at odd depths and losses only at even depths (plus both at
      // full depth).  A search to depth d covers all shorter lines, so this only delays a few proofs.
      const bool try_win = !parity || d & 1 || d == full, try_loss = !parity || !(d & 1) || d == full;
      bool not_win = false;
      if (try_win) {
        const score_t w = super_evaluate(true, d, board_t(b), Vector<int,4>());
        if ((w & 3) == 2) proven = 1;
        else not_win = true;
      }
      if (proven == 2 && try_loss) {
        const score_t l = super_evaluate(false, d, board_t(b), Vector<int,4>());
        if ((l & 3) == 0) proven = -1;
        else if (d == full && not_win) proven = 0;
      }
      t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    printf("board %19llu value %2d proven %2d depth %2d time %.4g%s\n", b, v, proven, depth, t,
           proven != 2 && v != 2 && proven != v ? " UNSOUND" : "");
    fflush(stdout);
  }
  return 0;
}
