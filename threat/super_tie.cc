// Scratch: does a tie prover cutoff inside the superengine settle more children of hard 17 stone
// positions within a short time cap?
//
// usage: super_tie < boards  (17 stone raw boards, one per line)
// env: TIECUT=1 enables cutoffs; CAP (seconds per child, default 0.05); MIN_DEPTH, MAX_STATES,
// TDEPTH (free replies), TSEC (seconds per tie prover call)
#include "pentago/base/board.h"
#include "pentago/cascade/tie.h"
#include "pentago/high/board.h"
#include "pentago/utility/wall_time.h"
#include "threat/search2/superengine.h"
#include "threat/search2/supertable.h"
#include <cstdio>
#include <cstdlib>
using namespace pentago;

static int search(const high_board_t board, const double seconds) {
  const board_t b = flip_board(board.board(), board.turn());
  const int full = 36 - board.count();
  const auto start = wall_time();
  for (int d = 1; d <= full; d++) {
    bool not_win = false;
    if (d & 1 || d == full) {
      if ((super_evaluate(true, d, b, Vector<int,4>()) & 3) == 2) return 1;
      not_win = true;
    }
    if (!(d & 1) || d == full) {
      if ((super_evaluate(false, d, b, Vector<int,4>()) & 3) == 0) return -1;
      if (d == full && not_win) return 0;
    }
    if ((wall_time() - start).seconds() > seconds) break;
  }
  return 2;
}

static double env(const char* name, const double def) { return getenv(name) ? atof(getenv(name)) : def; }

int main() {
  init_supertable(22, false);
  tie_prover_t prover;
  if (env("TIECUT", 0)) {
    super_tie.prover = &prover;
    super_tie.min_depth = env("MIN_DEPTH", 4);
    super_tie.max_states = env("MAX_STATES", 8);
    super_tie.depth = env("TDEPTH", 0);
    super_tie.seconds = env("TSEC", 0.01);
  }
  const double cap = env("CAP", 0.05);
  unsigned long long raw;
  int children = 0, settled = 0, counts[3] = {0, 0, 0};
  double total = 0;
  while (scanf("%llu", &raw) == 1) {
    const auto board = high_board_t::from_raw(raw);
    for (const int c : range(64)) {
      if (!(board.empty_mask() >> c & 1)) continue;
      const auto placed = board.place(c);
      if (placed.done()) continue;
      for (const int r : range(8)) {
        const auto child = placed.rotate(r >> 1, r & 1 ? 1 : -1);
        if (child.done()) continue;
        const auto start = wall_time();
        const int v = search(child, cap);
        const double t = (wall_time() - start).seconds();
        total += t, children++;
        if (v != 2) settled++, counts[v + 1]++;
        printf("child %llu %d %.4f\n", (unsigned long long)child.raw(), v, t);
      }
    }
  }
  fprintf(stderr, "children %d, settled %d (loss %d, tie %d, win %d), total %.2f s\n", children, settled, counts[0],
          counts[1], counts[2], total);
  return 0;
}
