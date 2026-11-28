// Scratch: kids17 with tie prover cutoffs inside the superengine (scratch copy in threat/search2)
//
// usage: kids17 <mode> <count> <seed> [check]
//   mode r: random 17 stone boards; mode f: boards read from stdin ("board" per line)
// For each board: every placement (19) and rotation (8) child gets the cheap cascade stages
// (superengine, then tie prover); a placement with any unresolved child falls back to one midsolve
// of the placed board, which gives all 8 rotations.  Reports total time, the time until all 19
// placement values are known (a placement stops once some rotation wins for the player to move),
// and the number of midsolve fallbacks.  (Placement-value timing to come.)  With "check", every value is verified against midsolve.
#include "pentago/cascade/tie.h"
#include "threat/search2/superengine.h"
#include "threat/search2/supertable.h"
#include "pentago/base/score.h"
#include "pentago/mid/midengine.h"
#include "pentago/utility/random.h"
#include "pentago/utility/wall_time.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace pentago;
using std::vector;

struct result_t {
  double total = 0;  // Seconds for all 152 children
  // Seconds per stage: superengine and tie prover split into settled and wasted, then midsolve
  double super_ok = 0, super_fail = 0, tie_ok = 0, tie_fail = 0, mid = 0;
  int fallbacks = 0, stages[3] = {0, 0, 0};
  int value = -2;  // For the player to move at 17 stones
  int child_ties = 0;
  std::vector<double> place_times;  // Seconds per placement, for parallel estimates
};

static Array<halfsuper_s> workspace;

// Knobs: per-child caps for the cheap stages, and a per-placement budget for them, after which the
// placement goes straight to midsolve
static double super_cap = 0.3, tie_cap = 1, place_budget = 1e9;

// Values of all 8 rotations of a placed board, by midsolve, indexed by rotation 2*q + (d > 0)
static void mid_children(const high_board_t placed, int* values) {
  const auto mv = midsolve(placed, workspace);
  for (const int r : range(8)) {
    const auto child = placed.rotate(r >> 1, r & 1 ? 1 : -1);
    values[r] = 2;
    for (const auto& [raw, v] : mv)
      if (raw == child.raw()) values[r] = v;
    GEODE_ASSERT(values[r] != 2);
  }
}

static int super_search(const high_board_t board, const double seconds) {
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

static tie_prover_t* tie_prover;

static result_t solve(const high_board_t board, const bool check) {
  result_t R;
  const auto start = wall_time();
  int best = -1;  // Value for the player to move
  for (const int c : range(64)) {
    if (!(board.empty_mask() >> c & 1)) continue;
    const auto placed = board.place(c);
    if (placed.done()) {  // Placement win (or tie)
      best = std::max(best, placed.immediate_value());  // For the placer, whose turn it still is
      continue;
    }
    int values[8];
    bool unresolved = false;
    const auto place_start = wall_time();
    for (const int r : range(8)) {
      const auto child = placed.rotate(r >> 1, r & 1 ? 1 : -1);
      if ((wall_time() - place_start).seconds() > place_budget) {
        values[r] = 2, unresolved = true;
        continue;
      }
      if (child.done()) {
        values[r] = child.immediate_value();  // For the opponent, who is to move
      } else {
        auto t0 = wall_time();
        const int s = super_search(child, super_cap);
        const double ts = (wall_time() - t0).seconds();
        if (s != 2) {
          values[r] = s, R.stages[0]++, R.super_ok += ts;
        } else {
          R.super_fail += ts;
          t0 = wall_time();
          const bool tie = tie_cap > 0 && tie_prover->prove(child, 4, tie_cap).tie();
          const double tt = (wall_time() - t0).seconds();
          if (tie) values[r] = 0, R.stages[1]++, R.tie_ok += tt;
          else values[r] = 2, unresolved = true, R.tie_fail += tt;
        }
      }
    }
    if (unresolved) {
      int mv[8];
      const auto t0 = wall_time();
      mid_children(placed, mv);
      R.mid += (wall_time() - t0).seconds();
      for (const int r : range(8))
        if (values[r] == 2) values[r] = mv[r];
      R.fallbacks++;
      R.stages[2]++;
    }
    R.place_times.push_back((wall_time() - place_start).seconds());
    for (const int r : range(8)) {
      best = std::max(best, -values[r]);
      R.child_ties += values[r] == 0;
    }
    if (check) {
      int mv[8];
      mid_children(placed, mv);
      for (const int r : range(8)) GEODE_ASSERT(values[r] == mv[r], "mismatch");
    }
  }
  R.total = (wall_time() - start).seconds();
  R.value = best;
  return R;
}

int main(int argc, char** argv) {
  const char mode = argv[1][0];
  const int count = atoi(argv[2]);
  Random random(atoi(argv[3]));
  const bool check = argc > 4 && !strcmp(argv[4], "check");
  if (getenv("SUPER_CAP")) super_cap = atof(getenv("SUPER_CAP"));
  if (getenv("TIE_CAP")) tie_cap = atof(getenv("TIE_CAP"));
  if (getenv("PLACE_BUDGET")) place_budget = atof(getenv("PLACE_BUDGET"));
  workspace = midsolve_workspace(18);
  init_supertable(22, false);
  tie_prover_t cut_prover, stage_prover;
  tie_prover = &stage_prover;
  if (!getenv("NOCUT")) {
    super_tie.prover = &cut_prover;
    super_tie.min_depth = getenv("MIN_DEPTH") ? atoi(getenv("MIN_DEPTH")) : 6;
    super_tie.max_states = getenv("MAX_STATES") ? atoi(getenv("MAX_STATES")) : 64;
    super_tie.depth = 0;
  }
  for (int i = 0; i < count; i++) {
    high_board_t board;
    if (mode == 'r') {
      do board = high_board_t::from_board(random_board(random, 17), false); while (board.done());
    } else {
      unsigned long long raw;
      if (scanf("%llu", &raw) != 1) break;
      board = high_board_t::from_raw(raw);
    }
    const auto R = solve(board, check);
    printf("board %19llu value %2d total %7.3f s fallbacks %2d stages %3d %3d %2d child_ties %3d "
           "time super %.2f+%.2f tie %.2f+%.2f mid %.2f\n",
           (unsigned long long)board.raw(), R.value, R.total, R.fallbacks, R.stages[0], R.stages[1], R.stages[2],
           R.child_ties, R.super_ok, R.super_fail, R.tie_ok, R.tie_fail, R.mid);
    printf("places");
    for (const double t : R.place_times) printf(" %.3f", t);
    printf("\n");
    fflush(stdout);
  }
  return 0;
}
