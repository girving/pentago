// Scratch: adversarial soundness and exactness fuzzing of tie_prover_t against midsolve
//
// usage: fuzz_tie <stones> <count> <seed>
// For each board: claims with 3 free replies must be sound; at 28+ stones, claims with enough free
// replies to reach the end of the game must be exact.  Boards come from uniform sampling, play that
// never ends the game early, careful play (no move allows an immediate win), and rotation edge
// cases.  Prints one line per failure and a summary.
#include "pentago/cascade/tie.h"
#include "pentago/base/score.h"
#include "pentago/mid/midengine.h"
#include "pentago/utility/random.h"
#include "pentago/utility/wall_time.h"
#include <cstdio>
#include <cstdlib>
using namespace pentago;

static int exact(const high_board_t board) {
  static Array<halfsuper_s> workspace = midsolve_workspace(18);
  for (const auto& [raw, v] : midsolve(board, workspace))
    if (raw == board.raw()) return v;
  GEODE_ASSERT(false);
}

static side_t rot(const side_t s, const int r) {
  return high_board_t(s, 0, 1).rotate(r >> 1, r & 1 ? 1 : -1).side(0);
}

static bool wins_now(const side_t me, const side_t them) {
  for (const int c : range(64)) {
    const side_t x = side_t(1) << c;
    if (!(x & side_mask) || (x & (me|them))) continue;
    if (won(me | x)) return true;
    for (const int r : range(8))
      if (won(rot(me | x, r)) && !won(rot(them, r))) return true;
  }
  return false;
}

// Random play; kind 1 never ends the game early, kind 2 also never allows an immediate win
static high_board_t play(Random& random, const int stones, const int kind, const int tries) {
  for (int restart = 0; restart < tries; restart++) {
    side_t side[2] = {0, 0};
    int n = 0;
    for (; n < stones; n++) {
      const int t = n & 1;
      bool moved = false;
      for (int attempt = 0; attempt < 200 && !moved; attempt++) {
        const int c = random.uniform<int>(0, 36), r = random.uniform<int>(0, 8);
        const side_t x = side_t(1) << (16*(c/9) + c%9);
        if (x & (side[0] | side[1])) continue;
        if (won(side[t] | x)) continue;
        const side_t me = rot(side[t] | x, r), them = rot(side[!t], r);
        if (won(me) || won(them) || (me|them) == side_mask) continue;
        if (kind == 2 && wins_now(them, me)) continue;
        side[t] = me, side[!t] = them, moved = true;
      }
      if (!moved) break;
    }
    if (n == stones) return high_board_t(side[0], side[1], 2*stones);
  }
  return high_board_t();
}

static bool rotation_edge(const high_board_t board) {
  const int t = board.turn();
  for (const int c : range(64)) {
    const side_t x = side_t(1) << c;
    if (!(x & side_mask) || (x & (board.side(0) | board.side(1)))) continue;
    const auto placed = board.place(c);
    if (won(placed.side(t))) continue;
    for (const int q : range(4))
      for (const int d : {-1, 1})
        if (won(placed.rotate(q, d).side(!t))) return true;
  }
  return false;
}

int main(int argc, char** argv) {
  const int stones = atoi(argv[1]), count = atoi(argv[2]);
  Random random(atoi(argv[3]));
  tie_prover_t prover;
  int checked = 0, claims = 0, ties = 0, exact_checks = 0, failures = 0, kinds[4] = {};
  for (int i = 0; i < count; i++) {
    high_board_t board;
    int kind = i % 4;
    if (kind == 0) board = high_board_t::from_board(random_board(random, stones), false);
    else if (kind == 3) {
      for (int a = 0; a < 2000; a++) {
        board = high_board_t::from_board(random_board(random, stones), false);
        if (!board.done() && rotation_edge(board)) break;
      }
    } else board = play(random, stones, kind, 50);
    if (board.count() != stones || board.done()) continue;
    kinds[kind]++;
    const int v = exact(board);
    const auto r = prover.prove(board, 3, 0.5);
    checked++;
    claims += (r.mover >= 0) + (r.other >= 0), ties += r.tie();
    if ((r.mover >= 0 && v < 0) || (r.other >= 0 && v > 0)) {
      printf("UNSOUND %s value %d mover %d other %d kind %d\n", board.name().c_str(), v, r.mover, r.other, kind);
      failures++;
    }
    if (stones >= 28) {
      const auto start = wall_time();
      const auto e = prover.prove(board, 36 - stones, 5);
      if (!e.timeout) {
        exact_checks++;
        if ((e.mover >= 0) != (v >= 0) || (e.other >= 0) != (v <= 0)) {
          printf("INEXACT %s value %d mover %d other %d kind %d time %g\n", board.name().c_str(), v, e.mover,
                 e.other, kind, (wall_time() - start).seconds());
          failures++;
        }
      }
    }
  }
  printf("stones %d: checked %d (kinds %d %d %d %d), claims %d, ties %d, exact checks %d, failures %d\n", stones,
         checked, kinds[0], kinds[1], kinds[2], kinds[3], claims, ties, exact_checks, failures);
  return 0;
}
