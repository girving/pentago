// Scratch: how often can a random 18 stone board be proven by a short forced-move (threat space) search?
//
// The prover is a depth-limited AND-OR search on plain boards.  The attacker considers only moves after
// which, if the defender passed, the attacker would win immediately (a threat); the defender considers
// every move, so any proof found is sound.  Each board's exact value comes from midsolve.
//
// usage: threat <boards> <seed> <max depth> <threads> [u|g|s] [nofilter]
//   u: uniformly random 18 stone boards without five in a row; g: random games up to 18 stones;
//   s: random games avoiding one move blunders (see sensible_game)
#include "pentago/base/board.h"
#include "pentago/base/score.h"
#include "pentago/high/board.h"
#include "pentago/mid/midengine.h"
#include "pentago/utility/random.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
using namespace pentago;
using std::vector;

static uint16_t R[2][512];  // Quadrant rotations, matching high_board_t::rotate
static bool filter = true;

static void init_rotations() {
  for (const int d : {0, 1})
    for (int old = 0; old < 512; old++) {
      int quad = 0;
      for (int i = 0; i < 9; i++)
        if (old >> i & 1)
          quad |= 1 << (4 - (2*d-1)*(3*(i%3) - i/3 - 2));
      R[d][old] = quad;
    }
}

static inline side_t rot(const side_t s, const int q, const int d) {
  const int old = quadrant(s, q);
  return s ^ side_t(old ^ R[d][old]) << 16*q;
}

struct counts_t { int64_t win_now = 0, nodes = 0; };
static thread_local counts_t counts;

// Does a (to move) have an immediate win, by placement alone or placement and rotation without b
// also winning?  If spots is given, collect all winning placements.
static bool win_now(const side_t a, const side_t b, side_t* spots = nullptr) {
  counts.win_now++;
  bool any = false;
  for (side_t m = side_mask & ~(a|b); m; m &= m-1) {
    const side_t ap = a | (m & -m);
    bool w = won(ap);
    for (int r = 0; !w && r < 8; r++) {
      const int q = r >> 1, d = r & 1;
      w = won(rot(ap, q, d)) && !won(rot(b, q, d));
    }
    if (w) {
      if (!spots) return true;
      *spots |= m & -m;
      any = true;
    }
  }
  return any;
}

static bool defend(const side_t b, const side_t a, const int depth);

// Can a (to move) force a win against b within depth of its own moves?
static bool win(const side_t a, const side_t b, const int depth) {
  counts.nodes++;
  if (win_now(a, b)) return true;
  if (depth <= 1) return false;
  for (side_t m = side_mask & ~(a|b); m; m &= m-1) {
    const side_t ap = a | (m & -m);  // Not a win, since win_now failed
    for (int r = 0; r < 8; r++) {
      const int q = r >> 1, d = r & 1;
      const side_t a2 = rot(ap, q, d), b2 = rot(b, q, d);
      if (won(a2) || won(b2)) continue;  // Tie or loss, since not a win
      if (filter && !win_now(a2, b2)) continue;  // Not a threat
      if (defend(b2, a2, depth - 1)) return true;
    }
  }
  return false;
}

// Does every move of b (to move) lose to a within depth of a's moves?
static bool defend(const side_t b, const side_t a, const int depth) {
  counts.nodes++;
  // Try blocking placements first, since they are the likely refutations
  side_t spots = 0;
  win_now(a, b, &spots);
  const side_t empty = side_mask & ~(a|b);
  for (const side_t set : {spots, empty & ~spots}) {
    for (side_t m = set; m; m &= m-1) {
      const side_t bp = b | (m & -m);
      if (won(bp)) return false;
      for (int r = 0; r < 8; r++) {
        const int q = r >> 1, d = r & 1;
        const side_t b2 = rot(bp, q, d), a2 = rot(a, q, d);
        if (won(b2)) return false;  // b wins or ties
        if (won(a2)) continue;  // b rotated into a loss
        if (!win(a2, b2, depth)) return false;
      }
    }
  }
  return true;
}

// Does every move of a (to move) lose to b within depth of b's moves?
static bool lose(const side_t a, const side_t b, const int depth) {
  for (side_t m = side_mask & ~(a|b); m; m &= m-1) {
    const side_t ap = a | (m & -m);
    if (won(ap)) return false;
    for (int r = 0; r < 8; r++) {
      const int q = r >> 1, d = r & 1;
      const side_t a2 = rot(ap, q, d), b2 = rot(b, q, d);
      if (won(a2)) return false;  // Win or tie
      if (won(b2)) continue;
      if (!win(b2, a2, depth)) return false;
    }
  }
  return true;
}

static board_t random_game(Random& random, const int stones) {
  for (;;) {
    high_board_t board;
    while (board.count() < stones || board.middle()) {
      const auto moves = board.moves();
      board = moves[random.uniform<int>(0, moves.size())];
      if (board.done()) break;
    }
    if (!board.done()) return board.board();
  }
}

// Random games in which each player avoids one move blunders: take an immediate win if there is one
// (ending the game, so we restart), otherwise play uniformly among moves that leave the opponent no
// immediate win.  Restart if there are none.
static board_t sensible_game(Random& random, const int stones) {
  for (;;) {
    side_t s[2] = {0, 0};
    bool ok = true;
    for (int k = 0; k < stones && ok; k++) {
      const int t = k & 1;
      const side_t a = s[t], b = s[!t];
      if (win_now(a, b)) { ok = false; break; }
      vector<std::pair<side_t,side_t>> safe;
      for (side_t m = side_mask & ~(a|b); m; m &= m-1) {
        const side_t ap = a | (m & -m);
        for (int r = 0; r < 8; r++) {
          const side_t a2 = rot(ap, r >> 1, r & 1), b2 = rot(b, r >> 1, r & 1);
          if (!won(a2) && !won(b2) && !win_now(b2, a2)) safe.emplace_back(a2, b2);
        }
      }
      if (safe.empty()) { ok = false; break; }
      const auto [a2, b2] = safe[random.uniform<int>(0, int(safe.size()))];
      s[t] = a2, s[!t] = b2;
    }
    if (ok) return pack(s[0], s[1]);
  }
}

int main(int argc, char** argv) {
  if (argc < 5) {
    fprintf(stderr, "usage: threat <boards> <seed> <max depth> <threads> [u|g|s] [nofilter]\n");
    return 1;
  }
  const int stones = getenv("STONES") ? atoi(getenv("STONES")) : 18;
  const int n = atoi(argv[1]), seed = atoi(argv[2]), D = atoi(argv[3]), T = atoi(argv[4]);
  const char mode = argc > 5 ? argv[5][0] : 'u';
  filter = !(argc > 6 && !strcmp(argv[6], "nofilter"));
  init_rotations();

  // Boards
  Random random(seed);
  vector<board_t> boards;
  if (getenv("READ")) {  // Boards from stdin, as lines "board value"
    unsigned long long b;
    int v;
    while (scanf("%llu %d", &b, &v) == 2 && int(boards.size()) < n) boards.push_back(b);
  }
  while (int(boards.size()) < n) {
    const board_t b = mode == 'g' ? random_game(random, stones) : mode == 's' ? sensible_game(random, stones) : random_board(random, stones);
    if (!high_board_t::from_board(b, false).done()) boards.push_back(b);
  }
  if (getenv("GEN")) {  // Just print the boards, with unknown values
    for (const board_t b : boards) printf("%llu 2\n", (unsigned long long)b);
    return 0;
  }

  struct result_t {
    int value;      // Exact, for the player to move
    int proven;     // +d: win proven at depth d, -d: loss proven at depth d, 0: not proven
    double prove_time, mid_time;
    int64_t nodes, win_nows;
  };
  vector<result_t> results(n);
  std::atomic<int> next(0);
  std::mutex mutex;
  auto work = [&]() {
    const auto workspace = midsolve_workspace(stones);
    for (int i; (i = next++) < n;) {
      const board_t b = boards[i];
      const side_t a = unpack(b, stones & 1), o = unpack(b, !(stones & 1));  // Player to move, other
      result_t& R = results[i];
      counts = counts_t();
      auto t0 = std::chrono::steady_clock::now();
      R.proven = 0;
      string cum;
      for (int d = 1; d <= D && !R.proven; d++) {
        if (win(a, o, d)) R.proven = d;
        else if (lose(a, o, d)) R.proven = -d;
        cum += tfm::format(" %.3g", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      }
      auto t1 = std::chrono::steady_clock::now();
      R.prove_time = std::chrono::duration<double>(t1 - t0).count();
      R.nodes = counts.nodes;
      R.win_nows = counts.win_now;
      const auto high = high_board_t::from_board(b, false);
      const auto values = midsolve(high, workspace);
      R.value = 2;
      for (const auto& [raw, v] : values)
        if (raw == high.raw()) R.value = v;
      R.mid_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
      GEODE_ASSERT(R.value != 2);
      std::lock_guard<std::mutex> lock(mutex);
      printf("board %19llu: value %2d, proven %2d, prove %8.4f s (%lld nodes, %lld win_now), midsolve %.2f s%s, cumulative times%s\n",
             (unsigned long long)b, R.value, R.proven, R.prove_time, (long long)R.nodes, (long long)R.win_nows,
             R.mid_time, (R.proven > 0 && R.value != 1) || (R.proven < 0 && R.value != -1) ? "  UNSOUND" : "", cum.c_str());
      fflush(stdout);
    }
  };
  vector<std::thread> threads;
  for (int t = 0; t < T; t++) threads.emplace_back(work);
  for (auto& th : threads) th.join();

  // Summary
  int by_value[3] = {0, 0, 0};
  vector<int> win_at(D+1), lose_at(D+1);
  vector<double> times;
  for (const auto& R : results) {
    by_value[R.value + 1]++;
    if (R.proven > 0) win_at[R.proven]++;
    if (R.proven < 0) lose_at[-R.proven]++;
    times.push_back(R.prove_time);
  }
  std::sort(times.begin(), times.end());
  printf("\n%d %s boards, filter %d: loss %d, tie %d, win %d (for the player to move)\n", n,
         mode == 'g' ? "random game" : mode == 's' ? "sensible game" : "uniform", filter, by_value[0], by_value[1], by_value[2]);
  int cw = 0, cl = 0;
  for (int d = 1; d <= D; d++) {
    cw += win_at[d], cl += lose_at[d];
    printf("  depth %d: wins proven %d/%d (%.0f%%), losses proven %d/%d (%.0f%%)\n", d, cw, by_value[2],
           100.0 * cw / std::max(1, by_value[2]), cl, by_value[0], 100.0 * cl / std::max(1, by_value[0]));
  }
  double total = 0;
  for (const double t : times) total += t;
  printf("  prove time: mean %.2g s, median %.2g s, 90%% %.2g s, max %.2g s\n", total / n, times[n/2],
         times[9*n/10], times.back());

  // For compression: entropy of the exact value with and without the prover's help
  int unproven[3] = {0, 0, 0};
  for (const auto& R : results)
    if (!R.proven) unproven[R.value + 1]++;
  const auto H = [](const int* c) {
    const double t = c[0] + c[1] + c[2];
    double h = 0;
    for (int i = 0; i < 3; i++) if (c[i]) h -= c[i] / t * std::log2(c[i] / t);
    return h;
  };
  const int nu = unproven[0] + unproven[1] + unproven[2];
  printf("  unproven %d/%d: loss %d, tie %d, win %d\n", nu, n, unproven[0], unproven[1], unproven[2]);
  printf("  value entropy: %.3f bits/board without prover, %.3f bits/board with (unproven fraction x their entropy)\n",
         H(by_value), double(nu) / n * H(unproven));
  return 0;
}
