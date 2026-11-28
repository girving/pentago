// Scratch: prove ties with the undo-rotation strategy.
//
// If player X always places a stone and then undoes the opponent's previous rotation, then in a fixed
// frame the quadrants never move: the opponent places a stone and may win by a single quadrant
// rotation, and X can place on any empty cell.  So X does not lose if X wins the static Maker-Breaker
// game in which the opponent (Maker) tries to occupy any "rotated line": a five-in-a-row line pulled
// back through one of the 8 quadrant rotations or none.  Both sides not losing means a tie.
//
// The black-to-move side first gets a free move (any placement and rotation) that sets the frame.
//
// usage: breaker <node cap> [stride offset] < boards   (lines "board value", value for the player to move)
#include "pentago/base/board.h"
#include "pentago/base/score.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>
using namespace pentago;
using std::vector;

static uint16_t R[2][512];
static vector<side_t> sets;  // Rotated lines

static inline side_t rot(const side_t s, const int q, const int d) {
  const int old = quadrant(s, q);
  return s ^ side_t(old ^ R[d][old]) << 16*q;
}

static side_t bit(const int x, const int y) {
  return side_t(1) << (3*(x%3) + y%3 + 16*(2*(x/3) + y/3));
}

static void init() {
  for (const int d : {0, 1})
    for (int old = 0; old < 512; old++) {
      int quad = 0;
      for (int i = 0; i < 9; i++)
        if (old >> i & 1)
          quad |= 1 << (4 - (2*d-1)*(3*(i%3) - i/3 - 2));
      R[d][old] = quad;
    }
  vector<side_t> lines;
  const int dirs[4][2] = {{1,0},{0,1},{1,1},{1,-1}};
  for (const auto& dir : dirs)
    for (int x = 0; x < 6; x++)
      for (int y = 0; y < 6; y++) {
        const int ex = x + 4*dir[0], ey = y + 4*dir[1];
        if (ex < 0 || ex >= 6 || ey < 0 || ey >= 6) continue;
        side_t L = 0;
        for (int i = 0; i < 5; i++) L |= bit(x + i*dir[0], y + i*dir[1]);
        lines.push_back(L);
      }
  GEODE_ASSERT(lines.size() == 32);
  for (const side_t L : lines) {
    GEODE_ASSERT(won(L));
    sets.push_back(L);
    for (int r = 0; r < 8; r++) sets.push_back(rot(L, r >> 1, r & 1));
  }
  std::sort(sets.begin(), sets.end());
  sets.erase(std::unique(sets.begin(), sets.end()), sets.end());
}

static bool counter = false;  // Model the Breaker's own threats and the Maker's forced rotation

// Does a (to move) have an immediate win, by placement alone or placement and rotation without b
// also winning?
static bool win_now(const side_t a, const side_t b) {
  for (side_t m = side_mask & ~(a|b); m; m &= m-1) {
    const side_t ap = a | (m & -m);
    if (won(ap)) return true;
    for (int r = 0; r < 8; r++)
      if (won(rot(ap, r >> 1, r & 1)) && !won(rot(b, r >> 1, r & 1))) return true;
  }
  return false;
}

struct key_hash { size_t operator()(const std::pair<side_t,side_t>& k) const {
  return k.first * 0x9e3779b97f4a7c15ull ^ (k.second + 0x632be59bd9b4e019ull) * 0xc2b2ae3d27d4eb4full; } };

struct solver_t {
  std::unordered_map<std::pair<side_t,side_t>,bool,key_hash> memo;
  int64_t nodes = 0, cap;
  bool overflow = false;

  // Like maker below, but the Maker must rotate (and so may not pick a rotation that hands the Breaker
  // an immediate win), and the Breaker wins if it completes a line in the fixed frame.  The Breaker
  // replies only where it stops the Maker's next immediate win.
  bool maker2(const side_t m, const side_t b, const int k) {
    if (k <= 0) return false;
    const auto key = std::make_pair(m, b);
    if (const auto it = memo.find(key); it != memo.end()) return it->second;
    if (++nodes > cap) { overflow = true; return false; }
    bool result = false;
    for (side_t ps = side_mask & ~(m|b); ps && !result && !overflow; ps &= ps-1) {
      const side_t m2 = m | (ps & -ps);
      if (won(m2)) { result = true; break; }
      bool safe = false;
      for (int r = 0; r < 8 && !result; r++) {
        const side_t mr = rot(m2, r >> 1, r & 1), br = rot(b, r >> 1, r & 1);
        const bool wm = won(mr), wb = won(br);
        if (wm && !wb) result = true;
        else if (!wm && !wb && !safe && !win_now(br, mr)) safe = true;
      }
      if (result || !safe || k == 1) continue;  // With no placements left, only immediate wins count
      // Breaker replies in the fixed frame
      bool all = true, any = false;
      for (side_t cs = side_mask & ~(m2|b); cs && all && !overflow; cs &= cs-1) {
        const side_t b2 = b | (cs & -cs);
        if (won(b2)) { all = false; any = true; break; }  // Breaker wins
        if (win_now(m2, b2)) continue;  // Doesn't stop the Maker
        any = true;
        all = maker2(m2, b2, k - 1);
      }
      result = !overflow && (!any || all);
    }
    if (!overflow) memo[key] = result;
    return result;
  }

  // Can Maker (stones m, to move, k placements left) occupy a set avoiding Breaker's stones b?
  bool maker(const side_t m, const side_t b, const int k, const vector<side_t>& live0) {
    if (k <= 0) return false;
    // Prune dead sets
    vector<side_t> live;
    side_t cells = 0;
    for (const side_t S : live0)
      if (!(S & b) && popcount(S & ~m) <= k) {
        if (popcount(S & ~m) <= 1) return true;  // Maker owns the set but for at most one cell
        live.push_back(S);
        cells |= S & ~m;
      }
    if (live.empty()) return false;
    const auto key = std::make_pair(m, b);
    if (const auto it = memo.find(key); it != memo.end()) return it->second;
    if (++nodes > cap) { overflow = true; return false; }
    bool result = false;
    for (side_t cs = cells; cs && !result && !overflow; cs &= cs-1) {
      const side_t m2 = m | (cs & -cs);
      // Breaker's reply
      side_t threats = 0, cells2 = 0;
      for (const side_t S : live)
        if (!(S & b)) {
          const side_t e = S & ~m2;
          if (popcount(e) == 1) threats |= e;
          cells2 |= e;
        }
      if (k >= 2 && popcount(threats) >= 2) { result = true; break; }
      const side_t replies = threats ? threats : cells2;
      bool all = true;
      for (side_t rs = replies; rs && all && !overflow; rs &= rs-1)
        all = maker(m2, b | (rs & -rs), k - 1, live);
      result = all && !overflow;
    }
    if (!overflow) memo[key] = result;
    return result;
  }
};

// Does the player not to move (Breaker, stones b) avoid losing against the player to move (stones m)?
static int breaker_holds(const side_t m, const side_t b, const int64_t cap, int64_t& nodes) {
  solver_t S;
  S.cap = cap;
  const int k = (36 - popcount(m|b) + 1) / 2;  // Maker's remaining placements
  const bool lose = counter ? S.maker2(m, b, k) : S.maker(m, b, k, sets);
  nodes += S.nodes;
  return S.overflow ? -1 : !lose;
}

// Does the player to move (stones a) avoid losing, via a first move and then the undo strategy?
static int mover_holds(const side_t a, const side_t o, const int64_t cap, int64_t& nodes) {
  bool overflow = false;
  for (side_t ms = side_mask & ~(a|o); ms; ms &= ms-1) {
    const side_t ap = a | (ms & -ms);
    if (won(ap)) return 1;
    for (int r = 0; r < 8; r++) {
      const side_t a2 = rot(ap, r >> 1, r & 1), o2 = rot(o, r >> 1, r & 1);
      if (won(a2)) return 1;  // Win or tie
      if (won(o2)) continue;
      const int h = breaker_holds(o2, a2, cap, nodes);
      if (getenv("DEBUG2")) {
        const bool save = counter;
        counter = !counter;
        int64_t n = 0;
        const int h2 = breaker_holds(o2, a2, cap, n);
        counter = save;
        if (h != h2) printf("first move cell %d rot %d: counter %d holds %d, other model %d\n", __builtin_ctzll(ms), r, counter, h, h2);
        if (h != h2) {
          for (int y = 5; y >= 0; y--) {
            for (int x = 0; x < 6; x++) printf("%c ", o2 & bit(x, y) ? 'M' : a2 & bit(x, y) ? 'B' : '.');
            printf("\n");
          }
          solver_t S; S.cap = cap;
          const int k = (36 - popcount(o2|a2) + 1) / 2;
          for (side_t ps = side_mask & ~(o2|a2); ps; ps &= ps-1) {
            const side_t m2 = o2 | (ps & -ps);
            int nsafe = 0, win = 0;
            for (int r2 = 0; r2 < 8; r2++) {
              const side_t mr = rot(m2, r2 >> 1, r2 & 1), br = rot(a2, r2 >> 1, r2 & 1);
              if (won(mr) && !won(br)) win = 1;
              else if (!won(mr) && !won(br) && !win_now(br, mr)) nsafe++;
            }
            printf("maker cell %d: won %d rotwin %d safe rotations %d:", __builtin_ctzll(ps), won(m2), win, nsafe);
            for (side_t cs = side_mask & ~(m2|a2); cs; cs &= cs-1) {
              const side_t b2 = a2 | (cs & -cs);
              if (won(b2)) printf(" %d=Bwin", __builtin_ctzll(cs));
              else if (!win_now(m2, b2)) printf(" %d=%d", __builtin_ctzll(cs), (int)S.maker2(m2, b2, k - 1));
            }
            printf("\n");
          }
        }
      }
      if (h == 1) return 1;
      if (h < 0) overflow = true;
    }
  }
  return overflow ? -1 : 0;
}

// Static certificates that the Breaker (stones b, not to move) wins the plain fixed-frame game against
// the Maker (stones m, to move, k placements left).  Both see only rotated lines the Maker can still
// fill: no Breaker stone, at most k empty cells.  They return false if any such line has at most one
// empty cell, since the Maker then wins at once.

// Erdős–Selfridge: if the sum of 2^-(empty cells) over the Maker's lines is below 1/2 with the Maker
// to move, the Breaker wins by always taking the cell that lowers the sum most.
static bool es_holds(const side_t m, const side_t b, const int k) {
  double sum = 0;
  for (const side_t S : sets) {
    if (S & b) continue;
    const int e = popcount(S & ~m);
    if (e > k) continue;
    if (e <= 1) return false;
    sum += ldexp(1.0, -e);
  }
  return sum < 0.5;
}

// Pairing: disjoint pairs of empty cells such that every Maker line contains a whole pair.  The
// Breaker answers the Maker's move with the other cell of its pair.
static bool cover(const vector<side_t>& lines, const vector<side_t>& pairs, const side_t used, int64_t& budget) {
  if (--budget < 0) return false;
  // Pick the uncovered line with the fewest unused cells
  int best = -1, best_n = 99;
  for (int i = 0; i < int(lines.size()); i++) {
    bool covered = false;
    for (const side_t P : pairs)
      if (!(P & ~lines[i])) { covered = true; break; }
    if (covered) continue;
    const int n = popcount(lines[i] & ~used);
    if (n < best_n) best = i, best_n = n;
  }
  if (best < 0) return true;
  if (best_n < 2) return false;
  const side_t avail = lines[best] & ~used;
  vector<side_t> next = pairs;
  next.push_back(0);
  for (side_t c1 = avail; c1; c1 &= c1-1)
    for (side_t c2 = c1 & (c1-1); c2; c2 &= c2-1) {
      next.back() = (c1 & -c1) | (c2 & -c2);
      if (cover(lines, next, used | next.back(), budget)) return true;
    }
  return false;
}

static bool pairing_holds(const side_t m, const side_t b, const int k) {
  vector<side_t> lines;
  for (const side_t S : sets) {
    if (S & b) continue;
    const side_t e = S & ~m;
    if (popcount(e) > k) continue;
    if (popcount(e) <= 1) return false;
    lines.push_back(e);
  }
  std::sort(lines.begin(), lines.end());
  lines.erase(std::unique(lines.begin(), lines.end()), lines.end());
  int64_t budget = 100000;
  return cover(lines, {}, 0, budget);
}

// Certificates for the player to move: some first move after which a certificate holds
template<class F> static bool mover_cert(const side_t a, const side_t o, F cert) {
  for (side_t ms = side_mask & ~(a|o); ms; ms &= ms-1) {
    const side_t ap = a | (ms & -ms);
    if (won(ap)) return true;
    for (int r = 0; r < 8; r++) {
      const side_t a2 = rot(ap, r >> 1, r & 1), o2 = rot(o, r >> 1, r & 1);
      if (won(a2)) return true;
      if (won(o2)) continue;
      if (cert(o2, a2, (36 - popcount(o2|a2) + 1) / 2)) return true;
    }
  }
  return false;
}

int main(int argc, char** argv) {
  const int64_t cap = atoll(argv[1]);
  const int stride = argc > 3 ? atoi(argv[2]) : 1, offset = argc > 3 ? atoi(argv[3]) : 0;
  init();
  counter = getenv("COUNTER") != nullptr;
  printf("%zu rotated lines\n", sets.size());
  unsigned long long b;
  int v;
  for (int i = 0; scanf("%llu %d", &b, &v) == 2; i++) {
    if (i % stride != offset) continue;
    const int t = popcount(unpack(board_t(b), 0) | unpack(board_t(b), 1)) & 1;
    const side_t a = unpack(board_t(b), t), o = unpack(board_t(b), !t);  // Player to move, other
    if (getenv("DEBUG")) {
      int one = 0;
      for (const side_t S : sets) if (!(S & o) && popcount(S & ~a) == 1) one++;
      for (side_t ms = side_mask & ~(a|o); ms; ms &= ms-1) {
        const side_t ap = a | (ms & -ms);
        for (int r = 0; r < 8; r++) {
          const side_t ar = rot(ap, r >> 1, r & 1);
          if (won(ar) && !won(rot(o, r >> 1, r & 1))) {
            printf("win: cell %d rotation %d\n", __builtin_ctzll(ms), r);
            for (const side_t S : sets) if (!(S & ~ap) && !(S & o)) printf("  set %llx covered\n", (unsigned long long)S);
            for (const side_t S : sets) if ((rot(S, r >> 1, r & 1) & ~ar) == 0) printf("  rotated set %llx inside\n", (unsigned long long)S);
          }
        }
      }
      printf("win_now %d, sets with one empty %d, empty %d\n", win_now(a, o), one, popcount(side_mask & ~(a|o)));
    }
    if (getenv("CERT")) {
      const int k = (36 - popcount(a|o) + 1) / 2;
      const auto c0 = std::chrono::steady_clock::now();
      const bool oe = es_holds(a, o, k), me = mover_cert(a, o, es_holds);
      const auto c1 = std::chrono::steady_clock::now();
      const bool op = pairing_holds(a, o, k), mp = mover_cert(a, o, pairing_holds);
      const auto c2 = std::chrono::steady_clock::now();
      printf("cert %19llu value %2d es mover %d other %d pairing mover %d other %d time es %.3g pairing %.3g\n", b, v,
             me, oe, mp, op, std::chrono::duration<double>(c1 - c0).count(), std::chrono::duration<double>(c2 - c1).count());
      continue;
    }
    const auto t0 = std::chrono::steady_clock::now();
    int64_t n0 = 0, n1 = 0;
    const int other = breaker_holds(a, o, cap, n1);  // White avoids losing
    const auto t1 = std::chrono::steady_clock::now();
    const int mover = mover_holds(a, o, cap, n0);  // Black avoids losing
    const auto t2 = std::chrono::steady_clock::now();
    const bool bad = (mover == 1 && v == -1) || (other == 1 && v == 1);
    printf("board %19llu value %2d mover_holds %2d other_holds %2d time %.4g %.4g nodes %lld %lld%s\n", b, v,
           mover, other, std::chrono::duration<double>(t2 - t1).count(),
           std::chrono::duration<double>(t1 - t0).count(), (long long)n0, (long long)n1, bad ? " UNSOUND" : "");
    fflush(stdout);
  }
  return 0;
}
