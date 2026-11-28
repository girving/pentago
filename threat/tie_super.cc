// Scratch: tie proofs with the undo strategy, evaluated for all 256 rotation states at once.
//
// Same game and strategies as tie.cc, but positions are kept in unrotated coordinates and every
// value is a super_t: the set of rotation states (frames) rho in Z_4^4 for which it holds.  Moves are
// placements, the same for every frame; rotations only move the frame, which rmax handles.
//
// Static undo game (Maker = player to move, Breaker holds by undoing every Maker rotation), in frame
// rho with unrotated stones M, B:
//   - The Maker has won if rho(M) contains a line after at most one more rotation: W(M) = w | rmax(w),
//     w = super_wins(M).  W ignores Breaker stones, since a covered line has none.
//   - A Maker placement p is safe at rho if some Maker rotation r leaves the Breaker no immediate win
//     or tie: rmax(~BN_p), BN_p = OR over empty c != p of W(B + c).
//   - The Breaker replies anywhere; replies that miss a threat lose at once.
// Outer layer: the player not to move holds by undo now, or (with d > 0) answers every opponent
// move with a free move of its own and holds with d-1.  The player to move holds via some first
// move.  Both holding at the root frame proves a tie.
//
// usage: tie_super <cap ms> [stride offset] < boards   (lines "board value", value for the player to move)
#include "pentago/base/board.h"
#include "pentago/base/score.h"
#include "pentago/base/superscore.h"
#include "pentago/utility/random.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>
using namespace pentago;
using std::vector;
typedef std::chrono::steady_clock clock_;

static uint16_t R[2][512];
static int up;  // The rot() direction d that adds 1 to a quadrant's index in super_t

static inline side_t rot(const side_t s, const int q, const int d) {
  const int old = quadrant(s, q);
  return s ^ side_t(old ^ R[d][old]) << 16*q;
}

// Side as seen in frame rho
static side_t in_frame(side_t s, const int rho) {
  for (int q = 0; q < 4; q++)
    for (int i = 0; i < (rho >> 2*q & 3); i++) s = rot(s, q, up);
  return s;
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
  // Find the rotation direction matching super_wins, and check it on random sides
  Random random(5);
  for (up = 0; up < 2; up++) {
    bool ok = true;
    for (int t = 0; t < 2000 && ok; t++) {
      const side_t s = unpack(random_board(random, 24), t & 1);
      const super_t w = super_wins(s);
      for (int rho = 0; rho < 256 && ok; rho++) ok = w(rho) == won(in_frame(s, rho));
    }
    if (ok) return;
  }
  GEODE_ASSERT(false, "no rotation direction matches super_wins");
}

// Five-in-a-row lines and their single rotations (unrotated coordinates), for move ordering
static vector<side_t> lines;

static void init_lines() {
  const int dirs[4][2] = {{1,0},{0,1},{1,1},{1,-1}};
  auto bit = [](const int x, const int y) { return side_t(1) << (3*(x%3) + y%3 + 16*(2*(x/3) + y/3)); };
  for (const auto& dir : dirs)
    for (int x = 0; x < 6; x++)
      for (int y = 0; y < 6; y++) {
        const int ex = x + 4*dir[0], ey = y + 4*dir[1];
        if (ex < 0 || ex >= 6 || ey < 0 || ey >= 6) continue;
        side_t L = 0;
        for (int i = 0; i < 5; i++) L |= bit(x + i*dir[0], y + i*dir[1]);
        lines.push_back(L);
        for (int r = 0; r < 8; r++) lines.push_back(rot(L, r >> 1, r & 1));
      }
  std::sort(lines.begin(), lines.end());
  lines.erase(std::unique(lines.begin(), lines.end()), lines.end());
}

// Erdős–Selfridge order of the empty cells for the Maker, in the unrotated frame
static int order_cells(const side_t m, const side_t b, int* cells) {
  int weight[64] = {}, nc = 0;
  for (const side_t S : lines) {
    if (S & b) continue;
    const side_t miss = S & ~m;
    const int w = 1 << (5 - popcount(miss));
    for (side_t cs = miss; cs; cs &= cs-1) weight[__builtin_ctzll(cs)] += w;
  }
  for (side_t cs = side_mask & ~(m|b); cs; cs &= cs-1) cells[nc++] = __builtin_ctzll(cs);
  for (int i = 1; i < nc; i++) {
    const int c = cells[i], wc = weight[c];
    int j = i;
    for (; j > 0 && weight[cells[j-1]] < wc; j--) cells[j] = cells[j-1];
    cells[j] = c;
  }
  return nc;
}

static inline super_t W(const side_t s) {
  const super_t w = super_wins(s);
  return w | rmax(w);
}

// Search state for one board
static clock_::time_point deadline;
static bool timeout;
static int64_t nodes;
static uint32_t stamp = 0;

// Static memo: known frames and Maker wins among them
struct sentry_t { side_t m, b; uint32_t stamp; super_t known, wins; };
static int sbits;
static vector<sentry_t> stable;

static inline sentry_t& sslot(const side_t m, const side_t b) {
  const uint64_t h = (m * 0x9e3779b97f4a7c15ull) ^ (b * 0xc2b2ae3d27d4eb4full);
  return stable[h >> (64 - sbits)];
}

// Frames among `important` where the Maker (stones m, to move, k placements left) beats undo
static super_t smaker(const side_t m, const side_t b, const int k, super_t important) {
  if (k <= 0 || !important) return super_t(0);
  const super_t asked = important;
  sentry_t& e = sslot(m, b);
  super_t known(0), wins(0);
  if (e.stamp == stamp && e.m == m && e.b == b) {
    if (!(important & ~e.known)) return e.wins & important;
    known = e.known, wins = e.wins;
    important &= ~known;  // Compute only the rest; `asked` keeps the frames requested
  }
  if (!(++nodes & 255) && clock_::now() > deadline) timeout = true;
  if (timeout) return super_t(0);

  int cells[36];
  const int nc = order_cells(m, b, cells);
  // Maker already won, or one placement away
  super_t result = W(m);
  for (int i = 0; i < nc; i++) result |= W(m | side_t(1) << cells[i]);
  result &= important;
  super_t todo = important & ~result;
  if (todo && k > 1) {
    // Breaker's immediate chances, excluding each cell in turn
    super_t WB[36], pre[37], suf[37];
    for (int i = 0; i < nc; i++) WB[i] = W(b | side_t(1) << cells[i]);
    pre[0] = suf[nc] = super_t(0);
    for (int i = 0; i < nc; i++) pre[i+1] = pre[i] | WB[i];
    for (int i = nc - 1; i >= 0; i--) suf[i] = suf[i+1] | WB[i];
    for (int pi = 0; pi < nc && todo && !timeout; pi++) {
      const super_t cand = todo & rmax(~(pre[pi] | suf[pi+1]));
      if (!cand) continue;
      const side_t m2 = m | side_t(1) << cells[pi];
      // Threat cells after p, per frame: one = some threat, two = at least two
      super_t T[36], one(0), two(0);
      for (int i = 0; i < nc; i++) {
        if (i == pi) { T[i] = super_t(0); continue; }
        T[i] = W(m2 | side_t(1) << cells[i]);
        two |= one & T[i];
        one |= T[i];
      }
      super_t won_p = cand & two;  // Double threats win
      if (k > 2) {
        super_t rest = cand & ~two;
        for (int ci = 0; ci < nc && rest && !timeout; ci++) {
          if (ci == pi) continue;
          // Where the single threat is elsewhere, this reply loses at once
          const super_t missed = one & ~T[ci];
          const super_t need = rest & ~missed;
          rest = (rest & missed) | (need ? smaker(m2, b | side_t(1) << cells[ci], k - 1, need) : super_t(0));
        }
        won_p |= rest;
      }
      result |= won_p;
      todo &= ~won_p;
    }
  }
  if (!timeout) {
    e.m = m, e.b = b, e.stamp = stamp;
    e.known = known | important;
    e.wins = wins | result;
  }
  return result | (wins & asked);
}

static int remaining(const side_t m, const side_t b) { return (36 - popcount(m|b) + 1) / 2; }

// Outer memo: frames known for (x, y, depth, kind) and the subset that hold
struct okey_t {
  side_t x, y; int d;
  bool operator==(const okey_t& k) const { return x == k.x && y == k.y && d == k.d; }
};
struct ohash_t { size_t operator()(const okey_t& k) const {
  return k.x * 0x9e3779b97f4a7c15ull ^ k.y * 0xc2b2ae3d27d4eb4full ^ size_t(k.d) * 0x165667b19e3779f9ull; } };
static std::unordered_map<okey_t,superinfo_t,ohash_t> omemo;

static super_t mover(const side_t a, const side_t o, const int d, super_t important);

// Frames among `important` where the player not to move (stones b) holds against m (to move)
static super_t other(const side_t m, const side_t b, const int d, super_t important) {
  if (!important) return super_t(0);
  const super_t asked = important;
  const okey_t key{m, b, 2*d+1};
  superinfo_t* memo = nullptr;
  super_t known(0), holds(0);
  if (const auto it = omemo.find(key); it != omemo.end()) {
    memo = &it->second;
    if (!(important & ~memo->known)) return memo->wins & important;
    known = memo->known, holds = memo->wins;
    important &= ~known;  // Compute only the rest; `asked` keeps the frames requested
  }
  const super_t U = important & ~smaker(m, b, remaining(m, b), important);
  super_t result = U;
  super_t ok = important & ~U;
  if (d > 0 && ok) {
    const super_t sb = super_wins(b);
    for (side_t ps = side_mask & ~(m|b); ps && ok && !timeout; ps &= ps-1) {
      const side_t mp = m | (ps & -ps);
      const super_t swp = super_wins(mp);
      ok &= ~swp;  // A placement win before rotating
      if (!ok) break;
      // After the Maker's rotation into frame s: fine if b has five there, lost if only m does
      const super_t need = rmax(ok) & ~sb & ~swp;
      const super_t child = sb | (need ? mover(b, mp, d - 1, need) : super_t(0));
      ok &= ~rmax(~child);
    }
    if (!timeout) result |= ok;
  }
  if (timeout) return super_t(0);
  superinfo_t& entry = memo ? *memo : omemo[key];
  entry.known = known | important;
  entry.wins = holds | result;
  return result | (holds & asked);
}

// Frames among `important` where the player to move (stones a) holds against o
static super_t mover(const side_t a, const side_t o, const int d, super_t important) {
  if (!important) return super_t(0);
  const super_t asked = important;
  const okey_t key{a, o, 2*d};
  superinfo_t* memo = nullptr;
  super_t known(0), holds(0);
  if (const auto it = omemo.find(key); it != omemo.end()) {
    memo = &it->second;
    if (!(important & ~memo->known)) return memo->wins & important;
    known = memo->known, holds = memo->wins;
    important &= ~known;  // Compute only the rest; `asked` keeps the frames requested
  }
  const super_t so = super_wins(o);
  super_t result(0);
  // Iterative deepening inside: settle as many frames as possible with shallow replies first
  for (int dd = 0; dd <= d && (important & ~result) && !timeout; dd++)
    for (side_t ps = side_mask & ~(a|o); ps && (important & ~result) && !timeout; ps &= ps-1) {
      const side_t ap = a | (ps & -ps);
      const super_t sap = super_wins(ap);
      result |= important & sap;  // Placement win
      const super_t need = rmax(important & ~result) & ~sap & ~so;
      const super_t g = sap | (need ? other(o, ap, dd, need) : super_t(0));
      result |= important & rmax(g);
    }
  if (timeout) return super_t(0);
  superinfo_t& entry = memo ? *memo : omemo[key];
  entry.known = known | important;
  entry.wins = holds | result;
  return result | (holds & asked);
}

int main(int argc, char** argv) {
  const double cap = atof(argv[1]) / 1000;
  const int stride = argc > 3 ? atoi(argv[2]) : 1, offset = argc > 3 ? atoi(argv[3]) : 0;
  init();
  init_lines();
  sbits = getenv("SBITS") ? atoi(getenv("SBITS")) : 18;
  stable.resize(size_t(1) << sbits);
  const int max_depth = getenv("DEPTH") ? atoi(getenv("DEPTH")) : 3;
  unsigned long long bd;
  int v;
  for (int i = 0; scanf("%llu %d", &bd, &v) == 2; i++) {
    if (i % stride != offset) continue;
    const int t = popcount(unpack(board_t(bd), 0) | unpack(board_t(bd), 1)) & 1;
    const side_t a = unpack(board_t(bd), t), o = unpack(board_t(bd), !t);  // Player to move, other
    const auto t0 = clock_::now();
    deadline = t0 + std::chrono::duration_cast<clock_::duration>(std::chrono::duration<double>(cap));
    timeout = false, nodes = 0;
    stamp++;
    omemo.clear();
    const super_t root = super_t::singleton(0);
    int mv = -1, ot = -1;
    for (int d = 0; d <= max_depth && !timeout && (mv < 0 || ot < 0); d++) {
      if (mv < 0 && mover(a, o, d, root)(0)) mv = d;
      if (timeout) break;
      if ((mv >= 0 || getenv("ALL")) && ot < 0 && other(a, o, d, root)(0)) ot = d;
    }
    const double time = std::chrono::duration<double>(clock_::now() - t0).count();
    const bool bad = (mv >= 0 && v == -1) || (ot >= 0 && v == 1);
    printf("board %19llu value %2d mover %2d other %2d timeout %d time %.4g nodes %lld%s\n", bd, v, mv, ot,
           timeout, time, (long long)nodes, bad ? " UNSOUND" : "");
    fflush(stdout);
  }
  return 0;
}
