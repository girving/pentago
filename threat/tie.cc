// Scratch: prove ties with undo-rotation strategies, fast, under a per-board time cap.
//
// A player X not to move follows the undo strategy: place a stone, then undo the opponent's last
// rotation.  In a fixed frame F the quadrants then never move, and X (the Breaker) does not lose if
// it wins this static game against the opponent (the Maker), with the Maker to move:
//   - The Maker places a stone p in F and must rotate some quadrant r.  The Maker wins if M + p
//     contains a rotated line (a line pulled back through one of the 8 rotations, or none); ties
//     with the Breaker are counted as Maker wins, which only weakens the Breaker.
//   - The Maker may not pick a rotation r after which the Breaker immediately wins or ties: on the
//     board r(F) the Breaker places one stone and rotates, so this happens if B covers all but at
//     most one cell of some set r^-1(X), X a rotated line, that has no Maker stone.  If every
//     rotation is unsafe, p is a losing placement for the Maker.
//   - The Breaker places any empty cell c of F (on r(F) it places r(c), then undoes r).
// The player to move gets one free move (any placement and rotation) that sets the frame.  The
// player not to move can also get one: for every move of the opponent it answers with a free move,
// and then follows the undo strategy (the "hybrid").  Both players not losing proves a tie.
//
// usage: tie <cap ms> [stride offset] < boards   (lines "board value", value for the player to move)
#include "pentago/base/board.h"
#include "pentago/base/score.h"
#include <algorithm>
#include <arm_neon.h>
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
static vector<side_t> msets;     // Rotated lines: Maker wins if it covers one
static vector<side_t> bsets[8];  // Breaker wins or ties at once after the Maker's rotation r if it nearly covers one

// Sets still alive, passed down the search: Maker lines without Breaker stones, and Breaker sets
// (tagged by Maker rotation) without Maker stones.  Sets never come back to life.
struct bset_t { side_t T; int r; };
static vector<side_t> all_msets;
static vector<bset_t> all_bsets;

static inline side_t rot(const side_t s, const int q, const int d) {
  const int old = quadrant(s, q);
  return s ^ side_t(old ^ R[d][old]) << 16*q;
}

static side_t bit(const int x, const int y) {
  return side_t(1) << (3*(x%3) + y%3 + 16*(2*(x/3) + y/3));
}

static void dedup(vector<side_t>& v) {
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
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
  const int dirs[4][2] = {{1,0},{0,1},{1,1},{1,-1}};
  for (const auto& dir : dirs)
    for (int x = 0; x < 6; x++)
      for (int y = 0; y < 6; y++) {
        const int ex = x + 4*dir[0], ey = y + 4*dir[1];
        if (ex < 0 || ex >= 6 || ey < 0 || ey >= 6) continue;
        side_t L = 0;
        for (int i = 0; i < 5; i++) L |= bit(x + i*dir[0], y + i*dir[1]);
        GEODE_ASSERT(won(L));
        msets.push_back(L);
        for (int r = 0; r < 8; r++) msets.push_back(rot(L, r >> 1, r & 1));
      }
  dedup(msets);
  for (int r = 0; r < 8; r++) {
    for (const side_t X : msets) bsets[r].push_back(rot(X, r >> 1, !(r & 1)));  // r^-1(X)
    dedup(bsets[r]);
    for (const side_t T : bsets[r]) all_bsets.push_back({T, r});
  }
  all_msets = msets;
  GEODE_ASSERT(msets.size() <= 256 && all_bsets.size() <= 8*160);
}

// Search state shared by all solves on one board
static clock_::time_point deadline;
static bool timeout;
static int64_t edges, memo_hits, placements, nodes, solves, solve_nodes_hist[8], other_calls, mover_calls;

struct entry_t { side_t m, b; uint32_t stamp; bool result; };
static const int table_bits = getenv("TBITS") ? atoi(getenv("TBITS")) : getenv("SLOW") || getenv("MODE") ? 22 : 10;
static vector<entry_t> table(1 << table_bits);
static uint32_t stamp = 0;

static inline entry_t& slot(const side_t m, const side_t b) {
  const uint64_t h = (m * 0x9e3779b97f4a7c15ull) ^ (b * 0xc2b2ae3d27d4eb4full);
  return table[h >> (64 - table_bits)];
}

__attribute__((noinline)) static int filter_bsets(const side_t m, const side_t b, const int k, const bset_t* blive0,
                                                  const int nb0, bset_t* blive, bool* any, side_t* inter) {
  int nb = 0;
  for (int i = 0; i < nb0; i++) {
    const bset_t& T = blive0[i];
    if (T.T & m) continue;
    const side_t miss = T.T & ~b;
    if (!(miss & (miss - 1))) any[T.r] = true, inter[T.r] &= T.T;
    if (k >= 4 || popcount(miss) <= k + 1) blive[nb++] = T;
  }
  return nb;
}

__attribute__((noinline)) static int order_replies(const side_t m2, const side_t replies, const side_t* mlive,
                                                   const int nm, int* cells) {
  int weight[64] = {};
  for (int i = 0; i < nm; i++) {
    const side_t miss = mlive[i] & ~m2;
    const int w = 1 << (8 - popcount(miss));
    for (side_t cs = miss; cs; cs &= cs-1) weight[__builtin_ctzll(cs)] += w;
  }
  int nc = 0;
  for (side_t cs = replies; cs; cs &= cs-1) cells[nc++] = __builtin_ctzll(cs);
  std::sort(cells, cells + nc, [&](const int x, const int y) { return weight[x] > weight[y]; });
  return nc;
}

// Can the Maker (stones m, to move, k placements left) beat the undo strategy of the Breaker (stones b)?
static bool maker(const side_t m, const side_t b, const int k, const side_t* mlive0, const int nm0,
                  const bset_t* blive0, const int nb0) {
  if (k <= 0) return false;
  entry_t& e = slot(m, b);
  if (e.stamp == stamp && e.m == m && e.b == b) return e.result;
  side_t win1 = 0, threat_cells = 0;
  side_t mlive[256], two[256];
  int nm = 0, ntwo = 0;
  for (int i = 0; i < nm0; i++) {
    const side_t S = mlive0[i];
    if (S & b) continue;
    // Count missing cells by clearing low bits: lines have 5 cells, so the "at most k" test needs a
    // popcount only when k < 5
    const side_t miss = S & ~m, miss1 = miss & (miss - 1);
    if (!miss1) {
      if (!miss) { e = entry_t{m, b, stamp, true}; return true; }
      win1 |= miss;
    } else if (k >= 5 || popcount(miss) <= k) {
      mlive[nm++] = S;
      if (!(miss1 & (miss1 - 1))) two[ntwo++] = miss, threat_cells |= miss;
    }
  }
  if (win1 || k == 1) { e = entry_t{m, b, stamp, bool(win1)}; return bool(win1); }
  if (!(++nodes & 1023) && clock_::now() > deadline) timeout = true;
  if (timeout) return false;

  // Breaker's immediate chances after each Maker rotation: placement p kills them all only if it
  // lies in every one.  Breaker sets needing more stones than the Breaker has left are dropped.
  side_t inter[8];
  bool any[8] = {};
  for (int r = 0; r < 8; r++) inter[r] = ~side_t(0);
  bset_t blive[8*160];
  const int nb = filter_bsets(m, b, k, blive0, nb0, blive, any, inter);
  const side_t empty = side_mask & ~(m|b);
  bool result = false;
  // Placements that make threats first
  for (const side_t order : {empty & threat_cells, empty & ~threat_cells}) {
    for (side_t ps = order; ps && !result && !timeout; ps &= ps-1) {
      const side_t p = ps & -ps;
      bool safe = false;
      for (int r = 0; r < 8 && !safe; r++) safe = !any[r] || (p & inter[r]);
      if (!safe) continue;
      side_t threats = 0;
      for (int i = 0; i < ntwo; i++)
        if (two[i] & p) {
          if (threats & ~(two[i] & ~p)) { threats |= two[i] & ~p; break; }
          threats |= two[i] & ~p;
        }
      if (popcount(threats) >= 2) { result = true; break; }
      const side_t m2 = m | p;
      bool all = true;
      if (threats) {
        for (side_t cs = threats; cs && all && !timeout; cs &= cs-1)
          all = maker(m2, b | (cs & -cs), k - 1, mlive, nm, blive, nb);
      } else {
        // Breaker replies in Erdős–Selfridge greedy order: cells carrying the most Maker potential
        int cells[36];
        const int nc = order_replies(m2, empty & ~p, mlive, nm, cells);
        for (int i = 0; i < nc && all && !timeout; i++)
          all = maker(m2, b | side_t(1) << cells[i], k - 1, mlive, nm, blive, nb);
      }
      result = all && !timeout;
    }
    if (result) break;
  }
  if (!timeout) e = entry_t{m, b, stamp, result};
  return result;
}

static bool maker(const side_t m, const side_t b, const int k) {
  return maker(m, b, k, all_msets.data(), int(all_msets.size()), all_bsets.data(), int(all_bsets.size()));
}

// Fast node evaluation (FAST, the default): one byte per line per variant counts each side's stones
// in each of the 160 (padded) rotated lines, for the board as it stands (variant 0) and for the board
// after each of the 8 single-quadrant rotations (variants 1-8).  Counts are linear in stones, so
// placing a stone adds a fixed per-cell membership vector to each variant: ten NEON adds per variant.
static const int nlv = 10;  // 16-lane vectors per variant
static uint8x16_t memb[64][nlv];  // Line membership of each cell
static int cellmap[9][64];        // Where a cell lands in each variant
static side_t line_cells[160];    // Cells of each rotated line, in its own variant's coordinates
static side_t tcells[9][160];     // Cells of line i of variant v, pulled back to the frame
static uint8x16_t cnt[2][9][nlv]; // Counts for the Maker (0) and the Breaker (1)

static void init_fast() {
  GEODE_ASSERT(msets.size() <= 160);
  uint8_t mb[64][160] = {};
  for (int i = 0; i < int(msets.size()); i++) {
    line_cells[i] = msets[i];
    for (side_t cs = msets[i]; cs; cs &= cs-1) mb[__builtin_ctzll(cs)][i] = 1;
  }
  for (int c = 0; c < 64; c++)
    for (int j = 0; j < nlv; j++) memb[c][j] = vld1q_u8(mb[c] + 16*j);
  for (int c = 0; c < 64; c++) {
    cellmap[0][c] = c;
    for (int r = 0; r < 8; r++) {
      const side_t x = rot(side_t(1) << c, r >> 1, r & 1);
      cellmap[1+r][c] = x ? __builtin_ctzll(x) : c;
    }
  }
  for (int i = 0; i < 160; i++) {
    tcells[0][i] = line_cells[i];
    for (int r = 0; r < 8; r++) tcells[1+r][i] = rot(line_cells[i], r >> 1, !(r & 1));
  }
}

__attribute__((noinline)) static void apply(const int who, const int c, const bool add) {
  for (int v = 0; v < 9; v++) {
    const uint8x16_t* d = memb[cellmap[v][c]];
    uint8x16_t* x = cnt[who][v];
    if (add) for (int j = 0; j < nlv; j++) x[j] = vaddq_u8(x[j], d[j]);
    else     for (int j = 0; j < nlv; j++) x[j] = vsubq_u8(x[j], d[j]);
  }
}

// Line counts contributed by each quadrant's contents
static uint8x16_t qtab[4][512][nlv];

static void init_qtab() {
  for (int q = 0; q < 4; q++)
    for (int x = 0; x < 512; x++)
      for (int j = 0; j < nlv; j++) {
        uint8x16_t t = vdupq_n_u8(0);
        for (int i = 0; i < 9; i++)
          if (x >> i & 1) t = vaddq_u8(t, memb[16*q + i][j]);
        qtab[q][x][j] = t;
      }
}

// Counts from scratch: sum the quadrants, then each rotation variant swaps one quadrant's share
static void init_side(const int who, const side_t s) {
  uint8x16_t* base = cnt[who][0];
  int x[4];
  for (int q = 0; q < 4; q++) x[q] = quadrant(s, q);
  for (int j = 0; j < nlv; j++)
    base[j] = vaddq_u8(vaddq_u8(qtab[0][x[0]][j], qtab[1][x[1]][j]), vaddq_u8(qtab[2][x[2]][j], qtab[3][x[3]][j]));
  for (int r = 0; r < 8; r++) {
    const int q = r >> 1, y = R[r & 1][x[q]];
    uint8x16_t* v = cnt[who][1+r];
    for (int j = 0; j < nlv; j++) v[j] = vaddq_u8(vsubq_u8(base[j], qtab[q][x[q]][j]), qtab[q][y][j]);
  }
}

static void init_counts(const side_t m, const side_t b) {
  init_side(0, m);
  init_side(1, b);
}

// 4 bits per lane mask of a 0x00/0xff vector
static inline uint64_t nibbles(const uint8x16_t v) {
  return vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(v), 4)), 0);
}

// Breaker's immediate chances after each Maker rotation r: lines of variant r with no Maker stone
// and at least four Breaker stones
__attribute__((noinline)) static void breaker_chances(side_t* inter, bool* any) {
  const uint8x16_t four = vdupq_n_u8(4);
  for (int r = 0; r < 8; r++) {
    inter[r] = ~side_t(0), any[r] = false;
    const uint8x16_t* M = cnt[0][1+r];
    const uint8x16_t* B = cnt[1][1+r];
    for (int j = 0; j < nlv; j++) {
      const uint64_t near = nibbles(vandq_u8(vceqzq_u8(M[j]), vcgeq_u8(B[j], four)));
      for (uint64_t t = near; t; ) {
        const int lane = __builtin_ctzll(t) >> 2;
        t &= ~(uint64_t(0xf) << 4*lane);
        any[r] = true, inter[r] &= tcells[1+r][16*j + lane];
      }
    }
  }
}

static bool fast_maker(const side_t m, const side_t b, const int k) {
  if (k <= 0) return false;
  entry_t& e = slot(m, b);
  if (e.stamp == stamp && e.m == m && e.b == b) return e.result;
  const uint8x16_t three = vdupq_n_u8(3), four = vdupq_n_u8(4);
  // Maker lines one stone from done (or done) win at once; two stones away are threats
  uint8x16_t win = vdupq_n_u8(0);
  uint64_t two_mask[nlv];
  for (int j = 0; j < nlv; j++) {
    const uint8x16_t clear = vceqzq_u8(cnt[1][0][j]);
    win = vorrq_u8(win, vandq_u8(clear, vcgeq_u8(cnt[0][0][j], four)));
    two_mask[j] = nibbles(vandq_u8(clear, vceqq_u8(cnt[0][0][j], three)));
  }
  if (vmaxvq_u8(win)) { e = entry_t{m, b, stamp, true}; return true; }
  if (k == 1) { e = entry_t{m, b, stamp, false}; return false; }
  if (!(++nodes & 1023) && clock_::now() > deadline) timeout = true;
  if (timeout) return false;
  side_t two[160], threat_cells = 0;
  int ntwo = 0;
  for (int j = 0; j < nlv; j++)
    for (uint64_t t = two_mask[j]; t; ) {
      const int lane = __builtin_ctzll(t) >> 2;
      t &= ~(uint64_t(0xf) << 4*lane);
      const side_t miss = line_cells[16*j + lane] & ~m;
      two[ntwo++] = miss, threat_cells |= miss;
    }
  // Breaker's immediate chances after each Maker rotation r: lines of variant r with no Maker stone
  // and at least four Breaker stones
  side_t inter[8];
  bool any[8];
  breaker_chances(inter, any);
  const side_t empty = side_mask & ~(m|b);
  bool result = false;
  for (const side_t order : {empty & threat_cells, empty & ~threat_cells}) {
    for (side_t ps = order; ps && !result && !timeout; ps &= ps-1) {
      const side_t p = ps & -ps;
      bool safe = false;
      for (int r = 0; r < 8 && !safe; r++) safe = !any[r] || (p & inter[r]);
      if (!safe) continue;
      side_t threats = 0;
      for (int i = 0; i < ntwo; i++)
        if (two[i] & p) {
          if (threats & ~(two[i] & ~p)) { threats |= two[i] & ~p; break; }
          threats |= two[i] & ~p;
        }
      if (popcount(threats) >= 2) { result = true; break; }
      // With two placements left, the last one wins only if a line is one stone short after the
      // Breaker's reply, which needs two threats now
      if (k == 2) continue;
      const int pc = __builtin_ctzll(p);
      apply(0, pc, true);
      bool all = true;
      // Breaker replies: forced blocks, else cells on Maker threats first
      const side_t replies = threats ? threats : empty & ~p;
      // Start every reply's memo probe now, so the cache misses overlap
      for (side_t cs = replies; cs; cs &= cs-1) __builtin_prefetch(&slot(m | p, b | (cs & -cs)));
      for (const side_t tier : {replies & threat_cells, replies & ~threat_cells})
        for (side_t cs = tier; cs && all && !timeout; cs &= cs-1) {
          const side_t m2 = m | p, b2 = b | (cs & -cs);
          const entry_t& f = slot(m2, b2);
          if (f.stamp == stamp && f.m == m2 && f.b == b2) { all = f.result; continue; }
          const int cc = __builtin_ctzll(cs);
          apply(1, cc, true);
          all = fast_maker(m2, b2, k - 1);
          apply(1, cc, false);
        }
      apply(0, pc, false);
      result = all && !timeout;
    }
    if (result) break;
  }
  if (!timeout) e = entry_t{m, b, stamp, result};
  return result;
}

// Compact exact memo for the bit-sliced solver: an entry is the position packed in radix 3
// (pack(m, b), 60 bits), with the result in bit 15 and a 3-bit board stamp in bits 31, 47, 63 (the
// spare top bit of each 16-bit quadrant field).  Buckets of 4 entries share 32 bytes.
static int memo_bits;
static uint64_t* memo;
static uint64_t memo_stamp = 0;
static const uint64_t result_bit = uint64_t(1) << 15;
static const uint64_t stamp_mask = uint64_t(1) << 31 | uint64_t(1) << 47 | uint64_t(1) << 63;

static inline uint64_t stamp_bits(const uint64_t s) {
  return (s & 1) << 31 | (s >> 1 & 1) << 47 | (s >> 2 & 1) << 63;
}

static void memo_new_board() {
  if (!memo) {
    memo_bits = getenv("MBITS") ? atoi(getenv("MBITS")) : 20;
    memo = (uint64_t*)calloc(size_t(1) << memo_bits, sizeof(uint64_t));
  }
  if (++memo_stamp == 8) {
    memset(memo, 0, sizeof(uint64_t) << memo_bits);
    memo_stamp = 1;
  }
}

static inline uint64_t* memo_bucket(const uint64_t key) {
  return memo + ((key * 0x9e3779b97f4a7c15ull >> (64 - memo_bits)) & ~uint64_t(3));
}

static inline bool memo_get(const uint64_t key, bool& result) {
  const uint64_t* e = memo_bucket(key);
  const uint64_t want = key | stamp_bits(memo_stamp);
  for (int i = 0; i < 4; i++)
    if ((e[i] & ~result_bit) == want) { result = e[i] & result_bit; return true; }
  return false;
}

// HITSTATS instrumentation: which solve stored each entry, and hit counts by origin
static bool hitstats = false;
static int64_t solve_id = 0, hits_same = 0, hits_other = 0, hits_root_same = 0, hits_root_other = 0;
static std::unordered_map<uint64_t,int64_t> stored_by;
#include <unordered_set>
static std::unordered_set<uint64_t> canon_set, actual_set;

static inline void memo_put(const uint64_t key, const bool result) {
  if (hitstats) stored_by[key] = solve_id;
  uint64_t* e = memo_bucket(key);
  const uint64_t sb = stamp_bits(memo_stamp), x = key | sb | (result ? result_bit : 0);
  int i = 0;
  for (; i < 4; i++)
    if ((e[i] & stamp_mask) != sb || (e[i] & ~result_bit) == (key | sb)) break;  // Stale, empty or same
  if (i == 4) i = (key >> 17 ^ key >> 41) & 3;  // Bucket full: replace a pseudorandom entry
  e[i] = x;
}

// ORACLE: solve each board twice.  The first pass's memo becomes a read-only oracle, and the second
// pass orders moves by it (known refutations and wins first), approximating perfect move ordering.
static bool use_oracle = false, oracle_static = true, oracle_outer = true;
static vector<uint64_t> oracle;
static uint64_t oracle_stamp;

static inline bool oracle_get(const uint64_t key, bool& result) {
  if (!use_oracle) return false;
  const uint64_t* e = oracle.data() + (memo_bucket(key) - memo);
  const uint64_t want = key | stamp_bits(oracle_stamp);
  for (int i = 0; i < 4; i++)
    if ((e[i] & ~result_bit) == want) { result = e[i] & result_bit; return true; }
  return false;
}

// Bit-sliced solver (the default).  For each view (the frame, and the frame after each of the 8
// single-quadrant rotations) and side, the per-line stone counts are stored as three bit-planes
// over the 160 (padded) lines: count = p0 + 2 p1 + 4 p2.  Placing a stone ripple-adds the cell's
// line mask in each view.  Every test the search needs is then a few bitwise ops per 64-bit word.
struct lset_t { uint64_t w[3]; };
struct planes_t { uint64_t p[3][3]; };    // [plane][word]
struct side_state_t { planes_t v[9]; };
static lset_t through[9][64];             // Lines of each view through each frame cell

static void init_bits() {
  lset_t cell_lines[64] = {};
  for (int i = 0; i < int(msets.size()); i++)
    for (side_t cs = line_cells[i]; cs; cs &= cs-1)
      cell_lines[__builtin_ctzll(cs)].w[i >> 6] |= uint64_t(1) << (i & 63);
  for (int v = 0; v < 9; v++)
    for (int c = 0; c < 64; c++) through[v][c] = cell_lines[cellmap[v][c]];
}

// Child state: the parent's counts plus one stone, written directly
static inline void child_state(side_state_t& out, const side_state_t& in, const int c) {
  for (int v = 0; v < 9; v++) {
    const uint64_t* x = through[v][c].w;
    const planes_t& P = in.v[v];
    planes_t& Q = out.v[v];
    for (int w = 0; w < 3; w++) {
      const uint64_t c0 = P.p[0][w] & x[w], c1 = P.p[1][w] & c0;
      Q.p[0][w] = P.p[0][w] ^ x[w];
      Q.p[1][w] = P.p[1][w] ^ c0;
      Q.p[2][w] = P.p[2][w] | c1;
    }
  }
}

static inline void add_stone(side_state_t& s, const int c, const int v0 = 0, const int v1 = 9) {
  for (int v = v0; v < v1; v++) {
    const uint64_t* x = through[v][c].w;
    planes_t& P = s.v[v];
    for (int w = 0; w < 3; w++) {
      const uint64_t c0 = P.p[0][w] & x[w];
      P.p[0][w] ^= x[w];
      const uint64_t c1 = P.p[1][w] & c0;
      P.p[1][w] ^= c0;
      P.p[2][w] |= c1;
    }
  }
}

// pack(m, b) changes by a constant per stone: 3^i (Maker, side 0) or 2*3^i (Breaker) in the
// quadrant's 16-bit field, so child keys are one add from the parent's
static uint64_t key_delta[2][64];

static void init_key_deltas() {
  for (int c = 0; c < 64; c++) {
    const side_t x = side_t(1) << c;
    if (!(x & side_mask)) continue;
    key_delta[0][c] = pack(x, side_t(0));
    key_delta[1][c] = pack(side_t(0), x);
  }
}

static inline uint64_t nonzero(const planes_t& P, const int w) { return P.p[0][w] | P.p[1][w] | P.p[2][w]; }

// Order cells by Erdős–Selfridge weight: live Maker lines through the cell, weighted 2^-missing
static inline int order_cells(const side_t empty, const uint64_t* two, const uint64_t* three,
                                                 const uint64_t* four, int* cells) {
  int weight[64], nc = 0;
  for (side_t cs = empty; cs; cs &= cs-1) {
    const int c = __builtin_ctzll(cs);
    const uint64_t* x = through[0][c].w;
    int wt = 0;
    for (int w = 0; w < 3; w++)
      wt += 4*popcount(two[w] & x[w]) + 2*popcount(three[w] & x[w]) + popcount(four[w] & x[w]);
    weight[c] = wt, cells[nc++] = c;
  }
  static const bool no_order = getenv("NOORDER");
  if (no_order) return nc;
  for (int i = 1; i < nc; i++) {
    const int c = cells[i], wc = weight[c];
    int j = i;
    for (; j > 0 && weight[cells[j-1]] < wc; j--) cells[j] = cells[j-1];
    cells[j] = c;
  }
  return nc;
}

// Breaker's immediate chances after each Maker rotation r: in view r, lines with four or more
// Breaker stones and no Maker stone
// Returns false if some rotation leaves the Breaker no immediate chance, so every placement is safe
static inline bool bit_chances(const side_state_t& M, const side_state_t& B, side_t* inter, bool* any) {
  uint64_t near[8][3];
  for (int r = 0; r < 8; r++) {
    uint64_t t = 0;
    for (int w = 0; w < 3; w++) t |= near[r][w] = B.v[1+r].p[2][w] & ~nonzero(M.v[1+r], w);
    if (!t) return false;
  }
  for (int r = 0; r < 8; r++) {
    inter[r] = ~side_t(0), any[r] = true;
    for (int w = 0; w < 3; w++)
      for (uint64_t t = near[r][w]; t; t &= t-1)
        inter[r] &= tcells[1+r][64*w + __builtin_ctzll(t)];
  }
  return true;
}

__attribute__((unused)) static void bit_chances_old(const side_state_t& M, const side_state_t& B, side_t* inter, bool* any) {
  for (int r = 0; r < 8; r++) {
    inter[r] = ~side_t(0), any[r] = false;
    for (int w = 0; w < 3; w++)
      for (uint64_t t = B.v[1+r].p[2][w] & ~nonzero(M.v[1+r], w); t; t &= t-1)
        any[r] = true, inter[r] &= tcells[1+r][64*w + __builtin_ctzll(t)];
  }
}

static bool bit_maker(const side_state_t& M, const side_state_t& B, const side_t m, const side_t b, const int k,
                      const uint64_t key) {
  if (k <= 0) return false;
  {
    bool r;
    if (memo_get(key, r)) return r;
  }
  // Maker lines in the frame: count >= 4 with no Breaker stone wins now; count 3 is a threat line
  const planes_t& M0 = M.v[0];
  uint64_t win = 0, live[3], two[3], three[3], four[3];
  for (int w = 0; w < 3; w++) {
    live[w] = ~nonzero(B.v[0], w);
    win |= M0.p[2][w] & live[w];
    two[w] = M0.p[0][w] & M0.p[1][w] & ~M0.p[2][w] & live[w];
    three[w] = ~M0.p[0][w] & M0.p[1][w] & ~M0.p[2][w] & live[w];
    four[w] = M0.p[0][w] & ~M0.p[1][w] & ~M0.p[2][w] & live[w];
  }
  if (win) { memo_put(key, true); return true; }
  if (k == 1) { memo_put(key, false); return false; }
  if (!(++nodes & 1023) && clock_::now() > deadline) timeout = true;
  if (timeout) return false;

  // Missing pairs of the threat lines
  side_t pairs[160], threat_cells = 0;
  int npairs = 0;
  for (int w = 0; w < 3; w++)
    for (uint64_t t = two[w]; t; t &= t-1) {
      const side_t miss = line_cells[64*w + __builtin_ctzll(t)] & ~m;
      pairs[npairs++] = miss, threat_cells |= miss;
    }

  side_t inter[8];
  bool any[8];
  const bool constrained = bit_chances(M, B, inter, any);

  const side_t empty = side_mask & ~(m|b);
  int cells[36];
  const int nc = order_cells(empty, two, three, four, cells);
  // Oracle ordering of placements: if the oracle says the Maker wins here, try placements whose every
  // relevant reply the oracle knows to lose for the Breaker first
  int porder[36];
  for (int i = 0; i < nc; i++) porder[i] = cells[i];
  bool oval;
  if (use_oracle && oracle_static && oracle_get(key, oval) && oval) {
    int front = 0;
    for (int i = 0; i < nc; i++) {
      const side_t p = side_t(1) << cells[i];
      side_t threats = 0;
      for (int j = 0; j < npairs; j++)
        if (pairs[j] & p) threats |= pairs[j] & ~p;
      bool wins = threats & (threats - 1);
      if (!wins) {
        wins = true;
        const side_t replies = threats ? threats : empty & ~p;
        for (side_t cs = replies; cs && wins; cs &= cs-1) {
          bool r;
          wins = oracle_get(pack(m | p, b | (cs & -cs)), r) && r;
        }
      }
      if (wins) {
        for (int j = i; j > front; j--) porder[j] = porder[j-1];
        porder[front++] = cells[i];
      }
    }
  }

  bool result = false;
  for (int pi = 0; pi < nc && !result && !timeout; pi++) {
    const side_t p = side_t(1) << porder[pi];
    if (constrained) {
      bool safe = false;
      for (int r = 0; r < 8 && !safe; r++) safe = p & inter[r];
      if (!safe) continue;
    }
    side_t threats = 0;
    for (int i = 0; i < npairs; i++)
      if (pairs[i] & p) {
        const side_t t = pairs[i] & ~p;
        if (threats & ~t) { threats |= t; break; }
        threats |= t;
      }
    if (threats & (threats - 1)) { result = true; break; }
    // With two placements left, the last one wins only if this one made two threats
    if (k == 2) continue;
    placements++;
    const side_t m2 = m | p;
    side_state_t M2;
    child_state(M2, M, porder[pi]);
    const side_t replies = threats ? threats : empty & ~p;
    // Reply order: the heuristic order, or oracle refutations first
    int rorder[36], nr = 0;
    if (use_oracle && oracle_static)
      for (int ci = 0; ci < nc; ci++) {
        bool r;
        if (replies >> cells[ci] & 1 && oracle_get(pack(m2, b | side_t(1) << cells[ci]), r) && !r)
          rorder[nr++] = cells[ci];
      }
    for (int ci = 0; ci < nc; ci++)
      if (replies >> cells[ci] & 1) {
        bool dup = false;
        for (int j = 0; j < nr && !dup; j++) dup = rorder[j] == cells[ci];
        if (!dup) rorder[nr++] = cells[ci];
      }
    const uint64_t key2 = key + key_delta[0][porder[pi]];
    for (int ci = 0; ci < nr; ci++) __builtin_prefetch(memo_bucket(key2 + key_delta[1][rorder[ci]]));
    bool all = true;
    for (int ci = 0; ci < nr && all && !timeout; ci++) {
      const side_t b2 = b | side_t(1) << rorder[ci];
      edges++;
      bool r;
      const uint64_t ckey = key2 + key_delta[1][rorder[ci]];
      if (memo_get(ckey, r)) {
        all = r, memo_hits++;
        if (hitstats) (stored_by[ckey] == solve_id ? hits_same : hits_other)++;
        continue;
      }
      side_state_t B2;
      child_state(B2, B, rorder[ci]);
      all = bit_maker(M2, B2, m2, b2, k - 1, ckey);
    }
    result = all && !timeout;
  }
  if (!timeout) memo_put(key, result);
  return result;
}

static int remaining(const side_t m, const side_t b) { return (36 - popcount(m|b) + 1) / 2; }

// Pairing certificate for the static game, ignoring rotation rules: disjoint pairs of empty cells
// such that every live Maker line contains a whole pair
static bool cover(const side_t* lines, const int n, side_t* pairs, const int np, const side_t used, int& budget) {
  if (--budget < 0) return false;
  int best = -1, best_n = 99;
  for (int i = 0; i < n; i++) {
    bool covered = false;
    for (int j = 0; j < np && !covered; j++) covered = !(pairs[j] & ~lines[i]);
    if (covered) continue;
    const int c = popcount(lines[i] & ~used);
    if (c < best_n) best = i, best_n = c;
  }
  if (best < 0) return true;
  if (best_n < 2) return false;
  const side_t avail = lines[best] & ~used;
  for (side_t c1 = avail; c1; c1 &= c1-1)
    for (side_t c2 = c1 & (c1-1); c2; c2 &= c2-1) {
      pairs[np] = (c1 & -c1) | (c2 & -c2);
      if (cover(lines, n, pairs, np + 1, used | pairs[np], budget)) return true;
    }
  return false;
}

static bool pairing(const side_t m, const side_t b, const int k) {
  side_t lines[256], pairs[20];
  int n = 0;
  for (const side_t S : msets) {
    if (S & b) continue;
    const side_t e = S & ~m;
    if (popcount(e) > k) continue;
    if (popcount(e) <= 1) return false;
    lines[n++] = e;
  }
  int budget = 2000;
  return cover(lines, n, pairs, 0, 0, budget);
}

// Breaker (not to move) holds with the undo strategy in the current frame
static bool breaker_holds(const side_t m, const side_t b, const bool try_pairing = true) {
  const int k = remaining(m, b);
  const uint64_t key = pack(m, b);
  {
    bool r;
    if (memo_get(key, r)) {
      if (hitstats) (stored_by[key] == solve_id ? hits_root_same : hits_root_other)++;
      return !r;
    }
  }
  solve_id++;
  static const bool canon = getenv("CANON");  // Read once: getenv in the hot path cost 10%
  if (canon) {
    // Canonical form under local quadrant rotations: each quadrant independently takes the least of
    // its four rotations
    side_t cm = 0, cb = 0;
    for (int q = 0; q < 4; q++) {
      int xm = quadrant(m, q), xb = quadrant(b, q), best = xm << 9 | xb, bm = xm, bb = xb;
      for (int i = 0; i < 3; i++) {
        xm = R[1][xm], xb = R[1][xb];
        if ((xm << 9 | xb) < best) best = xm << 9 | xb, bm = xm, bb = xb;
      }
      cm |= side_t(bm) << 16*q, cb |= side_t(bb) << 16*q;
    }
    canon_set.insert(pack(cm, cb));
    actual_set.insert(key);
  }
  static const bool use_pairing = getenv("PAIR") != nullptr;  // Pairing no longer pays for itself with the bit-sliced solver
  if (use_pairing && try_pairing && pairing(m, b, k)) {
    memo_put(key, false);
    return true;
  }
  const int64_t n0 = nodes;
  solves++;
  // Solvers: bit-sliced (default), NEON byte counts (MODE=neon), or set lists (SLOW)
  static const int mode = getenv("SLOW") ? 0 : getenv("MODE") && !strcmp(getenv("MODE"), "neon") ? 1 : 2;
  bool lose;
  if (mode == 2) {
    // Build the frame view first: most solves end at the root's immediate checks, which need only it
    side_state_t M, B;
    memset(&M.v[0], 0, sizeof(planes_t));
    memset(&B.v[0], 0, sizeof(planes_t));
    for (side_t cs = m; cs; cs &= cs-1) add_stone(M, __builtin_ctzll(cs), 0, 1);
    for (side_t cs = b; cs; cs &= cs-1) add_stone(B, __builtin_ctzll(cs), 0, 1);
    uint64_t win = 0;
    for (int w = 0; w < 3; w++) win |= M.v[0].p[2][w] & ~nonzero(B.v[0], w);
    if (win || k == 1) {
      lose = bool(win);
      if (!timeout) memo_put(key, lose);
    } else {
      memset(&M.v[1], 0, 8*sizeof(planes_t));
      memset(&B.v[1], 0, 8*sizeof(planes_t));
      for (side_t cs = m; cs; cs &= cs-1) add_stone(M, __builtin_ctzll(cs), 1, 9);
      for (side_t cs = b; cs; cs &= cs-1) add_stone(B, __builtin_ctzll(cs), 1, 9);
      lose = bit_maker(M, B, m, b, k, key);  // The memo is shared by all solves on a board
    }
  } else {
    if (mode == 1) {
      init_counts(m, b);
      lose = fast_maker(m, b, k);
    } else
      lose = maker(m, b, k);
    if (!timeout) memo_put(key, lose);
  }
  const int64_t dn = nodes - n0;
  solve_nodes_hist[dn == 0 ? 0 : dn < 10 ? 1 : dn < 100 ? 2 : dn < 1000 ? 3 : dn < 10000 ? 4 : dn < 100000 ? 5 : 6]++;
  return !lose && !timeout;  // A timed out search proves nothing
}

// Results of the strategy searches below, keyed by stones, depth and which function
struct hold_key_t {
  side_t x, y; int d;
  bool operator==(const hold_key_t& k) const { return x == k.x && y == k.y && d == k.d; }
};
struct hold_hash_t { size_t operator()(const hold_key_t& k) const {
  return k.x * 0x9e3779b97f4a7c15ull ^ k.y * 0xc2b2ae3d27d4eb4full ^ size_t(k.d) * 0x165667b19e3779f9ull; } };
static std::unordered_map<hold_key_t,bool,hold_hash_t> hold_memo, oracle_hold;

// Oracle answer for a holds query: 1 holds, 0 fails, -1 unknown.  d >= 0 is other_holds, -1-d is mover_holds
static int oracle_holds(const side_t x, const side_t y, const int d) {
  if (!use_oracle) return -1;
  const auto it = oracle_hold.find(hold_key_t{x, y, d});
  if (it != oracle_hold.end()) return it->second;
  if (d == 0) {  // other_holds at depth 0 is the static solve
    bool r;
    if (oracle_get(pack(x, y), r)) return !r;
  }
  return -1;
}

static bool other_holds(const side_t m, const side_t b, const int d, const bool try_pairing = true);

// History heuristic for the outer layer: moves (8*cell + rotation) that recently held (first moves)
// or refuted (opponent moves) are tried first
static const bool use_history = !getenv("NOHISTORY");
static int64_t mover_history[512], other_history[512];

static void history_sort(const int64_t* h, side_t* X, side_t* Y, int* id, const int n) {
  int idx[144];
  for (int i = 0; i < n; i++) idx[i] = i;
  std::stable_sort(idx, idx + n, [&](const int i, const int j) { return h[id[i]] > h[id[j]]; });
  side_t X2[144], Y2[144];
  int id2[144];
  for (int i = 0; i < n; i++) X2[i] = X[idx[i]], Y2[i] = Y[idx[i]], id2[i] = id[idx[i]];
  for (int i = 0; i < n; i++) X[i] = X2[i], Y[i] = Y2[i], id[i] = id2[i];
}

// Player to move (stones a) holds: some first move, after which it holds as the player not to move
// with d free replies to spare (see other_holds)
static bool mover_holds(const side_t a, const side_t o, const int d) {
  mover_calls++;
  // First moves after which the opponent hasn't already won, in the new frame
  side_t A[144], O[144];
  int id[144], n = 0;
  for (side_t ms = side_mask & ~(a|o); ms; ms &= ms-1) {
    const side_t ap = a | (ms & -ms);
    if (won(ap)) return true;
    for (int r = 0; r < 8; r++) {
      const side_t a2 = rot(ap, r >> 1, r & 1), o2 = rot(o, r >> 1, r & 1);
      if (won(a2)) return true;  // Win or tie
      if (won(o2)) continue;
      A[n] = a2, O[n] = o2, id[n] = 8*__builtin_ctzll(ms) + r, n++;
    }
  }
  if (use_history) history_sort(mover_history, A, O, id, n);
  // Cheap certificates over all first moves, then exact solves at increasing depth
  static const bool use_pairing = getenv("PAIR") != nullptr;  // Pairing no longer pays for itself with the bit-sliced solver
  if (use_pairing)
    for (int i = 0; i < n; i++)
      if (pairing(O[i], A[i], remaining(O[i], A[i]))) return true;
  const hold_key_t mkey{a, o, -1-d};
  if (const auto it = hold_memo.find(mkey); it != hold_memo.end()) return it->second;
  bool result = false;
  // Oracle: try first moves known to hold first
  if (use_oracle && oracle_outer)
    for (int i = 0, front = 0; i < n; i++) {
      bool good = false;
      for (int dd = 0; dd <= d && !good; dd++) good = oracle_holds(O[i], A[i], dd) == 1;
      if (good) { std::swap(O[i], O[front]), std::swap(A[i], A[front]); front++; }
    }
  for (int dd = 0; dd <= d && !timeout && !result; dd++)
    for (int i = 0; i < n && !timeout && !result; i++)
      if (other_holds(O[i], A[i], dd, !use_pairing)) {
        result = true;
        mover_history[id[i]] += 1 << (2*dd);
      }
  if (!timeout) hold_memo[mkey] = result;
  return result;
}

// Player not to move (stones b) holds: by the undo strategy at once, or (if d > 0) by answering every
// move of the opponent (stones m) with a free move of its own, then holding with d-1
static bool other_holds(const side_t m, const side_t b, const int d, const bool try_pairing) {
  other_calls++;
  if (breaker_holds(m, b, try_pairing)) return true;
  if (timeout || d <= 0) return false;
  const hold_key_t key{m, b, d};
  if (const auto it = hold_memo.find(key); it != hold_memo.end()) return it->second;
  bool result = true;
  side_t Bs[144], Ms[144];
  int id[144], n = 0;
  for (side_t ms = side_mask & ~(m|b); ms && result; ms &= ms-1) {
    const side_t mp = m | (ms & -ms);
    if (won(mp)) { result = false; break; }
    for (int r = 0; r < 8 && result; r++) {
      const side_t m2 = rot(mp, r >> 1, r & 1), b2 = rot(b, r >> 1, r & 1);
      if (won(b2)) continue;  // Win or tie for b
      if (won(m2)) { result = false; break; }
      Bs[n] = b2, Ms[n] = m2, id[n] = 8*__builtin_ctzll(ms) + r, n++;
    }
  }
  if (use_history && result) history_sort(other_history, Ms, Bs, id, n);
  // Oracle: try opponent moves known to refute first
  if (use_oracle && oracle_outer && result)
    for (int i = 0, front = 0; i < n; i++)
      if (oracle_holds(Bs[i], Ms[i], -1-(d-1)) == 0) { std::swap(Bs[i], Bs[front]), std::swap(Ms[i], Ms[front]); front++; }
  for (int i = 0; i < n && result && !timeout; i++)
    if (!(result = mover_holds(Bs[i], Ms[i], d - 1))) other_history[id[i]] += 1 << (2*d);
  result = result && !timeout;
  if (!timeout) hold_memo[key] = result;
  return result;
}

// PCPROF=file: sample the program counter with SIGPROF and dump "address count" lines at exit, for
// line-level profiles via atos and the dSYM
#include <signal.h>
#include <sys/time.h>
#include <mach-o/dyld.h>
static uint64_t pc_samples[1 << 20];
static volatile sig_atomic_t npc = 0;
static void on_prof(int, siginfo_t*, void* uc) {
  const int i = npc;
  if (i < (1 << 20)) {
    pc_samples[i] = ((ucontext_t*)uc)->uc_mcontext->__ss.__pc;
    npc = i + 1;
  }
}
static void start_pcprof() {
  struct sigaction sa = {};
  sa.sa_sigaction = on_prof;
  sa.sa_flags = SA_SIGINFO | SA_RESTART;
  sigaction(SIGPROF, &sa, nullptr);
  const itimerval t = {{0, 100}, {0, 100}};  // 10 kHz
  setitimer(ITIMER_PROF, &t, nullptr);
}
static void dump_pcprof(const char* file) {
  const itimerval z = {};
  setitimer(ITIMER_PROF, &z, nullptr);
  std::unordered_map<uint64_t,int> h;
  for (int i = 0; i < npc; i++) h[pc_samples[i]]++;
  FILE* f = fopen(file, "w");
  // Slide of the main image, so addresses can be mapped back to the binary's own addresses
  fprintf(f, "slide %llx\n", (unsigned long long)_dyld_get_image_vmaddr_slide(0));
  for (const auto& [pc, n] : h) fprintf(f, "%llx %d\n", (unsigned long long)pc, n);
  fclose(f);
}

int main(int argc, char** argv) {
  const double cap = atof(argv[1]) / 1000;
  const int stride = argc > 3 ? atoi(argv[2]) : 1, offset = argc > 3 ? atoi(argv[3]) : 0;
  if (getenv("PCPROF")) start_pcprof();
  init();
  init_fast();
  init_qtab();
  init_bits();
  init_key_deltas();
  unsigned long long b;
  int v;
  for (int i = 0; scanf("%llu %d", &b, &v) == 2; i++) {
    if (i % stride != offset) continue;
    const int t = popcount(unpack(board_t(b), 0) | unpack(board_t(b), 1)) & 1;
    const side_t a = unpack(board_t(b), t), o = unpack(board_t(b), !t);  // Player to move, other
    if (getenv("LIVE")) {
      // Cells in some live Maker line, for the frame of the player not to move and the side to move's first-move frames
      auto live = [](const side_t m, const side_t b) {
        const int k = remaining(m, b);
        side_t c = 0;
        for (const side_t S : msets) if (!(S & b) && popcount(S & ~m) <= k) c |= S & ~m;
        return popcount(c);
      };
      int lo = 99, hi = 0, sum = 0, n = 0;
      for (side_t ms = side_mask & ~(a|o); ms; ms &= ms-1)
        for (int r = 0; r < 8; r++) {
          const int c = live(rot(o, r >> 1, r & 1), rot(a | (ms & -ms), r >> 1, r & 1));
          lo = std::min(lo, c), hi = std::max(hi, c), sum += c, n++;
        }
      printf("live %d empty %d mover-frames min %d mean %.1f max %d\n", live(a, o), popcount(side_mask & ~(a|o)), lo, double(sum) / n, hi);
      continue;
    }
    const auto t0 = clock_::now();
    deadline = t0 + std::chrono::duration_cast<clock_::duration>(std::chrono::duration<double>(cap));
    timeout = false, nodes = 0, edges = 0, memo_hits = 0, placements = 0, solves = 0, other_calls = 0, mover_calls = 0;
    for (auto& h : solve_nodes_hist) h = 0;
    stamp++;
    memo_new_board();
    hitstats = getenv("HITSTATS"), stored_by.clear(), hits_same = hits_other = hits_root_same = hits_root_other = 0;
    hold_memo.clear();
    memset(mover_history, 0, sizeof(mover_history)), memset(other_history, 0, sizeof(other_history));
    // Iterative deepening on the number of free replies
    const int max_depth = getenv("DEPTH") ? atoi(getenv("DEPTH")) : 3;
    int mover = -1, other = -1;  // Depth at which each side holds
    const auto solve = [&]() {
      mover = other = -1;
      for (int d = 0; d <= max_depth && !timeout && (other < 0 || mover < 0); d++) {
        if (mover < 0 && mover_holds(a, o, d)) mover = d;
        if (timeout) break;
        if ((mover >= 0 || getenv("ALL")) && other < 0 && other_holds(a, o, d)) other = d;
      }
    };
    solve();
    if (getenv("ORACLE") && !timeout) {
      const double t1 = std::chrono::duration<double>(clock_::now() - t0).count();
      const int64_t n1 = nodes;
      const int m1 = mover, o1 = other;
      oracle.assign(memo, memo + (size_t(1) << memo_bits));
      oracle_stamp = memo_stamp;
      oracle_hold = hold_memo;
      use_oracle = true;
      oracle_static = strcmp(getenv("ORACLE"), "outer");
      oracle_outer = strcmp(getenv("ORACLE"), "static");
      memo_new_board();
      hold_memo.clear();
      nodes = 0;
      const auto t2 = clock_::now();
      solve();
      const double t3 = std::chrono::duration<double>(clock_::now() - t2).count();
      use_oracle = false;
      printf("oracle %19llu: normal %.3f s %lld nodes, oracle-ordered %.3f s %lld nodes (%.1fx fewer)%s\n", b, t1,
             (long long)n1, t3, (long long)nodes, double(n1) / std::max<int64_t>(nodes, 1),
             m1 != mover || o1 != other ? " MISMATCH" : "");
    }
    const double time = std::chrono::duration<double>(clock_::now() - t0).count();
    const bool bad = (mover >= 0 && v == -1) || (other >= 0 && v == 1);
    printf("board %19llu value %2d mover %2d other %2d timeout %d time %.4g nodes %lld%s\n", b, v, mover, other,
           timeout, time, (long long)nodes, bad ? " UNSOUND" : "");
    if (getenv("CANON")) {
      printf("  static solves: %zu distinct actual positions, %zu distinct up to quadrant rotations (%.1f frames each)\n",
             actual_set.size(), canon_set.size(), double(actual_set.size()) / canon_set.size());
      canon_set.clear(), actual_set.clear();
    }
    if (hitstats)
      printf("  child hits: same solve %lld, earlier solve %lld; root hits: %lld (all from earlier solves); solves %lld\n",
             (long long)hits_same, (long long)hits_other, (long long)(hits_root_same + hits_root_other), (long long)solve_id);
    if (getenv("STATS"))
      printf("  internal nodes %lld, placements expanded %lld, reply edges %lld, memo hits %lld\n", (long long)nodes,
             (long long)placements, (long long)edges, (long long)memo_hits);
    if (getenv("STATS"))
      printf("  solves %lld (nodes 0: %lld, <10: %lld, <100: %lld, <1k: %lld, <10k: %lld, <100k: %lld, more: %lld), other calls %lld, mover calls %lld\n",
             (long long)solves, (long long)solve_nodes_hist[0], (long long)solve_nodes_hist[1], (long long)solve_nodes_hist[2],
             (long long)solve_nodes_hist[3], (long long)solve_nodes_hist[4], (long long)solve_nodes_hist[5],
             (long long)solve_nodes_hist[6], (long long)other_calls, (long long)mover_calls);
    fflush(stdout);
  }
  if (getenv("PCPROF")) dump_pcprof(getenv("PCPROF"));
  return 0;
}
