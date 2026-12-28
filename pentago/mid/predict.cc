// Predictive codec for the largest slices of the tiled midgame solver

#include "pentago/mid/predict.h"
#include "pentago/utility/debug.h"
#include "pentago/utility/wasm.h"
#include <algorithm>
#include <cstring>
namespace pentago {

using std::min;

namespace {

// A chunk is split by rows into streams, decoded in lockstep to overlap their dependency chains
const int streams = 2;

// Group 0 is raw, and groups 1 and 2 are rare with these Rice parameters
const int rare = 2;
const int rice[rare] = {3, 5};

const int classes = 16;
const int header_words = 2 + streams * (1 + rare);

// Buffer words per entry for one stream's raw bits and for each rare group.  If a rare group doesn't
// fit, the whole chunk falls back to raw.
const int raw_room = 4, rare_room = 2;

int stream_lo(const int entries, const int ncols, const int s) { return entries / ncols * s / streams * ncols; }

// What each class predicts and which group it is in, as boolean functions of the four features
struct plan_t {
  uint8_t code[classes];  // group << 1 | prediction
  u64x2 flip[3][classes/2], base[3][classes/2];  // Select trees for: group 0, group 2, prediction

  void build() {
    for (int t = 0; t < 3; t++)
      for (int i = 0; i < classes/2; i++) {
        const auto bit = [&](const int c) { return t == 2 ? code[c] & 1 : (code[c] >> 1) == (t ? 2 : 0); };
        const uint64_t lo = -uint64_t(bit(2*i)), hi = -uint64_t(bit(2*i+1));
        base[t][i] = u64x2{lo, lo};
        flip[t][i] = u64x2{lo ^ hi, lo ^ hi};
      }
  }

  __attribute__((always_inline)) u64x2 tree(const int t, const u64x2* f) const {
    const auto leaf = [&](const int i) { return (f[0] & flip[t][i]) ^ base[t][i]; };
    const auto mux = [](const u64x2 m, const u64x2 x, const u64x2 y) { return (x & m) | (y & ~m); };  // One select instruction
    const auto pair = [&](const int i) { return mux(f[1], leaf(i+1), leaf(i)); };
    return mux(f[3], mux(f[2], pair(6), pair(4)), mux(f[2], pair(2), pair(0)));
  }

  // Split the open states into groups, and predict the rare ones
  __attribute__((always_inline)) void split(const u64x2* f, const u64x2 open, u64x2* group, u64x2& predict) const {
    group[0] = open & tree(0, f);
    const u64x2 rest = open & ~group[0];
    group[2] = rest & tree(1, f);
    group[1] = rest & ~group[2];
    predict = rest & tree(2, f);
  }
};

struct writer_t {
  uint32_t *start, *p, *end;
  uint64_t acc = 0;
  int n = 0;
  bool full = false;
  writer_t(uint32_t* start, const int room) : start(start), p(start), end(start + room) {}
  __attribute__((always_inline)) void put(const uint64_t v, const int bits) {  // bits <= 32
    acc |= v << n;
    n += bits;
    if (n >= 32) word();
  }
  void word() {
    if (p < end) *p++ = uint32_t(acc); else full = true;
    acc >>= 32;
    n = n > 32 ? n - 32 : 0;
  }
  __attribute__((always_inline)) void put_rice(const int gap, const int k) {
    int q = gap >> k;
    if (__builtin_expect(q + 1 + k <= 32, 1)) {
      put(((uint64_t(1) << q) - 1) | uint64_t(gap & ((1 << k) - 1)) << (q + 1), q + 1 + k);
      return;
    }
    for (; q >= 31; q -= 31) put(0x7fffffff, 31);
    put((uint64_t(1) << q) - 1, q + 1);
    put(gap & ((1 << k) - 1), k);
  }
  int finish() { if (n) word(); return int(p - start); }
};

// Position of the r-th set bit, for r below the popcount
inline int select_bit(const uint64_t x, int r) {
  const uint64_t ones = 0x0101010101010101, tops = 0x8080808080808080;
  uint64_t s = x - (x >> 1 & 0x5555555555555555);
  s = (s & 0x3333333333333333) + (s >> 2 & 0x3333333333333333);
  s = ((s + (s >> 4)) & 0x0f0f0f0f0f0f0f0f) * ones;  // Set bits up to and including each byte
  const int b = __builtin_ctzll(((s | tops) - uint64_t(r + 1) * ones) & tops) & ~7;
  r -= int(s << 8 >> b & 255);
  uint32_t y = x >> b & 255;
  while (r--) y &= y - 1;
  return b + __builtin_ctz(y);
}

struct rice_reader_t {
  const uint8_t* p = nullptr;
  uint64_t pos = 0;
  uint64_t peek() const { return load<uint64_t>(p + (pos >> 3)) >> (pos & 7); }  // At least 57 bits
  int get(const int k) {
    uint64_t a = peek();
    int q = 0;
    while (__builtin_expect(uint32_t(~a) == 0, 0)) { q += 32; pos += 32; a = peek(); }
    const int z = __builtin_ctz(uint32_t(~a));
    pos += z + 1 + k;
    return (q + z) << k | int(a >> (z + 1) & ((1u << k) - 1));
  }
};

// The features of entry i, whose stream starts at entry lo
__attribute__((always_inline)) inline void features(const u64x2* x, const u64x2* threat, const int lo, const int ncols, const int i, u64x2* f) {
  const auto back = [&](const int d) { return i - d >= lo ? x[i - d] : u64x2{}; };
  f[0] = back(1); f[1] = back(ncols); f[2] = back(2); f[3] = threat[i];
}

// Choose a plan from counts of open states and of ones among them
void choose_plan(const int* count, const int* ones, plan_t& plan) {
  for (int c = 0; c < classes; c++) {
    const double p = (min(ones[c], count[c] - ones[c]) + .3) / (count[c] + 1.);
    double best = 1;  // Bits per state
    int group = 0;
    for (int r = 0; r < rare; r++) {
      double quiet = 1 - p;  // Chance of 2^k states without a surprise
      for (int i = 0; i < rice[r]; i++) quiet *= quiet;
      const double cost = p * (rice[r] + 1 / (1 - quiet));
      if (cost < .85 * best) { best = cost; group = r + 1; }  // Prefer raw, which decodes faster
    }
    plan.code[c] = group << 1 | (group && 2 * ones[c] > count[c]);
  }
  plan.build();
}

// Encode with the given plan, or return 0 if a rare group doesn't fit
int encode_with(const plan_t& plan, const int entries, const int ncols, const u64x2* open, const u64x2* threat, const u64x2* x,
                uint32_t* words) {
  words[0] = words[1] = 0;
  for (int c = 0; c < classes; c++) words[c / 8] |= uint32_t(plan.code[c]) << 4 * (c & 7);
  uint32_t* next = words + header_words;
  int used = header_words;
  for (int s = 0; s < streams; s++) {
    const int lo = stream_lo(entries, ncols, s), hi = stream_lo(entries, ncols, s+1);
    writer_t raw(next, raw_room * (hi - lo));
    writer_t gaps[rare] = {{raw.end, rare_room * (hi - lo) + 2}, {raw.end + rare_room * (hi - lo) + 2, rare_room * (hi - lo) + 2}};
    next = gaps[rare-1].end;
    int run[rare] = {0};  // States of each rare group since its last surprise
    for (int i = lo; i < hi; i++) {
      if (!any(open[i])) continue;
      u64x2 f[4], group[1 + rare], predict;
      features(x, threat, lo, ncols, i, f);
      plan.split(f, open[i], group, predict);
      if (const int n = popcount(group[0])) {
        uint64_t bits = 0;
        int k = 0;
        for (int h = 0; h < 2; h++) {
          const uint64_t v = x[i][h];
          for (uint64_t g = group[0][h]; g; g &= g - 1) {
            bits |= (v >> __builtin_ctzll(g) & 1) << (k & 31);
            if (!(++k & 31)) { raw.put(bits, 32); bits = 0; }
          }
        }
        if (n & 31) raw.put(bits, n & 31);
      }
      // Most entries have no surprise in one or both rare groups
      const u64x2 wrong = x[i] ^ predict;
      for (int r = 0; r < rare; r++) {
        const u64x2 g = group[1+r], e = wrong & g;
        if (any(e)) {
          int done = 0, base = 0;  // States up to and including the last surprise, and in earlier words
          for (int h = 0; h < 2; h++) {
            const uint64_t w = g[h];
            for (uint64_t b = e[h]; b; b &= b - 1) {
              const int at = base + __builtin_popcountll(w & ((b & -b) - 1));
              gaps[r].put_rice(run[r] + at - done, rice[r]);
              run[r] = 0;
              done = at + 1;
            }
            base += __builtin_popcountll(w);
          }
          run[r] = base - done;
        } else
          run[r] += popcount(g);
      }
    }
    // Close up the space left between the parts
    uint32_t* sizes = words + 2 + s * (1 + rare);
    const auto close = [&](writer_t& w) {
      const int n = w.finish();
      memmove(words + used, w.start, size_t(n) * 4);
      used += n;
      return n;
    };
    sizes[0] = close(raw);
    for (int r = 0; r < rare; r++) {
      gaps[r].put_rice(run[r], rice[r]);  // Past the end
      sizes[1+r] = close(gaps[r]);
      if (gaps[r].full) return 0;
    }
    NON_WASM_ASSERT(!raw.full);
  }
  return used;
}

}  // namespace

int predict_words(const int entries) {
  return header_words + (raw_room + rare * rare_room) * entries + 4 * streams * rare + 8;  // Decoding reads a little past the end
}

int predict_encode(const int entries, const int ncols, const u64x2* open, const u64x2* threat, const u64x2* x, uint32_t* words) {
  // A sample is plenty to choose the plan
  int count[classes] = {0}, ones[classes] = {0};
  for (int s = 0; s < streams; s++) {
    const int lo = stream_lo(entries, ncols, s), hi = stream_lo(entries, ncols, s+1);
    for (int i = lo; i < hi; i += 3) {
      if (!any(open[i])) continue;
      u64x2 f[4], m[classes] = {open[i]};
      features(x, threat, lo, ncols, i, f);
      for (int j = 0; j < 4; j++)
        for (int c = 0; c < 1 << j; c++) { m[c | 1 << j] = m[c] & f[j]; m[c] &= ~f[j]; }
      for (int c = 0; c < classes; c++) { count[c] += popcount(m[c]); ones[c] += popcount(m[c] & x[i]); }
    }
  }
  plan_t plan;
  choose_plan(count, ones, plan);
  if (const int n = encode_with(plan, entries, ncols, open, threat, x, words)) return n;
  for (auto& c : plan.code) c = 0;
  plan.build();
  return encode_with(plan, entries, ncols, open, threat, x, words);
}

void predict_decode(const int entries, const int ncols, const u64x2* open, const u64x2* threat, const u64x2* known,
                    const uint32_t* words, u64x2* x) {
  plan_t plan;
  for (int c = 0; c < classes; c++) plan.code[c] = words[c / 8] >> 4 * (c & 7) & 15;
  plan.build();
  struct stream_t {
    int lo, count;
    const uint8_t* raw;
    uint64_t pos = 0;
    rice_reader_t gaps[rare];
    int left[rare];  // States of each rare group before its next surprise
    u64x2 last = {}, last2 = {};
  } S[streams];
  const uint32_t* p = words + header_words;
  for (int s = 0; s < streams; s++) {
    const uint32_t* sizes = words + 2 + s * (1 + rare);
    S[s].lo = stream_lo(entries, ncols, s);
    S[s].count = stream_lo(entries, ncols, s+1) - S[s].lo;
    S[s].raw = reinterpret_cast<const uint8_t*>(p); p += sizes[0];
    for (int r = 0; r < rare; r++) {
      S[s].gaps[r].p = reinterpret_cast<const uint8_t*>(p); p += sizes[1+r];
      S[s].left[r] = S[s].gaps[r].get(rice[r]);
    }
  }
  const auto step = [&](stream_t& T, const int j) __attribute__((always_inline)) {
    const int i = T.lo + j;
    const u64x2 f[4] = {T.last, j >= ncols ? x[i - ncols] : u64x2{}, T.last2, threat[i]};
    u64x2 group[1 + rare], predict;
    plan.split(f, open[i], group, predict);
    u64x2 y = predict | deposit(T.raw, T.pos, group[0]);
    T.pos += popcount(group[0]);
    const int n1 = popcount(group[1]), n2 = popcount(group[2]);
    T.left[0] -= n1;
    T.left[1] -= n2;
    if ((T.left[0] | T.left[1]) < 0) {
      uint64_t e[2] = {0, 0};
      const int n[rare] = {n1, n2};
      for (int r = 0; r < rare; r++) {
        int left = T.left[r];
        if (left >= 0) continue;
        const uint64_t g[2] = {group[1+r][0], group[1+r][1]};
        const int n0 = __builtin_popcountll(g[0]);
        do {
          const int at = left + n[r];
          const bool h = at >= n0;
          e[h] |= uint64_t(1) << select_bit(g[h], h ? at - n0 : at);
          left += 1 + T.gaps[r].get(rice[r]);
        } while (left < 0);
        T.left[r] = left;
      }
      y ^= u64x2{e[0], e[1]};
    }
    y |= known[i];
    x[i] = y;
    T.last2 = T.last;
    T.last = y;
  };
  int both = S[0].count;
  for (int s = 1; s < streams; s++) both = min(both, S[s].count);
  for (int j = 0; j < both; j++)
    for (int s = 0; s < streams; s++) step(S[s], j);
  for (int s = 0; s < streams; s++)
    for (int j = both; j < S[s].count; j++) step(S[s], j);
}

}  // namespace pentago
