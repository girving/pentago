// Operations on functions from rotations to scores

#include "pentago/base/superscore.h"
#include "pentago/base/score.h"
#include "pentago/utility/array.h"
#include "pentago/utility/debug.h"
#include "pentago/utility/range.h"
#include <numeric>
#include "pentago/utility/random.h"
#include <cmath>
namespace pentago {

using std::min;
using std::numeric_limits;
using std::swap;

int popcount(super_t s) {
  return popcount(s.v);
}

struct superwin_info_t {
  super_t horizontal, vertical, diagonal_lo, diagonal_hi, diagonal_assist;
};

// We want to compute all possible rotations which give 5 in a row.
// To do this, we consider each pair or triple of quadrants which could give a win,
// and use the state space of the unused quadrants to store the various ways a win
// could be achieved.  We then do an or reduction over those quadrants.
//
// Cost: 4*5*32 = 640 bytes, about 100 vector ops
super_t super_wins(side_t side) {
  // Load lookup table entries: 4*(1+3) = 16 ops
  const superwin_info_t* table = (const superwin_info_t*)superwin_info;
  #define LOAD(q) const superwin_info_t& i##q = table[512*q+quadrant(side,q)];
  LOAD(0) LOAD(1) LOAD(2) LOAD(3)

  // Prepare for reductions over unused quadrant rotations.  OR<i> is an all-reduce over the ith quadrant:
  // quadrant 3 indexes 64 bit lanes, quadrant 2 the 16 bit chunks within them, and quadrants 1 and 0
  // the nibbles and bits within 16 bit lanes.
  #define OR3 /* 4 ops */ { \
    const u64x4 t = w.v | __builtin_shufflevector(w.v, w.v, 2, 3, 0, 1); \
    w.v = t | __builtin_shufflevector(t, t, 1, 0, 3, 2); }
  #define OR2 /* 4 ops */ { \
    u16x16 x = (u16x16)w.v; \
    x |= __builtin_shufflevector(x, x, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13); \
    x |= __builtin_shufflevector(x, x, 1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14); \
    w.v = (u64x4)x; }
  #define OR1 /* 8 ops */ { \
    u16x16 x = (u16x16)w.v; \
    x |= x << 4; \
    x |= x >> 4; \
    x |= x << 8; \
    x |= x >> 8; \
    w.v = (u64x4)x; }
  #define OR0 /* 12 ops */ { \
    u16x16 x = (u16x16)w.v; \
    x |= (x << 1) & 0xaaaa; \
    x |= (x >> 1) & 0x5555; \
    x |= (x << 2) & 0xcccc; \
    x |= (x >> 2) & 0x3333; \
    w.v = (u64x4)x; }
  #define WAY(base,reduction) { super_t w = base; reduction; wins |= w; }

  // Consider all ways to win
  super_t wins(0);
  WAY(i0.vertical & i1.vertical,     OR3 OR2) // Vertical between quadrant 0=(0,0) and 1=(0,1)
  WAY(i0.horizontal & i2.horizontal, OR3 OR1) // Horizontal between quadrant 0=(0,0) and 2=(1,0)
  WAY(i1.horizontal & i3.horizontal, OR0 OR2) // Horizontal between quadrant 1=(0,1) and 3=(1,1)
  WAY(i2.vertical & i3.vertical,     OR0 OR1) // Vertical between quadrant 2=(1,0) and 3=(1,1)
  WAY(i0.diagonal_lo & i2.diagonal_assist & i3.diagonal_lo, OR1) // Middle or low diagonal from quadrant 0=(0,0) to 3=(1,1)
  WAY(i0.diagonal_hi & i1.diagonal_assist & i3.diagonal_hi, OR2) // High diagonal from quadrant 0=(0,0) to 3=(1,1)
  WAY(i1.diagonal_lo & i0.diagonal_assist & i2.diagonal_lo, OR3) // Middle or low diagonal from quadrant 1=(0,1) to 2=(1,0)
  WAY(i1.diagonal_hi & i3.diagonal_assist & i2.diagonal_hi, OR0) // High diagonal from quadrant 1=(0,1) to 2=(1,0)
  return wins;
}

const Vector<int,4> single_rotations[8] = {
    vec(1,0,0,0),vec(-1,0,0,0),vec(0,1,0,0),vec(0,-1,0,0),
    vec(0,0,1,0),vec(0,0,-1,0),vec(0,0,0,1),vec(0,0,0,-1)
};

uint8_t first(super_t s) {
  for (int r=0;r<256;r++)
    if (s(r))
      return r;
  THROW(ValueError,"zero passed to super_t first");
}

super_t random_super(Random& random) {
  const uint64_t r0 = random.bits<uint64_t>(),
                 r1 = random.bits<uint64_t>(),
                 r2 = random.bits<uint64_t>(),
                 r3 = random.bits<uint64_t>();
  return super_t(r0,r1,r2,r3);
}

Array<super_t> random_supers(const uint128_t key, const int size) {
  Array<super_t> supers(size, uninit);
  for (const int i : range(size)) {
    const auto ab = threefry(key,2*i),
               cd = threefry(key,2*i+1);
    supers[i] = super_t(uint64_t(ab),uint64_t(ab>>64),
                        uint64_t(cd),uint64_t(cd>>64));
  }
  return supers;
}

ostream& operator<<(ostream& output, superinfo_t s) {
  for (int r3=0;r3<4;r3++) {
    for (int r1=0;r1<4;r1++) {
      output << (r1||r3?' ':'[');
      for (int r2=0;r2<4;r2++) {
        if (r2) output << ' ';
        for (int r0=0;r0<4;r0++)
          output << char(s.known(r0,r1,r2,r3) ? '0'+s.wins(r0,r1,r2,r3) : '_');
      }
      output << (r1==3&&r3==3?']':'\n');
      if (r1==3) output << '\n';
    }
  }
  return output;
}

ostream& operator<<(ostream& output, super_t s) {
  superinfo_t i;
  i.known = ~super_t(0);
  i.wins = s;
  return output<<i;
}

uint64_t super_popcount(NdArray<const super_t> data) {
  uint64_t sum = 0;
  for (auto& s : data.flat())
    sum += popcount(s);
  return sum;
}

NdArray<int> super_popcounts(NdArray<const super_t> data) {
  NdArray<int> counts(data.shape(),uninit);
  for (int i=0;i<data.flat().size();i++)
    counts.flat()[i] = popcount(data.flat()[i]);
  return counts;
}

}  // namespace pentago
