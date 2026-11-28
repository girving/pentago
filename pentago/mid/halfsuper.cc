// Half of a super_t, by parity

#include "halfsuper.h"
#if defined(__APPLE__) && defined(__wasm__)
#include "../base/gen/halfsuper_wins.h"
#else
#include "pentago/base/gen/halfsuper_wins.h"
#endif
#include "../data/filter.h" // For interleave and uninterleave
#include "../utility/array.h"
namespace pentago {

// Mask of even parity bits in a super_t, for use in split and merge
static const uint64_t evens0 = 0xf0f00f0ff0f00f0f;
static const super_t evens(evens0,~evens0,evens0,~evens0);

// This is called outside the inner loop (about sqrt of the time in midsolve), so
// it does not need to be optimally fast.  Like merge below, it should only be roughly
// a factor of two slower.
Vector<halfsuper_t,2> split(const super_t s) {
  Vector<super_t,2> v(s&evens,s&~evens);
  v = uninterleave_super(v);
  const auto lo = [](const super_t s) { return u64x2(__builtin_shufflevector(s.v, s.v, 0, 1)); };
  const auto hi = [](const super_t s) { return u64x2(__builtin_shufflevector(s.v, s.v, 2, 3)); };
  return vec(halfsuper_t(lo(v[0]) | hi(v[1])),
             halfsuper_t(hi(v[0]) | lo(v[1])));
}

// This is called far outside the inner loop, so it does not need to be optimally fast.
// It's only a factor of two off, and reusing interleave_super is very convenient.
super_t merge(const halfsuper_t even, const halfsuper_t odd) {
  // Do two interleavings, (even,odd) and (odd,even).
  Vector<super_t,2> v;
  v[0] = super_t(u64x4(__builtin_shufflevector(even.s.x, odd.s.x, 0, 1, 2, 3)));
  v[1] = super_t(u64x4(__builtin_shufflevector(odd.s.x, even.s.x, 0, 1, 2, 3)));
  v = interleave_super(v);
  // Pick out the correct result bits
  return (v[0]&evens) | (v[1]&~evens);
}

int popcount(halfsuper_s h) {
  return popcount(h.x);
}

}
