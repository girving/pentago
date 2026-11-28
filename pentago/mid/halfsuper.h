// Half of a super_t, by parity
#pragma once

/*
 * A super_t is a map from the abelian group G = Z_4^4 into Z_2, representing all local rotations of
 * a board. However, in the mid solver we only ever use half the bits of any particular super_t,
 * since rotations mix only through rmax which flips parity.
 *
 * Therefore, we introduce halfsuper_t, a map from Z_4^3 x {0,1} to Z_2, storing all bits of a super_t
 * with the same parity (which is either even or odd.  Specifically, if s is a super and p = 0 or 1,
 * we form two halfsuper_t's h(p) by
 *
 *   h(p)(a,b,c,d) = s(2a+(b+c+d+p)%2,b,c,d)
 *
 * Thus, for each value of (b,c,d), h(p) contains two of the four a values of s: {0,2} if p = 0 and
 * {1,3} if p = 1.
 *
 * Let's think about how rmax works.  We order the array in d-c-b-a major order, as with super_t.
 * Assume the parity field is first.  Say we start with x(p=0), and want y(p=1) = rmax(x).  Let
 * y = || y_i where y_i = rmax_i(x) is rmax with only one quadrant moving.  We have
 *
 *   y_0(0,r) = sy_0((r+1)%2,r) = sx(1+(r+1)%2,r) | sx(3+(r+1)%2,r) = x(0,r) | x(1,r)
 *   y_0(1,r) = same
 *
 * So the parity dimension is easy: it's just an allreduce or.  What about the other dimensions?
 *
 *   y_1(0,0,r) = sy_1(  (r+1)%2,0,r) = sx(  (r+1)%2,1,r) | sx(  (r+1)%2,3,r) = x(0,1,r) | x(0,3,r)
 *   y_1(1,0,r) = sy_1(2+(r+1)%2,0,r) = sx(2+(r+1)%2,1,r) | sx(2+(r+1)%2,3,r) = x(1,1,r) | x(1,3,r)
 *   y_1(0,1,r) = sy_1(  (r+2)%2,1,r) = sx(  (r+2)%2,0,r) | sx(  (r+2)%2,2,r) = x(0,0,r) | x(0,2,r)
 *   y_1(1,1,r) = sy_1(2+(r+2)%2,1,r) = sx(2+(r+2)%2,0,r) | sx(2+(r+2)%2,2,r) = x(1,0,r) | x(1,2,r)
 *
 * To summarize, if x has p = 1, we have
 *
 *   y_0(a,r)   =     x(0,r) | x(1,r)
 *   y_1(a,b,r) = x(a,b+1,r) | x(a,b-1,r)
 *
 * Does the situation change if x has p = 0?  In that case,
 *
 *   y_0(a,r) = sy_0(2a+r%2,r) = x(0,r) | x(1,r)
 *   y_1(a,b,r) = sy_1(2a+(b+r)%2,b,r) = sx(2a+(b+r)%2,b+1,r) | sx(2a+(b+r)%2,b-1,r) = x(a,b-1,r) | x(a,b+1,r)
 *
 * I.e., there is no difference.  That's extremely convenient.
 */

#include "halfsuper_c.h"
#if PENTAGO_CPP
#include "../base/superscore.h"
#endif
NAMESPACE_PENTAGO

// Periodic with period 128
// Do not use in performance critical code
#if PENTAGO_CPP
static inline bool get(const halfsuper_s s, uint8_t r) {
  return s.x[r >> 6 & 1] >> (r & 63) & 1;
}
#else  // Metal
static inline bool get(const halfsuper_s s, uint8_t r) {
  return ((r&64 ? s.b : s.a) >> (r&63)) & 1;
}
#endif

struct halfsuper_t {
  halfsuper_s s;

  halfsuper_t() = default;
  halfsuper_t(const halfsuper_s s) : s(s) {}

  operator halfsuper_s() const { return s; }

#if PENTAGO_CPP

  // Zero-only constructor
  halfsuper_t(zero*) : s{u64x2{}} {}

  explicit halfsuper_t(const u64x2 x) : s{x} {}

  halfsuper_t(uint64_t a, uint64_t b) : s{u64x2{a, b}} {}

  explicit operator bool() const { return any(s.x); }

  halfsuper_t operator~() const { return halfsuper_t(~s.x); }
  halfsuper_t operator|(halfsuper_s h) const { return halfsuper_t(s.x|h.x); }
  halfsuper_t operator&(halfsuper_s h) const { return halfsuper_t(s.x&h.x); }
  halfsuper_t operator^(halfsuper_s h) const { return halfsuper_t(s.x^h.x); }
  halfsuper_t operator|=(halfsuper_s h) { s.x |= h.x; return *this; }
  halfsuper_t operator&=(halfsuper_s h) { s.x &= h.x; return *this; }
  halfsuper_t operator^=(halfsuper_s h) { s.x ^= h.x; return *this; }

#else  // Metal

  // Zero-only constructor
  halfsuper_t(METAL_CONSTANT zero*) : s{0, 0} {}

  halfsuper_t(uint64_t a, uint64_t b) : s{a, b} {}

  explicit operator bool() const {
    return s.a || s.b;
  }

  halfsuper_t operator~() const { return halfsuper_t(~s.a, ~s.b); }
  halfsuper_t operator|(halfsuper_s h) const { return halfsuper_t(s.a|h.a, s.b|h.b); }
  halfsuper_t operator&(halfsuper_s h) const { return halfsuper_t(s.a&h.a, s.b&h.b); }
  halfsuper_t operator^(halfsuper_s h) const { return halfsuper_t(s.a^h.a, s.b^h.b); }
  halfsuper_t operator|=(halfsuper_s h) { s.a |= h.a; s.b |= h.b; return *this; }
  halfsuper_t operator&=(halfsuper_s h) { s.a &= h.a; s.b &= h.b; return *this; }
  halfsuper_t operator^=(halfsuper_s h) { s.a ^= h.a; s.b ^= h.b; return *this; }

#endif  // PENTAGO_CPP.  Representation independent functions follow.

  // Do not use in performance critical code
  static halfsuper_t singleton(uint8_t r) {
    const auto chunk = uint64_t(1)<<(r&63);
    return r&64 ? halfsuper_t(0, chunk) : halfsuper_t(chunk, 0);
  }

  bool operator==(halfsuper_t h) const { return    !(*this^h); }
  bool operator!=(halfsuper_t h) const { return bool(*this^h); }

  // Do not use in performance critical code
  bool operator[](uint8_t r) const { return get(s, r); }

  // Do not use in performance critical code
  bool operator()(int a, int b, int c, int d) const {
    return get(s, (a&1)+2*(b&3)+8*(c&3)+32*(d&3));
  }

  // Do not use in performance critical code
  static halfsuper_t singleton(int a, int b, int c, int d) {
    return singleton((a&1)+2*(b&3)+8*(c&3)+32*(d&3));
  }
};

// Half of super_wins (even or odd)
halfsuper_t halfsuper_wins(const side_t side, const bool parity) __attribute__((const));

// rmax on two words, which Metal uses.  Also compiled natively, so that tests can check it against the
// vector version.
METAL_INLINE uint64_t rmax_rep(const uint8_t x) {
  auto y = x | uint64_t(x) << 8;
  y = y | y << 16;
  return y | y << 32;
}

// First three quadrants
METAL_INLINE uint64_t rmax_lo(const uint64_t x) {
  // First (parity) quadrant
  const auto t = (x | x>>1) & rmax_rep(0b01010101);
  const auto y0 = t | t << 1;
  // Second and third quadrants
  const auto y1 = (x << 2 & rmax_rep(0b11111100))
                | (x << 6 & rmax_rep(0b11000000))
                | (x >> 2 & rmax_rep(0b00111111))
                | (x >> 6 & rmax_rep(0b00000011));
  const auto y2 = (x << 8  & 0xffffff00ffffff00)
                | (x << 24 & 0xff000000ff000000)
                | (x >> 8  & 0x00ffffff00ffffff)
                | (x >> 24 & 0x000000ff000000ff);
  return y0 | y1 | y2;
}

METAL_INLINE halfsuper_t rmax_words(const uint64_t a, const uint64_t b) {
  const auto y3 = a << 32 | a >> 32 | b << 32 | b >> 32;  // Forth quadrant
  return halfsuper_t(rmax_lo(a) | y3, rmax_lo(b) | y3);  // Assemble
}

// Same as rmax for super_t, but twice as fast.  Flips parity.
__attribute__((const)) METAL_INLINE halfsuper_t rmax(const halfsuper_s h) {
#if PENTAGO_CPP
  // 16 and 32 bit lane shifts, each masked to the bytes or words a quadrant rotation moves within.  Each
  // rotation within bytes selects bits from two shifts by complementary masks (one vpternlog with AVX-512,
  // or bsl on Neon), and the shifts within 32 bit words pair into rotates (vprold with AVX-512).  With four
  // separately masked shifts and the 32 bit shifts unpaired, GCC 15's AVX-512 code took 24 vector
  // instructions per call instead of 19, and a chain of dependent rmax calls ran 15 to 20% slower than
  // the old SSE code on Intel Emerald and Granite Rapids (on Granite Rapids 3.55 ns, against 2.95 then
  // and 3.09 now).  AMD, Neon, and wasm are within 3% either way.
  const u16x8 x = (u16x8)h.x;
  const auto bitselect = [](const uint16_t m, const u16x8 a, const u16x8 b) { return (a & m) | (b & uint16_t(~m)); };
  // First (parity) quadrant
  const u16x8 t0 = (x | x >> 1) & 0x5555,
              y0 = t0 | t0 << 1;
  // Second and third quadrants
  const u16x8 y1 = bitselect(0xfcfc, x << 2, x >> 6) | bitselect(0x3f3f, x >> 2, x << 6);
  const u32x4 w = (u32x4)h.x;
  const u32x4 y2 = (w << 8 | w >> 24) | (w << 24 | w >> 8);
  // Fourth quadrant
  const u32x4 y3 = __builtin_shufflevector(w, w, 3, 0, 1, 2) | __builtin_shufflevector(w, w, 1, 2, 3, 0);
  // Assemble
  return halfsuper_t((u64x2)(y0 | y1) | (u64x2)(y2 | y3));
#else  // Metal
  return rmax_words(h.a, h.b);
#endif  // PENTAGO_CPP
}

// Convenience operators
static inline halfsuper_t operator~(const halfsuper_s x) { return ~halfsuper_t(x); }
static inline halfsuper_t operator|(const halfsuper_s x, const halfsuper_s y) { return halfsuper_t(x) | y; }
static inline halfsuper_t operator&(const halfsuper_s x, const halfsuper_s y) { return halfsuper_t(x) & y; }
static inline halfsupers_t operator|(const halfsupers_t x, const halfsupers_t y) {
  return halfsupers_t{x.win | y.win, x.notlose | y.notlose};
}
static inline halfsupers_t operator|(const halfsupers_t x, const halfsuper_s y) {
  return halfsupers_t{x.win | y, x.notlose | y};
}
static inline halfsupers_t operator&(const halfsupers_t x, const halfsuper_s y) {
  return halfsupers_t{x.win & y, x.notlose & y};
}
static inline void operator|=(METAL_THREAD halfsupers_t& x, const halfsupers_t y) { x = x | y; }
static inline halfsupers_t rmax(const halfsupers_t x) { return halfsupers_t{rmax(x.win), rmax(x.notlose)}; }
static inline METAL_DEVICE halfsuper_s& get(METAL_DEVICE halfsupers_t& x, const int i) {
  assert(unsigned(i) < 2);
  return (&x.win)[i];
}

// ~ swaps win and notlose, since the other player wins if we don't notlose
static inline halfsupers_t operator~(const halfsupers_t x) { return halfsupers_t{~x.notlose, ~x.win}; }

#if PENTAGO_CPP
// Split a super_t into two halfsuper_t's
Vector<halfsuper_t,2> split(const super_t s) __attribute__((const));

// Merge even and odd bits into a single super_t
super_t merge(const halfsuper_t even, const halfsuper_t odd) __attribute__((const));

int popcount(halfsuper_s h);
#endif  // PENTAGO_CPP

END_NAMESPACE_PENTAGO
