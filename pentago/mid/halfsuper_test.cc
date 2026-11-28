// halfsuper_t against a bit-level reference built from definitions alone
//
// mid_test checks halfsuper_t through super_t (split, merge, and super_t's rmax).  These tests instead
// use plain arrays of 256 bools, so they don't depend on super_t or on any SIMD branch, and they also
// check the vector code against the two word version that Metal runs.  Inputs are every singleton,
// every pair of singletons, and random sets of several densities.

#include "pentago/mid/halfsuper.h"
#include "pentago/utility/log.h"
#include "pentago/utility/random.h"
#include "pentago/utility/range.h"
#include "pentago/utility/test_assert.h"
#include "gtest/gtest.h"
namespace pentago {
namespace {

// A function from Z_4^4 to {0,1}, indexed by i0+4*(i1+4*(i2+4*i3)) as in super_t
typedef Vector<bool,256> full_t;

static int rotation(const int i0, const int i1, const int i2, const int i3) {
  return (i0&3) + 4*((i1&3) + 4*((i2&3) + 4*(i3&3)));
}

// A halfsuper of parity p holds the bits of a full function whose rotation sum has parity p.  Its bit
// a+2b+8c+32d is the full bit at rotation (2a+(b+c+d+p)%2, b, c, d), per the comment in halfsuper.h.
static full_t to_full(const halfsuper_t h, const bool parity) {
  full_t f;
  for (const int a : range(2))
    for (const int b : range(4))
      for (const int c : range(4))
        for (const int d : range(4)) {
          const int bit = a + 2*b + 8*c + 32*d;
          f[rotation(2*a + ((b+c+d+parity)&1), b, c, d)] = h.s.x[bit >> 6] >> (bit & 63) & 1;
        }
  return f;
}

static halfsuper_t from_full(const full_t& f, const bool parity) {
  uint64_t w[2] = {0, 0};
  for (const int a : range(2))
    for (const int b : range(4))
      for (const int c : range(4))
        for (const int d : range(4)) {
          const int bit = a + 2*b + 8*c + 32*d;
          if (f[rotation(2*a + ((b+c+d+parity)&1), b, c, d)])
            w[bit >> 6] |= uint64_t(1) << (bit & 63);
        }
  return halfsuper_t(w[0], w[1]);
}

// rmax(f)(r) = max over single quadrant rotations s (each quadrant by +-1) of f(r + s)
static full_t rmax_reference(const full_t& f) {
  full_t g;
  for (const int i0 : range(4))
    for (const int i1 : range(4))
      for (const int i2 : range(4))
        for (const int i3 : range(4)) {
          bool any = false;
          for (const int s : {-1, 1})
            any = any || f[rotation(i0+s, i1, i2, i3)] || f[rotation(i0, i1+s, i2, i3)]
                       || f[rotation(i0, i1, i2+s, i3)] || f[rotation(i0, i1, i2, i3+s)];
          g[rotation(i0, i1, i2, i3)] = any;
        }
  return g;
}

// The two words of a halfsuper, which assertions can print
static Vector<uint64_t,2> words(const halfsuper_t h) { return vec(uint64_t(h.s.x[0]), uint64_t(h.s.x[1])); }

// Every singleton, every pair of singletons, then random words of several densities
template<class F> static void for_inputs(F&& f) {
  for (const int i : range(128)) {
    f(halfsuper_t::singleton(uint8_t(i)));
    for (const int j : range(i))
      f(halfsuper_t::singleton(uint8_t(i)) | halfsuper_t::singleton(uint8_t(j)));
  }
  Random random(8128);
  for (const int density : range(4))
    for (const int t __attribute__((unused)) : range(10000)) {
      uint64_t w[2];
      for (auto& x : w) {
        x = random.bits<uint64_t>();
        for (const int k __attribute__((unused)) : range(density))
          x &= random.bits<uint64_t>();  // Sparser
      }
      f(halfsuper_t(w[0], w[1]));
      f(~halfsuper_t(w[0], w[1]));  // Denser
    }
}

TEST(halfsuper, representation) {
  for_inputs([](const halfsuper_t h) {
    // to_full and from_full are inverses, and the full set has only bits of the given parity
    for (const bool parity : {false, true}) {
      const auto f = to_full(h, parity);
      PENTAGO_ASSERT_EQ(words(from_full(f, parity)), words(h));
      for (const int r : range(256))
        if (f[r]) PENTAGO_ASSERT_EQ((r ^ r>>2 ^ r>>4 ^ r>>6) & 1, parity);
    }
  });
}

TEST(halfsuper, rmax) {
  int count = 0;
  for_inputs([&count](const halfsuper_t h) {
    for (const bool parity : {false, true}) {
      // rmax flips parity
      const auto expected = from_full(rmax_reference(to_full(h, parity)), !parity);
      PENTAGO_ASSERT_EQ(words(rmax(h)), words(expected));
    }
    PENTAGO_ASSERT_EQ(words(rmax(h)), words(rmax_words(h.s.x[0], h.s.x[1])));
    count++;
  });
  slog("rmax matches the reference and the two word version on %d inputs", count);
}

TEST(halfsuper, operations) {
  Random random(496);
  for_inputs([&random](const halfsuper_t h) {
    const uint64_t a = h.s.x[0], b = h.s.x[1];
    const uint64_t c = random.bits<uint64_t>(), d = random.bits<uint64_t>();
    const halfsuper_t g(c, d);
    PENTAGO_ASSERT_EQ(words(~h), vec(~a, ~b));
    PENTAGO_ASSERT_EQ(words(h | g), vec(a | c, b | d));
    PENTAGO_ASSERT_EQ(words(h & g), vec(a & c, b & d));
    PENTAGO_ASSERT_EQ(words(h ^ g), vec(a ^ c, b ^ d));
    auto x = h; x |= g; PENTAGO_ASSERT_EQ(words(x), vec(a | c, b | d));
    x = h; x &= g; PENTAGO_ASSERT_EQ(words(x), vec(a & c, b & d));
    x = h; x ^= g; PENTAGO_ASSERT_EQ(words(x), vec(a ^ c, b ^ d));
    PENTAGO_ASSERT_EQ(bool(h), (a | b) != 0);
    PENTAGO_ASSERT_EQ(h == g, a == c && b == d);
    PENTAGO_ASSERT_EQ(h != h, false);
    PENTAGO_ASSERT_EQ(popcount(h), popcount(a) + popcount(b));
    for (const int r : range(256))
      PENTAGO_ASSERT_EQ(h[uint8_t(r)], bool((r & 64 ? b : a) >> (r & 63) & 1));
  });
}

TEST(halfsuper, singletons) {
  ASSERT_FALSE(bool(halfsuper_t(0)));
  PENTAGO_ASSERT_EQ(popcount(halfsuper_t(0)), 0);
  PENTAGO_ASSERT_EQ(popcount(~halfsuper_t(0)), 128);
  for (const int r : range(256)) {
    const auto h = halfsuper_t::singleton(uint8_t(r));
    PENTAGO_ASSERT_EQ(popcount(h), 1);
    PENTAGO_ASSERT_EQ(h.s.x[r >> 6 & 1], uint64_t(1) << (r & 63));
    PENTAGO_ASSERT_EQ(h.s.x[~r >> 6 & 1], uint64_t(0));
    for (const int q : range(256))
      PENTAGO_ASSERT_EQ(h[uint8_t(q)], (q & 127) == (r & 127));
  }
  for (const int a : range(2))
    for (const int b : range(4))
      for (const int c : range(4))
        for (const int d : range(4)) {
          const auto h = halfsuper_t::singleton(a, b, c, d);
          PENTAGO_ASSERT_EQ(words(h), words(halfsuper_t::singleton(uint8_t(a + 2*b + 8*c + 32*d))));
          ASSERT_TRUE(h(a, b, c, d));
          PENTAGO_ASSERT_EQ(popcount(h), 1);
        }
}

}  // namespace
}  // namespace pentago
