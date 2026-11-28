// Operations on functions from rotations to scores
//
// A super_t encodes a subset of the rotation group G = Z_4^4, or equivalently a function
// from G to {0,1}.  Typically, this means the set of rotations for which one player or another
// wins.  Since |G| = 4^4 = 256, one super_t packs into one 256 bit vector (see utility/simd.h):
// one register with AVX2, or two 128 bit ones with SSE, Neon, or wasm SIMD.  Packing these bits
// together lets us compute the values of 256 different boards in parallel.
//
// There are two key interesting routines in this file: super_wins and rmax.  super_wins uses
// lookup tables to map a board side (the positions of one side's stones) into the rotations
// for which that player has five in a row.  rmax simulates branching over rotation by choosing
// the best possible single move rotation separately for each of the 256 bits.  Specifically,
// if R is the set of single move rotations, we have
//
//   f : G -> {0,1}
//   rmax(f)(a) = max_{b in R} f(a+b)
//
// If you think the bit twiddling code in this file is complicated, look at base/symmetry.cpp.
#pragma once

#include "board.h"
#include "../utility/endian.h"
#include "../utility/popcount.h"
#include "../utility/simd.h"
#include "../utility/vector.h"
#include "../utility/zero.h"
namespace pentago {

// A subset of the rotation group Z_4^4 represented as a 256 bit mask.
// A rotation by (i0,i1,i2,i3) of quadrants 0,1,2,3 corresponds to bit i0+4*(i1+4*(i2+4*i3))
struct super_t {
  // Rotation r is bit r%64 of lane r/64.  The vector is 16 byte aligned, the layout super_t had as
  // two __m128i.
  u64x4 v;

  super_t() = default;

  // Zero-only constructor
  super_t(zero*) : v{} {}

  explicit super_t(const u64x4 v) : v(v) {}

  super_t(uint64_t a, uint64_t b, uint64_t c, uint64_t d) : v{a, b, c, d} {}

  static super_t identity() {
    return super_t(1,0,0,0);
  }

  explicit operator bool() const { return any(v); }

  super_t operator~() const { return super_t(~v); }
  super_t operator|(super_t s) const { return super_t(v|s.v); }
  super_t operator&(super_t s) const { return super_t(v&s.v); }
  super_t operator^(super_t s) const { return super_t(v^s.v); }
  super_t operator|=(super_t s) { v |= s.v; return *this; }
  super_t operator&=(super_t s) { v &= s.v; return *this; }
  super_t operator^=(super_t s) { v ^= s.v; return *this; }

  // Do not use the following functions in performance critical code

  bool operator()(uint8_t r) const {
    return v[r>>6] >> (r&63) & 1;
  }

  bool parity() const {
    return popcount(v) & 1;
  }

  // Representation independent functions follow.

  bool operator==(super_t s) const {
    return !(*this^s);
  }

  bool operator!=(super_t s) const {
    return bool(*this^s);
  }

  // Do not use the following functions in performance critical code

  bool operator()(int i0, int i1, int i2, int i3) const {
    return (*this)((i0&3)+4*((i1&3)+4*((i2&3)+4*(i3&3))));
  }

  bool operator()(const Vector<int,4>& r) const {
    return (*this)(r[0], r[1], r[2], r[3]);
  }

  template<class I> bool operator[](const I& i) const {
    return operator()(i);
  }

  static super_t singleton(uint8_t r) {
    const uint8_t hi = r>>6;
    const uint64_t chunk = (uint64_t)1<<(r&63);
    return super_t(hi==0?chunk:0,hi==1?chunk:0,hi==2?chunk:0,hi==3?chunk:0);
  }

  static super_t singleton(int i0, int i1, int i2, int i3) {
    return singleton((i0&3)+4*((i1&3)+4*((i2&3)+4*(i3&3))));
  }

  static super_t singleton(Vector<int,4> r) {
    return singleton(r[0], r[1], r[2], r[3]);
  }
};

// Which rotations we know about, and whether each is a win or loss.
struct superinfo_t {
  super_t known; // Which rotations we know about
  super_t wins; // The set of known wins.  We maintain the invariant that !(wins&~known)

  superinfo_t() {}

  // Zero-only constructor
  superinfo_t(zero*)
    : known(0), wins(0) {}

  superinfo_t(super_t known, super_t wins)
    : known(known), wins(wins) {}

  // Check the invariant
  bool valid() {
    return !(wins&~known);
  }
};

// rmax(f)(a) = max_{b in R} f(a+b)
static inline super_t rmax(super_t f) __attribute__((const)); // Definition below

// Given a single side, compute all rotations which yield five in a row
super_t super_wins(side_t side) __attribute__((const));

// Do not use in performance critical code
extern const Vector<int,4> single_rotations[8];

uint8_t first(super_t s);

int popcount(super_t s);

// Rotations of quadrants 0 and 1 move bits within 16 bit lanes, those of quadrant 2 move 16 bit chunks
// within 64 bit lanes, and those of quadrant 3 move whole 64 bit lanes.  About 30 ops with AVX2, against
// 76 for the old two register SSE version, and twice that with 128 bit vectors.
static inline super_t rmax(const super_t f) {
  const u16x16 x = (u16x16)f.v;
  const u16x16 q0 = ((x << 1) & 0xeeee) | ((x >> 3) & 0x1111)                           // Rotate quadrant 0 left
                  | ((x >> 1) & 0x7777) | ((x << 3) & 0x8888),                          // Rotate quadrant 0 right
               q1 = (x << 4) | (x >> 12) | (x >> 4) | (x << 12),                        // Rotate quadrant 1 left and right
               q2 = __builtin_shufflevector(x, x, 3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14)   // Quadrant 2 left
                  | __builtin_shufflevector(x, x, 1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12);  // Quadrant 2 right
  const u64x4 q3 = __builtin_shufflevector(f.v, f.v, 3, 0, 1, 2) | __builtin_shufflevector(f.v, f.v, 1, 2, 3, 0);
  return super_t((u64x4)(q0 | q1 | q2) | q3);
}


#ifndef __wasm__
super_t random_super(Random& random);

std::ostream& operator<<(std::ostream& output, super_t s);
std::ostream& operator<<(std::ostream& output, superinfo_t s);

uint64_t super_popcount(NdArray<const super_t> data);
NdArray<int> super_popcounts(NdArray<const super_t> data);
Array<super_t> random_supers(const uint128_t key, const int size);

template<int d> Array<super_t,d> random_supers(const uint128_t key, const Vector<int,d> shape) {
  return random_supers(key, shape.product()).reshape_own(shape);
}
#endif  // !__wasm__

}  // namespace pentago
