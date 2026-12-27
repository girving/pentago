// Multidimensional superscore filtering to precondition compression
//
// The results of endgame computation come in the form of myriad Vector<super_t,2>'s,
// where the two super_t's give the rotations for which black and white win.  Since
// black and white can't both win, there is significant redundancy in this representation.
// To make the redundancy easier for zlib or lzma compression to detect, we interleave
// the bits of the two super_t's together as a filtering step.  This cuts the final size
// by 10% or so, as measured by filter-test (a Python script deleted in 2026-12).
//
// The rest of this file consists of failed experiments.
#pragma once

#include "pentago/base/superscore.h"
namespace pentago {

// Most code should use these

void interleave(RawArray<Vector<super_t,2>> data);
void uninterleave(RawArray<Vector<super_t,2>> data);
#ifndef __wasm__
Array<uint8_t> compact(Array<Vector<super_t,2>> src);
Array<Vector<super_t,2>> uncompact(Array<const uint8_t> src);
void wavelet_transform(RawArray<Vector<super_t,2>,4> data);
void wavelet_untransform(RawArray<Vector<super_t,2>,4> data);
#endif  // !__wasm__

// For inline use in loops elsewhere, here are the interleave primitives

// Bit i of the low 32 bits of each 64 bit lane, moved to bit 2i
static inline u64x4 expand_bits(u64x4 a) {
  a = (a|a<<16) &0x0000ffff0000ffff;
  a = (a|a<<8)  &0x00ff00ff00ff00ff;
  a = (a|a<<4)  &0x0f0f0f0f0f0f0f0f;
  a = (a|a<<2)  &0x3333333333333333;
  a = (a|a<<1)  &0x5555555555555555;
  return a;
}

// The even bits of each 64 bit lane, contracted into its low 32 bits
static inline u64x4 contract_bits(u64x4 a) {
  a &= 0x5555555555555555;
  a = (a|a>>1)  &0x3333333333333333;
  a = (a|a>>2)  &0x0f0f0f0f0f0f0f0f;
  a = (a|a>>4)  &0x00ff00ff00ff00ff;
  a = (a|a>>8)  &0x0000ffff0000ffff;
  a = (a|a>>16) &0x00000000ffffffff;
  return a;
}

// Bit k of s[0] goes to bit 2k%256 of result k/128, and bit k of s[1] to the bit after it
static inline Vector<super_t,2> interleave_super(const Vector<super_t,2>& s) {
  typedef uint32_t u32x4_ __attribute__((vector_size(16)));
  // Each 32 bit half of an input lane, zero extended to a 64 bit lane: the low halves of the inputs'
  // lanes 0 and 1 are result 0, and of lanes 2 and 3 are result 1
  const auto half = [](const super_t x, const int h) {
    const u32x8 w = (u32x8)x.v;
    return expand_bits(h ? __builtin_convertvector(u32x4_(__builtin_shufflevector(w, w, 4, 5, 6, 7)), u64x4)
                         : __builtin_convertvector(u32x4_(__builtin_shufflevector(w, w, 0, 1, 2, 3)), u64x4));
  };
  return Vector<super_t,2>(super_t(half(s[0], 0) | half(s[1], 0) << 1),
                           super_t(half(s[0], 1) | half(s[1], 1) << 1));
}

static inline Vector<super_t,2> uninterleave_super(const Vector<super_t,2>& s) {
  typedef uint32_t u32x4_ __attribute__((vector_size(16)));
  // The contracted lanes of s[0] and s[1] (starting from bit b) packed into 32 bit halves
  const auto merge = [](const u64x4 a, const u64x4 b) {
    const u32x4_ x = __builtin_convertvector(contract_bits(a), u32x4_),
                 y = __builtin_convertvector(contract_bits(b), u32x4_);
    return super_t((u64x4)__builtin_shufflevector(x, y, 0, 1, 2, 3, 4, 5, 6, 7));
  };
  return Vector<super_t,2>(merge(s[0].v, s[1].v), merge(s[0].v >> 1, s[1].v >> 1));
}

}
