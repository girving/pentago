// Portable SIMD on GCC/clang vector extensions
//
// One source lowers to SSE/AVX2 on x86 (whatever -march=native provides), Neon on arm64, and wasm
// SIMD (clang -msimd128).  The vector types below already provide elementwise & | ^ ~ + - * and
// shifts (by a scalar or per lane), comparisons giving 0 or -1 lanes of the same width (usable in ?:
// selects), lane access v[i], and bit casts between types of one size with C casts.  Constant
// shuffles are __builtin_shufflevector (clang, GCC 12+), whose indices are in memory order, lane 0
// first, unlike the reversed _MM_SHUFFLE.  The helpers here cover what the extensions can't express,
// each with its per-target code in one place, so code using them needs no #if.
//
// Types wider than 128 bits are one register with AVX2 and are split into 128 bit halves elsewhere.
// All types are aligned to 16 bytes only, so structs holding them keep the layout they had as pairs
// of __m128i, and like __m128i they may alias other types.
//
// Where an original AVX2 loop chose a particular instruction (see the SIMD notes in CLAUDE.md), the
// helper's AVX2 branch keeps it, so x86 code generation doesn't regress.  Selection is at compile
// time only: no runtime dispatch and no target attributes.  Defining PENTAGO_FORCE_SCALAR forces the
// generic branches, which simd_scalar_test uses to check them against the others.
#pragma once

#ifndef __METAL_VERSION__

#include <stdint.h>

#if defined(PENTAGO_FORCE_SCALAR)
#define PENTAGO_NEON 0
#define PENTAGO_WASM_SIMD 0
#define PENTAGO_SSE4 0
#define PENTAGO_AVX2 0
#elif defined(__ARM_NEON)
#define PENTAGO_NEON 1
#define PENTAGO_WASM_SIMD 0
#define PENTAGO_SSE4 0
#define PENTAGO_AVX2 0
#include <arm_neon.h>
#elif defined(__wasm_simd128__)
#define PENTAGO_NEON 0
#define PENTAGO_WASM_SIMD 1
#define PENTAGO_SSE4 0
#define PENTAGO_AVX2 0
#include <wasm_simd128.h>
#elif defined(__SSE4_1__)
#define PENTAGO_NEON 0
#define PENTAGO_WASM_SIMD 0
#define PENTAGO_SSE4 1
#ifdef __AVX2__
#define PENTAGO_AVX2 1
#else
#define PENTAGO_AVX2 0
#endif
#include <immintrin.h>
#else
#define PENTAGO_NEON 0
#define PENTAGO_WASM_SIMD 0
#define PENTAGO_SSE4 0
#define PENTAGO_AVX2 0
#endif

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "simd.h assumes little endian lane order"
#endif

namespace pentago {

// Which branches the helpers take, for logs
static inline const char* simd_name() {
  return PENTAGO_AVX2 ? "avx2" : PENTAGO_SSE4 ? "sse4" : PENTAGO_NEON ? "neon" : PENTAGO_WASM_SIMD ? "wasm" : "scalar";
}

// 128 bit types are naturally aligned to 16 bytes.  Spelling out aligned(16) before may_alias on them
// crashes GCC 16 on arm64 (aarch64_function_arg_alignment), so only the wider types say it.
#define PENTAGO_VECTOR(name, T) typedef T name __attribute__((vector_size(16), may_alias));
#define PENTAGO_WIDE_VECTOR(name, T, bytes) typedef T name __attribute__((vector_size(bytes), aligned(16), may_alias));
PENTAGO_VECTOR(u8x16, uint8_t)
PENTAGO_VECTOR(u16x8, uint16_t)
PENTAGO_VECTOR(u32x4, uint32_t)
PENTAGO_VECTOR(u64x2, uint64_t)
PENTAGO_VECTOR(i8x16, int8_t)
PENTAGO_VECTOR(i16x8, int16_t)
PENTAGO_VECTOR(i32x4, int32_t)
PENTAGO_VECTOR(i64x2, int64_t)
PENTAGO_WIDE_VECTOR(u8x32, uint8_t, 32)
PENTAGO_WIDE_VECTOR(u16x16, uint16_t, 32)
PENTAGO_WIDE_VECTOR(u32x8, uint32_t, 32)
PENTAGO_WIDE_VECTOR(u64x4, uint64_t, 32)
PENTAGO_WIDE_VECTOR(i16x16, int16_t, 32)
PENTAGO_WIDE_VECTOR(i32x8, int32_t, 32)
PENTAGO_WIDE_VECTOR(i64x4, int64_t, 32)
PENTAGO_WIDE_VECTOR(u64x8, uint64_t, 64)
PENTAGO_WIDE_VECTOR(i64x8, int64_t, 64)
#undef PENTAGO_VECTOR
#undef PENTAGO_WIDE_VECTOR
static_assert(alignof(u64x2) == 16 && alignof(u64x4) == 16 && alignof(u64x8) == 16 && alignof(i64x8) == 16, "");

// Half width types, for narrowing results
typedef uint8_t u8x8 __attribute__((vector_size(8), aligned(8), may_alias));

// The lane type, through a struct since GCC can't mangle typeof in a template signature
template<class V> struct lane_type { typedef __typeof__(V{}[0]) type; };
template<class V> using lane_t = typename lane_type<V>::type;

// Unaligned loads and stores
template<class V> static inline V load(const void* p) { V v; __builtin_memcpy(&v, p, sizeof(V)); return v; }
template<class V> static inline void store(void* p, const V v) { __builtin_memcpy(p, &v, sizeof(V)); }

// Every lane x
template<class V> static inline V splat(const lane_t<V> x) { return V{} + x; }

// The generic helpers below accept only vector types of 16 bytes or more, so they never join the
// overload sets of popcount and friends for scalars and structs: comparing vectors gives a vector of
// the same size, while comparing anything else gives a bool or fails.
template<bool c> struct simd_enable_if {};
template<> struct simd_enable_if<true> { typedef int type; };
#define PENTAGO_IF_VECTOR(V) typename simd_enable_if<sizeof(V{} == V{}) == sizeof(V) && sizeof(V) % 16 == 0>::type = 0

// The 16 byte chunks of a wider vector, or-ed together
template<class V, PENTAGO_IF_VECTOR(V)> static inline u64x2 or128(const V v) {
  u64x2 r = load<u64x2>(&v);
  for (int i = 16; i < int(sizeof(V)); i += 16)
    r |= load<u64x2>((const char*)&v + i);
  return r;
}

// Is any bit set?
template<class V, PENTAGO_IF_VECTOR(V)> static inline bool any(const V v) {
#if PENTAGO_AVX2
  if constexpr (sizeof(V) == 32) return !_mm256_testz_si256((__m256i)v, (__m256i)v);
#endif
  const u64x2 w = or128(v);
#if PENTAGO_NEON
  return vmaxvq_u32((uint32x4_t)w) != 0;
#elif PENTAGO_WASM_SIMD
  return wasm_v128_any_true((v128_t)w);
#elif PENTAGO_SSE4
  return !_mm_testz_si128((__m128i)w, (__m128i)w);
#else
  return (w[0] | w[1]) != 0;
#endif
}

template<class V, PENTAGO_IF_VECTOR(V)> static inline bool is_zero(const V v) { return !any(v); }

// Per byte popcount.  Clang 19+ has __builtin_elementwise_popcount, but Ubuntu 24.04 ships clang 18
// and GCC has no equivalent, so spell out the instruction where we know it: cnt on Neon, i8x16.popcnt
// on wasm, and on x86 two pshufb nibble lookups (what clang emits short of AVX512 BITALG).
static inline u8x16 popcount8(const u8x16 v) {
#if PENTAGO_NEON
  return (u8x16)vcntq_u8((uint8x16_t)v);
#elif PENTAGO_WASM_SIMD
  return (u8x16)wasm_i8x16_popcnt((v128_t)v);
#elif PENTAGO_SSE4
  const __m128i nibbles = _mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
  return (u8x16)_mm_shuffle_epi8(nibbles, (__m128i)(v & 15)) + (u8x16)_mm_shuffle_epi8(nibbles, (__m128i)(v >> 4));
#else
  const u8x16 a = v - ((v >> 1) & 0x55);
  const u8x16 b = (a & 0x33) + ((a >> 2) & 0x33);
  return (b + (b >> 4)) & 15;
#endif
}

// Number of set bits in the whole vector
template<class V, PENTAGO_IF_VECTOR(V)> static inline int popcount(const V v) {
#if PENTAGO_NEON
  // Byte counts are at most 8, so up to 31 of them sum in a byte
  static_assert(sizeof(V) <= 16 * 31);
  uint8x16_t c = vcntq_u8(load<uint8x16_t>(&v));
  for (int i = 16; i < int(sizeof(V)); i += 16)
    c = vaddq_u8(c, vcntq_u8(load<uint8x16_t>((const char*)&v + i)));
  return vaddlvq_u8(c);
#else
  // Scalar popcount is one instruction on x86 and wasm
  int n = 0;
  for (int i = 0; i < int(sizeof(V)); i += 8)
    n += __builtin_popcountll(load<uint64_t>((const char*)&v + i));
  return n;
#endif
}

// table[index[i]] for each byte.  Indices must be below 16.
static inline u8x16 swizzle(const u8x16 table, const u8x16 index) {
#if PENTAGO_NEON
  return (u8x16)vqtbl1q_u8((uint8x16_t)table, (uint8x16_t)index);
#elif PENTAGO_WASM_SIMD
  return (u8x16)wasm_i8x16_swizzle((v128_t)table, (v128_t)index);
#elif PENTAGO_SSE4
  return (u8x16)_mm_shuffle_epi8((__m128i)table, (__m128i)index);
#else
  u8x16 r;
  for (int i = 0; i < 16; i++) r[i] = table[index[i]];
  return r;
#endif
}

// Is every byte nonzero?
static inline bool all_nonzero(const u8x16 v) {
#if PENTAGO_NEON
  return vminvq_u8((uint8x16_t)v) != 0;
#elif PENTAGO_WASM_SIMD
  return wasm_i8x16_all_true((v128_t)v);
#else
  return is_zero((u8x16)(v == 0));
#endif
}

// Lanes 0 to 7 and 8 to 15, sign extended
static inline i16x8 widen_lo(const i8x16 v) {
#if PENTAGO_NEON
  return (i16x8)vmovl_s8(vget_low_s8((int8x16_t)v));
#elif PENTAGO_WASM_SIMD
  return (i16x8)wasm_i16x8_extend_low_i8x16((v128_t)v);
#elif PENTAGO_SSE4
  return (i16x8)_mm_cvtepi8_epi16((__m128i)v);
#else
  return (i16x8)__builtin_shufflevector(v, v, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7) >> 8;
#endif
}
static inline i16x8 widen_hi(const i8x16 v) {
#if PENTAGO_NEON
  return (i16x8)vmovl_high_s8((int8x16_t)v);
#elif PENTAGO_WASM_SIMD
  return (i16x8)wasm_i16x8_extend_high_i8x16((v128_t)v);
#else
  return (i16x8)__builtin_shufflevector(v, v, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15) >> 8;
#endif
}

// Sums of signed bytes, clamped to [-128, 127]
static inline u8x16 add_saturate(const u8x16 a, const u8x16 b) {
#if PENTAGO_NEON
  return (u8x16)vqaddq_s8((int8x16_t)a, (int8x16_t)b);
#elif PENTAGO_WASM_SIMD
  return (u8x16)wasm_i8x16_add_sat((v128_t)a, (v128_t)b);
#elif PENTAGO_SSE4
  return (u8x16)_mm_adds_epi8((__m128i)a, (__m128i)b);
#else
  // If the sum's sign differs from both arguments', clamp towards theirs
  const u8x16 s = a + b, over = (u8x16)((i8x16)((s ^ a) & (s ^ b)) < 0);
  return (s & ~over) | ((127 + (a >> 7)) & over);
#endif
}

// Lanes of lo then hi, clamped to signed bytes
static inline u8x16 narrow_saturate(const i16x8 lo, const i16x8 hi) {
#if PENTAGO_NEON
  return (u8x16)vcombine_s8(vqmovn_s16((int16x8_t)lo), vqmovn_s16((int16x8_t)hi));
#elif PENTAGO_WASM_SIMD
  return (u8x16)wasm_i8x16_narrow_i16x8((v128_t)lo, (v128_t)hi);
#elif PENTAGO_SSE4
  return (u8x16)_mm_packs_epi16((__m128i)lo, (__m128i)hi);
#else
  u8x16 r;
  for (int i = 0; i < 16; i++) {
    const int x = i < 8 ? lo[i] : hi[i - 8];
    r[i] = uint8_t(x < -128 ? -128 : x > 127 ? 127 : x);
  }
  return r;
#endif
}

// Spread consecutive bits of a stream over the set bits of mask, lowest first: pdep on 128 bits.
// The bits start at bit pos of p, which must be readable for 17 bytes past byte pos / 8.
static inline u64x2 deposit(const uint8_t* p, const uint64_t pos, const u64x2 mask) {
  // The stream's next 128 bits.  Lanes of the second load start 8 bits later, so they supply the top bits.
  const int shift = pos & 7;
  p += pos >> 3;
  const u8x16 bits = (u8x16)(load<u64x2>(p) >> shift | load<u64x2>(p + 1) << (8 - shift));
  // Each byte of mask starts reading after the set bits of the bytes below it
  const u8x16 zero = {};
  u8x16 at = __builtin_shufflevector(zero, popcount8((u8x16)mask), 0, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30);
  at += (u8x16)((u64x2)at << 8);
  at += (u8x16)((u64x2)at << 16);
  at += (u8x16)((u64x2)at << 32);
  at += __builtin_shufflevector(zero, at, 0, 0, 0, 0, 0, 0, 0, 0, 23, 23, 23, 23, 23, 23, 23, 23);
  // Peel off the lowest remaining bit of every byte.  Few bytes of a sparse mask have more than three.
  const u8x16 power = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  u8x16 left = (u8x16)mask, r = zero;
  const auto peel = [&]() __attribute__((always_inline)) {
    const u8x16 low = left & -left;
    r |= low & (u8x16)((swizzle(bits, at >> 3 & 15) & swizzle(power, at & 7)) != 0);
    left ^= low;
    at += 1;
  };
  peel(); peel(); peel();
  while (__builtin_expect(any(left), 0)) peel();
  return (u64x2)r;
}

// Smallest lane.  Clang has a builtin; GCC gets a tree of pairwise lane minimums
static inline uint8_t min_lane(u8x16 v) {
#if PENTAGO_NEON
  return vminvq_u8((uint8x16_t)v);
#elif __has_builtin(__builtin_reduce_min)
  return __builtin_reduce_min(v);
#else
  v = v < __builtin_shufflevector(v, v, 8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15) ? v
    : __builtin_shufflevector(v, v, 8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15);
  v = v < __builtin_shufflevector(v, v, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7) ? v
    : __builtin_shufflevector(v, v, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7);
  v = v < __builtin_shufflevector(v, v, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3) ? v
    : __builtin_shufflevector(v, v, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3);
  return v[0] < v[1] ? v[0] : v[1];
#endif
}

// Sum of all lanes, which must be below 2^15 (AVX2 adds them as signed pairs)
static inline uint32_t sum_lanes(const u16x16 v) {
#if PENTAGO_AVX2
  const __m256i s32 = _mm256_madd_epi16((__m256i)v, _mm256_set1_epi16(1));
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
  return _mm_cvtsi128_si32(s);
#elif PENTAGO_NEON
  const u16x8 lo = __builtin_shufflevector(v, v, 0, 1, 2, 3, 4, 5, 6, 7),
              hi = __builtin_shufflevector(v, v, 8, 9, 10, 11, 12, 13, 14, 15);
  return vaddlvq_u16((uint16x8_t)lo) + vaddlvq_u16((uint16x8_t)hi);
#else
  uint32_t s = 0;
  for (int i = 0; i < 16; i++) s += v[i];
  return s;
#endif
}

// Bit i is set iff lane i of the mask is.  Mask lanes must be 0 or -1, as comparisons give.
static inline int bitmask(const i32x4 m) {
#if PENTAGO_NEON
  return vaddvq_u32(vandq_u32((uint32x4_t)m, uint32x4_t{1, 2, 4, 8}));
#elif PENTAGO_WASM_SIMD
  return wasm_i32x4_bitmask((v128_t)m);
#elif PENTAGO_SSE4
  return _mm_movemask_ps(_mm_castsi128_ps((__m128i)m));
#else
  return (m[0] & 1) | (m[1] & 2) | (m[2] & 4) | (m[3] & 8);
#endif
}

static inline int bitmask(const i32x8 m) {
#if PENTAGO_AVX2
  return _mm256_movemask_ps(_mm256_castsi256_ps((__m256i)m));
#else
  return bitmask(i32x4(__builtin_shufflevector(m, m, 0, 1, 2, 3)))
       | bitmask(i32x4(__builtin_shufflevector(m, m, 4, 5, 6, 7))) << 4;
#endif
}

// Lane i of v, for a variable i.  AVX2 permutes it to lane 0 rather than spilling v to memory.
static inline uint32_t extract(const u32x8 v, const int i) {
#if PENTAGO_AVX2
  return _mm256_cvtsi256_si32(_mm256_permutevar8x32_epi32((__m256i)v, _mm256_set1_epi32(i)));
#else
  return v[i];
#endif
}

// High halves of the double width lane products
static inline u16x16 mulhi(const u16x16 a, const u16x16 b) {
#if PENTAGO_AVX2
  return (u16x16)_mm256_mulhi_epu16((__m256i)a, (__m256i)b);
#elif PENTAGO_NEON
  const auto half = [](const uint16x8_t a, const uint16x8_t b) {
    return vuzp2q_u16(vreinterpretq_u16_u32(vmull_u16(vget_low_u16(a), vget_low_u16(b))),
                      vreinterpretq_u16_u32(vmull_high_u16(a, b)));
  };
  const uint16x8_t lo = half(load<uint16x8_t>(&a), load<uint16x8_t>(&b)),
                   hi = half(load<uint16x8_t>((const char*)&a + 16), load<uint16x8_t>((const char*)&b + 16));
  return (u16x16)__builtin_shufflevector((u16x8)lo, (u16x8)hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#else
  typedef uint32_t w32x16 __attribute__((vector_size(64)));
  return __builtin_convertvector((__builtin_convertvector(a, w32x16) * __builtin_convertvector(b, w32x16)) >> 16, u16x16);
#endif
}

static inline u32x8 mulhi(const u32x8 a, const u32x8 b) {
#if PENTAGO_AVX2
  const __m256i x = (__m256i)a, y = (__m256i)b;
  const __m256i lo = _mm256_mul_epu32(x, y);
  const __m256i hi = _mm256_mul_epu32(_mm256_srli_epi64(x, 32), _mm256_srli_epi64(y, 32));
  return (u32x8)_mm256_or_si256(_mm256_srli_epi64(lo, 32),
                                _mm256_and_si256(hi, _mm256_set1_epi64x(int64_t(0xffffffff00000000LL))));
#elif PENTAGO_NEON
  const auto half = [](const uint32x4_t a, const uint32x4_t b) {
    return vuzp2q_u32(vreinterpretq_u32_u64(vmull_u32(vget_low_u32(a), vget_low_u32(b))),
                      vreinterpretq_u32_u64(vmull_high_u32(a, b)));
  };
  const uint32x4_t lo = half(load<uint32x4_t>(&a), load<uint32x4_t>(&b)),
                   hi = half(load<uint32x4_t>((const char*)&a + 16), load<uint32x4_t>((const char*)&b + 16));
  return (u32x8)__builtin_shufflevector((u32x4)lo, (u32x4)hi, 0, 1, 2, 3, 4, 5, 6, 7);
#else
  typedef uint64_t w64x8 __attribute__((vector_size(64)));
  return __builtin_convertvector((__builtin_convertvector(a, w64x8) * __builtin_convertvector(b, w64x8)) >> 32, u32x8);
#endif
}

// A table of three values looked up by eight indices in {0, 1, 2}.  AVX2 does one permutevar8x32
// on the table repeated in both halves (faster there than compares and blends); elsewhere it is two
// compares and selects.
struct table3_t {
  u32x8 t;  // {a, b, c, 0, a, b, c, 0}

  table3_t(const uint32_t a, const uint32_t b, const uint32_t c) : t{a, b, c, 0, a, b, c, 0} {}

  u32x8 operator()(const u32x8 i) const {
#if PENTAGO_AVX2
    return (u32x8)_mm256_permutevar8x32_epi32((__m256i)t, (__m256i)i);
#else
    return i == 0 ? splat<u32x8>(t[0]) : i == 1 ? splat<u32x8>(t[1]) : splat<u32x8>(t[2]);
#endif
  }
};

// Bytes to 16 bit lanes and back.  The lane order is target dependent (AVX2 interleaves within 128 bit
// halves, as unpack and pack do), but narrow(widen(x)) == x, and lanewise operations commute with both.
// narrow saturates like x86's packus: each lane, read as a signed 16 bit number, is clamped to [0, 255].
struct u16x16_pair { u16x16 lo, hi; };

static inline u16x16_pair widen(const u8x32 x) {
#if PENTAGO_AVX2
  return {(u16x16)_mm256_unpacklo_epi8((__m256i)x, _mm256_setzero_si256()),
          (u16x16)_mm256_unpackhi_epi8((__m256i)x, _mm256_setzero_si256())};
#else
  return {__builtin_convertvector(u8x16(__builtin_shufflevector(x, x, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)), u16x16),
          __builtin_convertvector(u8x16(__builtin_shufflevector(x, x, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31)), u16x16)};
#endif
}

static inline u8x32 narrow(const u16x16 lo, const u16x16 hi) {
#if PENTAGO_AVX2
  return (u8x32)_mm256_packus_epi16((__m256i)lo, (__m256i)hi);
#else
  const auto clamp = [](const u16x16 x) {
    const i16x16 y = (i16x16)x, zero = {}, top = splat<i16x16>(255);
    return __builtin_convertvector(y < zero ? zero : y > top ? top : y, u8x16);
  };
  const u8x16 a = clamp(lo), b = clamp(hi);
  return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31);
#endif
}

// The low bytes of eight lanes, which must be at most 255
static inline u8x8 narrow8(const u32x8 x) {
#if PENTAGO_AVX2
  const __m128i p = _mm_packs_epi32(_mm256_castsi256_si128((__m256i)x), _mm256_extracti128_si256((__m256i)x, 1));
  const __m128i b = _mm_packus_epi16(p, p);
  return load<u8x8>(&b);
#else
  return __builtin_convertvector(x, u8x8);
#endif
}

#undef PENTAGO_IF_VECTOR
}  // namespace pentago
#endif  // !__METAL_VERSION__
