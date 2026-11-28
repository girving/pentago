// Flat array of ternary values, packed 5 per byte (3^5 = 243 < 256)
#pragma once

#include "pentago/utility/array.h"
#include "pentago/utility/simd.h"
#include "pentago/utility/uint128.h"
#include "pentago/utility/vector.h"
namespace pentago {

struct ternaries_t {
  uint64_t size;               // number of ternary values
  Array<uint64_t> data;        // ceil(size/5) packed bytes, stored as uint64_t for alignment

  ternaries_t();
  explicit ternaries_t(const uint64_t size);
  ~ternaries_t();

  // Zero all values without reallocating
  void clear();

  int operator[](const uint64_t i) const;
  void set(const uint64_t i, const int v);

  // Atomically set a ternary value in a zero-initialized slot.
  // Precondition: the slot at position i must be zero.
  // Safe for concurrent writes to different positions (and even the same byte).
  void atomic_set_from_zero(const uint64_t i, const int v);

  // Count occurrences of each symbol.  simd = false forces the scalar loop, for tests.
  Vector<uint64_t,3> counts(const bool simd = true) const;

  // Fill with random ternary values using threefry.
  // Thresholds are uint16 cumulative: r < t[0] → 0, r < t[1] → 1, else → 2.
  void fill_random(const uint128_t key, const Vector<uint16_t,2> thresholds);

  // Raw byte view (length = ceil(size/5), backed by uint64_t array for alignment)
  RawArray<uint8_t> bytes();
  RawArray<const uint8_t> bytes() const;
};

// Sequential reader: unpacks 5 values at a time, avoiding per-element division
struct ternary_reader_t {
  const uint8_t* ptr;
  const uint8_t* end;
  int buf[5];
  int pos;

  explicit ternary_reader_t(const ternaries_t& t);
  int next();
};

// Sequential writer: packs 5 values at a time
struct ternary_writer_t {
  uint8_t* ptr;
  int buf[5];
  int pos;

  explicit ternary_writer_t(ternaries_t& t);
  void put(const int v);
  void flush();
};

// Unpack 32 ternary-packed bytes into 5 rounds of 32 digits each.  Calls f(lo, hi) for each of the 5
// digit positions, where lo and hi are 16 lanes of remainders in {0, 1, 2}, in widen's lane order
// (see utility/simd.h): narrow(lo, hi) restores byte order.  Division by 3 is a high product with
// 0x5556, exact for 16 bit numerators below 2^15.
template<class F>
static inline void unpack_ternary(const u8x32 raw, F&& f) {
  const u16x16 rcp3 = splat<u16x16>(0x5556);
  auto [lo, hi] = widen(raw);
  for (int d = 0; d < 5; d++) {
    const u16x16 qlo = mulhi(lo, rcp3), qhi = mulhi(hi, rcp3);
    f(lo - qlo * 3, hi - qhi * 3);
    lo = qlo;
    hi = qhi;
  }
}

}  // namespace pentago
