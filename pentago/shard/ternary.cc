// Flat array of ternary values, packed 5 per byte

#include "pentago/shard/ternary.h"
#include "pentago/utility/ceil_div.h"
#include "pentago/utility/debug.h"
#include "pentago/utility/range.h"
#include "pentago/utility/threefry.h"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstring>
namespace pentago {

using std::min;

// pow3[i] = 3^i
static const int pow3[5] = {1, 3, 9, 27, 81};

ternaries_t::ternaries_t()
    : size(0) {}

ternaries_t::ternaries_t(const uint64_t size)
    : size(size)
    , data(CHECK_CAST_INT(ceil_div(ceil_div(size, uint64_t(5)), uint64_t(8)))) {}

ternaries_t::~ternaries_t() {}

void ternaries_t::clear() {
  memset(data.data(), 0, data.size() * sizeof(uint64_t));
}

RawArray<uint8_t> ternaries_t::bytes() {
  return RawArray<uint8_t>(CHECK_CAST_INT(ceil_div(size, uint64_t(5))),
                           reinterpret_cast<uint8_t*>(data.data()));
}

RawArray<const uint8_t> ternaries_t::bytes() const {
  return RawArray<const uint8_t>(CHECK_CAST_INT(ceil_div(size, uint64_t(5))),
                                 reinterpret_cast<const uint8_t*>(data.data()));
}

int ternaries_t::operator[](const uint64_t i) const {
  assert(i < size);
  return bytes()[i / 5] / pow3[i % 5] % 3;
}

void ternaries_t::set(const uint64_t i, const int v) {
  assert(i < size && unsigned(v) < 3);
  const int byte = int(i / 5);
  const int pos = int(i % 5);
  auto& b = bytes()[byte];
  const int old = b / pow3[pos] % 3;
  b += uint8_t((v - old) * pow3[pos]);
}

void ternaries_t::atomic_set_from_zero(const uint64_t i, const int v) {
  assert(i < size && unsigned(v) < 3);
  auto* p = reinterpret_cast<std::atomic<uint8_t>*>(&bytes()[i / 5]);
  p->fetch_add(uint8_t(v * pow3[i % 5]), std::memory_order_relaxed);
}

// Count symbols 0 and 1 in packed bytes [data, data+n_bytes), 32 bytes at a time.
// Returns number of bytes processed (multiple of 32).
static int counts_simd(const uint8_t* data, const int n_bytes, uint64_t& c0, uint64_t& c1) {
  int i = 0;
  while (i + 32 <= n_bytes) {
    // Each lane gains at most 10 per 32 bytes, so 1000 steps stay below the 2^15 sum_lanes needs
    u16x16 acc0 = {}, acc1 = {};
    const int chunk_end = min(i + 32 * 1000, n_bytes & ~31);
    for (; i + 32 <= chunk_end; i += 32) {
      unpack_ternary(load<u8x32>(data + i), [&](const u16x16 rlo, const u16x16 rhi) {
        // Comparisons give -1 where true
        acc0 -= (u16x16)(rlo == u16x16{}) + (u16x16)(rhi == u16x16{});
        acc1 -= (u16x16)(rlo == splat<u16x16>(1)) + (u16x16)(rhi == splat<u16x16>(1));
      });
    }
    c0 += sum_lanes(acc0);
    c1 += sum_lanes(acc1);
  }
  return i;
}

Vector<uint64_t,3> ternaries_t::counts(const bool simd) const {
  const auto b = bytes();
  const int n_bytes = b.size();
  uint64_t c0 = 0, c1 = 0;
  int i = 0;

  if (simd)
    i = counts_simd(b.data(), n_bytes, c0, c1);

  // Scalar tail
  for (; i < n_bytes; i++) {
    int v = b[i];
    for (int d = 0; d < 5; d++) {
      if (v % 3 == 0) c0++;
      else if (v % 3 == 1) c1++;
      v /= 3;
    }
  }

  // Correct for padding in the last byte
  const uint64_t total_in_bytes = uint64_t(n_bytes) * 5;
  const uint64_t c2 = total_in_bytes - c0 - c1;
  // Subtract counts from padding positions (always 0)
  const int padding = int(total_in_bytes - size);
  return vec(c0 - padding, c1, c2);
}

void ternaries_t::fill_random(const uint128_t key, const Vector<uint16_t,2> thresholds) {
  // Each threefry(key, counter) gives 128 bits = 8 uint16 random values.
  // Each uint16 r maps to: r < thresholds[0] → 0, r < thresholds[1] → 1, else → 2.
  // 8 symbols are packed into bytes via ternary_writer_t.
  ternary_writer_t writer(*this);
  const uint64_t n = size;
  uint64_t counter = 0;
  for (uint64_t i = 0; i < n; i += 8) {
    const uint128_t h = threefry(key, counter++);
    const int count = int(min(uint64_t(8), n - i));
    for (int j = 0; j < count; j++) {
      const uint16_t r = uint16_t(h >> (16 * j));
      writer.put(r < thresholds[0] ? 0 : r < thresholds[1] ? 1 : 2);
    }
  }
  writer.flush();
}

static void unpack5(const uint8_t byte, int out[5]) {
  int v = byte;
  for (int i = 0; i < 5; i++) { out[i] = v % 3; v /= 3; }
}

static uint8_t pack5(const int in[5]) {
  return uint8_t(in[0] + 3*(in[1] + 3*(in[2] + 3*(in[3] + 3*in[4]))));
}

ternary_reader_t::ternary_reader_t(const ternaries_t& t)
    : ptr(t.bytes().data())
    , end(ptr + t.bytes().size())
    , pos(5) {}

int ternary_reader_t::next() {
  if (pos >= 5) {
    unpack5(ptr < end ? *ptr++ : 0, buf);
    pos = 0;
  }
  return buf[pos++];
}

ternary_writer_t::ternary_writer_t(ternaries_t& t)
    : ptr(t.bytes().data())
    , pos(0) {
  for (int i = 0; i < 5; i++) buf[i] = 0;
}

void ternary_writer_t::put(const int v) {
  assert(unsigned(v) < 3);
  buf[pos++] = v;
  if (pos >= 5) {
    *ptr++ = pack5(buf);
    pos = 0;
  }
}

void ternary_writer_t::flush() {
  if (pos > 0) {
    for (int i = pos; i < 5; i++) buf[i] = 0;
    *ptr++ = pack5(buf);
    pos = 0;
  }
}

}  // namespace pentago
