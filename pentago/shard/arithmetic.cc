// rANS (range Asymmetric Numeral Systems) coding of ternary arrays
//
// Format (version 2): 8 independent rANS coders with 32-bit state, concatenated.
// Uses power-of-2 total for division-free decode. 8-bit renormalization.
// Each stream's bytes are stored reversed (encoder writes LIFO, decoder reads FIFO).
// The SIMD path (utility/simd.h: AVX2, or Neon and other 128 bit targets as register pairs) processes
// all 8 lanes in parallel, and produces exactly the scalar path's bytes.

#include "pentago/shard/arithmetic.h"
#include "pentago/utility/debug.h"
#include "pentago/utility/endian.h"
#include "pentago/utility/range.h"
#include "pentago/utility/simd.h"
#include <algorithm>
#include <cassert>
#include <cstring>
namespace pentago {

using std::max;

static const int lanes = arithmetic_lanes;
static const int total_bits = 14;
static const uint32_t rans_total = 1 << total_bits;
static const uint32_t rans_lower = 1 << 23;

namespace {

struct rans_freq_t {
  uint32_t freq[3];
  uint32_t cum[3];       // {0, freq[0], freq[0]+freq[1]}
  uint32_t x_max[3];     // renormalize threshold per symbol
  uint32_t rcp[3];       // reciprocal magic (add-and-shift variant)
  uint32_t rcp_shift[3]; // shift for reciprocal
};

// Reciprocal for unsigned division by d >= 2, using the Hacker's Delight add-and-shift variant:
//   n / d == (mulhi(n, magic) + ((n - mulhi(n, magic)) >> 1)) >> shift, for n in [0, 2^31).
// For d <= 1, returns zeros (handled by fixup in the SIMD encoder).
static void compute_rcp(const uint32_t d, uint32_t& magic, uint32_t& shift) {
  if (d <= 1) { magic = 0; shift = 0; return; }
  int l = 0;
  while ((1ull << l) < d) l++;
  magic = uint32_t(((uint64_t(1) << (32 + l)) + d - 1) / d - (uint64_t(1) << 32));
  shift = l - 1;
}

}  // namespace

static rans_freq_t make_freq(const Vector<uint64_t,3> counts) {
  constexpr uint64_t max_total = numeric_limits<uint64_t>::max() / 0x3fff;
  const uint64_t sum = counts[0] + counts[1] + counts[2];
  GEODE_ASSERT(counts[0] <= sum && counts[1] <= sum && sum <= max_total);

  uint32_t f[3];
  if (sum) {
    for (int i = 0; i < 3; i++)
      f[i] = uint32_t(counts[i] * rans_total / sum);
    for (int i = 0; i < 3; i++)
      if (!f[i]) f[i] = 1;
    const int32_t adjust = int32_t(rans_total) - int32_t(f[0] + f[1] + f[2]);
    int largest = 0;
    if (f[1] > f[largest]) largest = 1;
    if (f[2] > f[largest]) largest = 2;
    GEODE_ASSERT(int32_t(f[largest]) + adjust >= 1);
    f[largest] += adjust;
  } else {
    f[0] = f[1] = f[2] = rans_total / 3;
    f[0] += rans_total - 3 * (rans_total / 3);
  }
  const uint32_t xm = (rans_lower >> total_bits) << 8;
  rans_freq_t tab = {{f[0], f[1], f[2]},
                     {0, f[0], f[0] + f[1]},
                     {xm * f[0], xm * f[1], xm * f[2]},
                     {}, {}};
  for (int i = 0; i < 3; i++)
    compute_rcp(f[i], tab.rcp[i], tab.rcp_shift[i]);
  return tab;
}

namespace {

// Scalar encode/decode

static void rans_put(uint32_t& state, const rans_freq_t& tab, const int sym,
                     uint8_t*& cursor) {
  assert(unsigned(sym) < 3);
  while (state >= tab.x_max[sym]) {
    *--cursor = state & 0xff;
    state >>= 8;
  }
  const uint32_t freq = tab.freq[sym];
  state = ((state / freq) << total_bits) + (state % freq) + tab.cum[sym];
}

static int rans_get(uint32_t& state, const rans_freq_t& tab,
                    const uint8_t*& ptr, const uint8_t* end) {
  const uint32_t slot = state & (rans_total - 1);
  const int sym = slot < tab.cum[1] ? 0 : slot < tab.cum[2] ? 1 : 2;
  state = tab.freq[sym] * (state >> total_bits) + slot - tab.cum[sym];
  while (state < rans_lower && ptr < end)
    state = (state << 8) | *ptr++;
  return sym;
}

static arithmetic_t concat_streams(const Vector<uint64_t,3> counts,
                                   const uint8_t* const ptrs[lanes],
                                   const int lengths[lanes]) {
  Vector<uint32_t,lanes> stream_lengths;
  uint64_t total_bytes = 0;
  for (int lane = 0; lane < lanes; lane++) {
    stream_lengths[lane] = lengths[lane];
    total_bytes += lengths[lane];
  }
  Array<uint8_t> output(CHECK_CAST_INT(total_bytes), uninit);
  int offset = 0;
  for (int lane = 0; lane < lanes; lane++) {
    memcpy(output.data() + offset, ptrs[lane], lengths[lane]);
    offset += lengths[lane];
  }
  return {2, counts, stream_lengths, output};
}

static arithmetic_t arithmetic_encode_simd(const ternaries_t data, const rans_freq_t& tab,
                                           const Vector<uint64_t,3> counts) {
  const uint64_t n = data.size;

  // Per-symbol lookup tables
  const table3_t freq_tab(tab.freq[0], tab.freq[1], tab.freq[2]);
  const table3_t cum_tab(tab.cum[0], tab.cum[1], tab.cum[2]);
  const table3_t rcp_tab(tab.rcp[0], tab.rcp[1], tab.rcp[2]);
  const table3_t shift_tab(tab.rcp_shift[0], tab.rcp_shift[1], tab.rcp_shift[2]);

  u32x8 state8 = splat<u32x8>(rans_lower);

  // Pre-allocate output buffers with cursors starting at the end.
  // Encoder writes backward (LIFO), producing forward-order bytes directly — no reverse needed.
  const int buf_capacity = int(n / lanes * 2) + 64;
  Array<uint8_t> buf_storage[lanes];
  uint8_t* cursors[lanes];
  for (int lane = 0; lane < lanes; lane++) {
    buf_storage[lane] = Array<uint8_t>(buf_capacity, uninit);
    cursors[lane] = buf_storage[lane].data() + buf_capacity;
  }
  auto finish = [&]() {
    const uint8_t* ptrs[lanes];
    int lengths[lanes];
    for (int lane = 0; lane < lanes; lane++) {
      ptrs[lane] = cursors[lane];
      lengths[lane] = int(buf_storage[lane].data() + buf_capacity - cursors[lane]);
    }
    return concat_streams(counts, ptrs, lengths);
  };

  // Handle tail (symbols not covered by 160-symbol batches)
  // 160 = 32 bytes * 5 digits = 20 groups of 8 lanes
  const int64_t batch = 32 * 5;  // 160 symbols per 32 byte unpack
  const int64_t full_batches = int64_t(n) / batch * batch;
  {
    uint32_t st[8];
    store(st, state8);
    for (int64_t i = int64_t(n) - 1; i >= full_batches; i--)
      rans_put(st[i % lanes], tab, data[i], cursors[i % lanes]);
    state8 = load<u32x8>(st);
  }

  // Main loop: unpack 160 symbols at a time, process 20 groups of 8.
  // Unpack ternary bytes into digit_buf[5][32], then gather symbols per group via precomputed offsets.
  alignas(32) uint8_t digit_buf[5 * 32];

  // Precompute gather offsets: group g, lane l → digit_buf[(s%5)*32 + s/5] where s = g*8+l
  uint8_t gather_off[20][8];
  for (int g = 0; g < 20; g++)
    for (int l = 0; l < lanes; l++) {
      const int s = g * lanes + l;
      gather_off[g][l] = uint8_t((s % 5) * 32 + s / 5);
    }

  for (int64_t batch_base = full_batches - batch; batch_base >= 0; batch_base -= batch) {
    // Unpack 32 bytes into digit_buf via SIMD divide-by-3
    int d = 0;
    unpack_ternary(load<u8x32>(data.bytes().data() + batch_base / 5),
                   [&](const u16x16 rlo, const u16x16 rhi) {
      store(digit_buf + 32 * d++, narrow(rlo, rhi));
    });

    // Process 20 groups of 8 in reverse, gathering symbols from digit_buf
    for (int g = 20 - 1; g >= 0; g--) {
      // Gather 8 symbols from scattered digit positions
      const uint8_t* goff = gather_off[g];
      const u32x8 sym8 = {digit_buf[goff[0]], digit_buf[goff[1]], digit_buf[goff[2]], digit_buf[goff[3]],
                          digit_buf[goff[4]], digit_buf[goff[5]], digit_buf[goff[6]], digit_buf[goff[7]]};

      // Shuffle per-symbol values (xmax = freq << 17, derived instead of looked up)
      const u32x8 freq8 = freq_tab(sym8);
      const u32x8 cum8 = cum_tab(sym8);
      const u32x8 rcp8 = rcp_tab(sym8);
      const u32x8 shift8 = shift_tab(sym8);
      const u32x8 xmax8 = freq8 << 17;

      // Renorm: emit low bytes and shift for lanes where state >= xmax.  Signed like AVX2's compare;
      // states stay below 2^31, so it agrees with the scalar path.
      for (;;) {
        const i32x8 need = (i32x8)state8 >= (i32x8)xmax8;
        int mask = bitmask(need);
        if (!mask) break;
        while (mask) {
          const int l = 31 - __builtin_clz(mask);
          *--cursors[l] = extract(state8, l) & 0xff;
          mask &= ~(1 << l);
        }
        state8 = need ? state8 >> 8 : state8;
      }

      // SIMD encode: q = state / freq via add-and-shift reciprocal
      const u32x8 hi8 = mulhi(state8, rcp8);
      const u32x8 t8 = (state8 - hi8) >> 1;
      u32x8 q8 = (hi8 + t8) >> shift8;
      // Fix freq=1 lanes (reciprocal is zero, correct q is state itself)
      q8 = freq8 == 1 ? state8 : q8;
      // r = state - q * freq; new_state = (q << total_bits) + r + cum
      const u32x8 r8 = state8 - q8 * freq8;
      state8 = (q8 << total_bits) + r8 + cum8;
    }  // groups of 8
  }  // batches of 160

  // Flush final state (written backward so MSB lands at lowest address)
  {
    uint32_t st[8];
    store(st, state8);
    for (int lane = 0; lane < lanes; lane++)
      for (int j = 0; j < 4; j++)
        *--cursors[lane] = (st[lane] >> (8 * j)) & 0xff;
  }

  return finish();
}

static ternaries_t arithmetic_decode_simd(const rans_freq_t& tab, const uint64_t n,
                                          const uint8_t* ptrs[lanes],
                                          const uint8_t* ends[lanes],
                                          uint32_t states[lanes]) {
  ternaries_t result(n);
  u32x8 state8 = load<u32x8>(states);
  const u32x8 cum1 = splat<u32x8>(tab.cum[1]);
  const u32x8 cum2 = splat<u32x8>(tab.cum[2]);
  const table3_t freq_tab(tab.freq[0], tab.freq[1], tab.freq[2]);
  const table3_t cum_tab(tab.cum[0], tab.cum[1], tab.cum[2]);

  // Process 160 symbols at a time (= 32 output bytes = 20 groups of 8 lanes).
  // Scatter each group's symbols directly into digit_bytes[d][b] (d = sym_idx%5, b = sym_idx/5),
  // then pack via Horner's method into 32 ternary-packed bytes.
  uint8_t* out = result.bytes().data();
  const uint64_t batch = 160;
  const uint64_t full_batches = n / batch * batch;
  uint64_t i = 0;
  const u32x8 lower8 = splat<u32x8>(rans_lower);

  // Precompute scatter offsets: for group g, lane l → digit_bytes[d][b] at offset d*32+b
  // where d = (g*8+l)%5, b = (g*8+l)/5
  uint8_t scatter_off[20][8];
  for (int g = 0; g < 20; g++)
    for (int l = 0; l < lanes; l++) {
      const int s = g * lanes + l;
      scatter_off[g][l] = uint8_t((s % 5) * 32 + s / 5);
    }

  for (; i < full_batches; i += batch) {
    alignas(32) uint8_t digit_bytes[5][32];

    for (int g = 0; g < 20; g++) {
      // Slot and symbol lookup: comparisons give -1 where true
      const u32x8 slot8 = state8 & (rans_total - 1);
      const u32x8 sym8 = 2 + (u32x8)((i32x8)cum1 > (i32x8)slot8) + (u32x8)((i32x8)cum2 > (i32x8)slot8);

      // Shuffle freq and cum per lane
      const u32x8 freq8 = freq_tab(sym8);
      const u32x8 gcum8 = cum_tab(sym8);

      // Decode state update
      state8 = freq8 * (state8 >> total_bits) - gcum8 + slot8;

      // Pack symbols to uint8 and scatter into digit_bytes
      const u8x8 sym_bytes = narrow8(sym8);
      uint8_t* db = (uint8_t*)digit_bytes;
      for (int l = 0; l < lanes; l++)
        db[scatter_off[g][l]] = sym_bytes[l];

      // Renorm: spill to scalar, do tight per-lane byte reads, reload
      const int mask = bitmask((i32x8)lower8 > (i32x8)state8);
      if (mask) {
        uint32_t st[8];
        store(st, state8);
        int m = mask;
        while (m) {
          const int lane = __builtin_ctz(m);
          while (st[lane] < rans_lower && ptrs[lane] < ends[lane])
            st[lane] = (st[lane] << 8) | *ptrs[lane]++;
          m &= m - 1;
        }
        state8 = load<u32x8>(st);
      }
    }

    // Pack via Horner: acc = digit[4]; for d=3..0: acc = acc*3 + digit[d]
    u8x32 acc = load<u8x32>(digit_bytes[4]);
    for (int d = 3; d >= 0; d--)
      acc = acc + acc + acc + load<u8x32>(digit_bytes[d]);
    store(out, acc);
    out += 32;
  }

  // Tail: scalar decode remaining symbols
  uint32_t st[8];
  store(st, state8);
  ternary_writer_t writer(result);
  writer.ptr = out;
  for (; i < n; i++) {
    const int lane = int(i % lanes);
    writer.put(rans_get(st[lane], tab, ptrs[lane], ends[lane]));
  }
  writer.flush();
  return result;
}

}  // namespace

arithmetic_t arithmetic_encode(const ternaries_t data, const bool simd) {
  const auto counts = data.counts(simd);
  const auto tab = make_freq(counts);
  const uint64_t n = data.size;

  if (simd)
    return arithmetic_encode_simd(data, tab, counts);

  // Scalar fallback
  uint32_t states[lanes];
  for (int lane = 0; lane < lanes; lane++) states[lane] = rans_lower;
  const int buf_capacity = int(n / lanes * 2) + 64;
  Array<uint8_t> buf_storage[lanes];
  uint8_t* cursors[lanes];
  for (int lane = 0; lane < lanes; lane++) {
    buf_storage[lane] = Array<uint8_t>(buf_capacity, uninit);
    cursors[lane] = buf_storage[lane].data() + buf_capacity;
  }

  for (int64_t i = int64_t(n) - 1; i >= 0; i--)
    rans_put(states[i % lanes], tab, data[i], cursors[i % lanes]);

  // Flush final state (written backward so MSB lands at lowest address)
  for (int lane = 0; lane < lanes; lane++)
    for (int j = 0; j < 4; j++)
      *--cursors[lane] = (states[lane] >> (8 * j)) & 0xff;

  const uint8_t* ptrs[lanes];
  int lengths[lanes];
  for (int lane = 0; lane < lanes; lane++) {
    ptrs[lane] = cursors[lane];
    lengths[lane] = int(buf_storage[lane].data() + buf_capacity - cursors[lane]);
  }
  return concat_streams(counts, ptrs, lengths);
}

ternaries_t arithmetic_decode(const arithmetic_t encoded, const bool simd) {
  GEODE_ASSERT(encoded.version == 2);
  const auto tab = make_freq(encoded.counts);
  const uint64_t n = encoded.total();

  // Validate stream lengths
  {
    uint64_t total_len = 0;
    for (int lane = 0; lane < lanes; lane++)
      total_len += encoded.stream_lengths[lane];
    GEODE_ASSERT(total_len == uint64_t(encoded.data.size()));
  }

  // Split streams and read initial state
  static const uint8_t dummy = 0;
  uint32_t states[lanes];
  const uint8_t* ptrs[lanes];
  const uint8_t* ends[lanes];
  int offset = 0;
  for (int lane = 0; lane < lanes; lane++) {
    const int len = encoded.stream_lengths[lane];
    const uint8_t* base = len ? encoded.data.data() + offset : &dummy;
    const uint8_t* end = base + len;
    offset += len;
    states[lane] = 0;
    const uint8_t* p = base;
    for (int j = 0; j < 4 && p < end; j++)
      states[lane] = (states[lane] << 8) | *p++;
    ptrs[lane] = p;
    ends[lane] = end;
  }

  if (simd && n >= lanes)
    return arithmetic_decode_simd(tab, n, ptrs, ends, states);

  // Scalar fallback
  ternaries_t result(n);
  ternary_writer_t writer(result);
  for (uint64_t i = 0; i < n; i++) {
    const int lane = int(i % lanes);
    writer.put(rans_get(states[lane], tab, ptrs[lane], ends[lane]));
  }
  writer.flush();
  return result;
}

// Serialized layout: version(4) + counts(24) + stream_lengths(32) + data
static const int serial_header_size = 4 + 24 + 32;  // 60 bytes

int arithmetic_t::serialized_size() const { return serial_header_size + data.size(); }

Array<uint8_t> arithmetic_serialize(const arithmetic_t& group) {
  const uint64_t data_size = group.data.size();
  Array<uint8_t> buf(CHECK_CAST_INT(uint64_t(serial_header_size) + data_size), uninit);
  int next = 0;
  auto put = [&](const auto& v) {
    const auto le = native_to_little_endian(v);
    memcpy(buf.data() + next, &le, sizeof(le));
    next += sizeof(le);
  };
  put(group.version);
  for (const int i : range(3)) put(group.counts[i]);
  for (const int i : range(lanes)) put(group.stream_lengths[i]);
  memcpy(buf.data() + next, group.data.data(), data_size);
  GEODE_ASSERT(buf.size() == group.serialized_size());
  return buf;
}

arithmetic_t arithmetic_deserialize(RawArray<const uint8_t> data) {
  GEODE_ASSERT(data.size() >= serial_header_size);
  int next = 0;
  auto get = [&](auto& v) {
    std::remove_reference_t<decltype(v)> le;
    memcpy(&le, data.data() + next, sizeof(le));
    v = little_to_native_endian(le);
    next += sizeof(le);
  };
  arithmetic_t g;
  get(g.version);
  GEODE_ASSERT(g.version == 2);
  for (const int i : range(3)) get(g.counts[i]);
  for (const int i : range(lanes)) get(g.stream_lengths[i]);
  const int remaining = data.size() - serial_header_size;
  uint64_t stream_sum = 0;
  for (const int i : range(lanes)) stream_sum += g.stream_lengths[i];
  GEODE_ASSERT(stream_sum == uint64_t(remaining));
  Array<uint8_t> gdata(remaining, uninit);
  memcpy(gdata.data(), data.data() + next, remaining);
  g.data = gdata;
  return g;
}

}  // namespace pentago
