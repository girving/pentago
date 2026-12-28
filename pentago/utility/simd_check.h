// Checks of the simd.h helpers against plain lane by lane code
//
// Shared by simd_test (natively and with PENTAGO_FORCE_SCALAR) and js_test (wasm under node),
// so every target's branch of every helper gets run.  Inputs are exhaustive wherever the space is
// small enough (every byte value in every lane, every mask, every table index pattern, every 16 bit
// value for one argument of a product), and edge values plus random ones otherwise.  Each failed check
// calls fail with its name, and the total number of failures is returned.
#pragma once

#include "pentago/utility/simd.h"
namespace pentago {

static inline int simd_check(void (*fail)(const char* what)) {
  int failures = 0;
  const auto check = [&](const bool ok, const char* what) {
    if (!ok) { failures++; fail(what); }
  };
  uint64_t state = 0x9e3779b97f4a7c15;
  const auto random = [&state]() {  // xorshift64*
    state ^= state >> 12; state ^= state << 25; state ^= state >> 27;
    return state * 0x2545f4914f6cdd1d;
  };
  // Through void pointers: references to deduced vector types would claim their natural alignment,
  // which is more than the 16 bytes these types have
  const auto fill_bytes = [&random](void* p, const int n) {
    for (int i = 0; i < n; i += 8) {
      const uint64_t r = random();
      __builtin_memcpy((char*)p + i, &r, n - i < 8 ? n - i : 8);
    }
  };
  const auto same_bytes = [](const void* a, const void* b, const int n) {  // The freestanding wasm build has no memcmp
    for (int i = 0; i < n; i++)
      if (((const uint8_t*)a)[i] != ((const uint8_t*)b)[i]) return false;
    return true;
  };
  #define fill(v) fill_bytes(&(v), sizeof(v))
  #define same(a, b) (sizeof(a) == sizeof(b) && same_bytes(&(a), &(b), sizeof(a)))

  // Edge values of each width
  const uint16_t edges16[] = {0, 1, 2, 3, 0x00ff, 0x0100, 0x5555, 0x5556, 0x7ffe, 0x7fff, 0x8000, 0x8001, 0xaaaa,
                              0xfffe, 0xffff};
  const uint32_t edges32[] = {0, 1, 2, 3, 0xff, 0x100, 0xffff, 0x10000, 0x55555555, 0x7ffffffe, 0x7fffffff,
                              0x80000000, 0x80000001, 0xaaaaaaaa, 0xfffffffe, 0xffffffff};

  // Unaligned loads and stores at every offset, for each width, and lanes in memory order
  {
    uint8_t bytes[80], out[80];
    for (int i = 0; i < 80; i++) bytes[i] = uint8_t(7 * i + 1);
    bool ok = true;
    for (int off = 0; off < 16; off++) {
      const auto a = load<u8x16>(bytes + off);
      const auto b = load<u8x32>(bytes + off);
      const auto c = load<u64x8>(bytes + off);
      for (int i = 0; i < 16; i++) ok &= a[i] == bytes[off + i];
      for (int i = 0; i < 32; i++) ok &= b[i] == bytes[off + i];
      for (int i = 0; i < 8; i++) ok &= c[i] == load<uint64_t>(bytes + off + 8 * i);
      for (int i = 0; i < 80; i++) out[i] = 0;
      store(out + off, c);
      ok &= same_bytes(out + off, bytes + off, 64) && (!off || !out[off - 1]) && (off + 64 >= 80 || !out[off + 64]);
      store(out + off, a);
      store(out + off + 16, b);
      ok &= same_bytes(out + off, bytes + off, 16) && same_bytes(out + off + 16, bytes + off, 32);
    }
    check(ok, "load/store");
  }

  // Splats of every byte value, and of edge values of the wider lanes
  {
    bool ok = true;
    for (int x = 0; x < 256; x++) {
      const auto a = splat<u8x16>(uint8_t(x));
      const auto b = splat<u8x32>(uint8_t(x));
      for (int i = 0; i < 16; i++) ok &= a[i] == x;
      for (int i = 0; i < 32; i++) ok &= b[i] == x;
    }
    for (const auto x : edges16) {
      const auto a = splat<u16x8>(x);
      const auto b = splat<u16x16>(x);
      for (int i = 0; i < 8; i++) ok &= a[i] == x;
      for (int i = 0; i < 16; i++) ok &= b[i] == x;
    }
    for (const auto x : edges32) {
      const auto a = splat<u32x8>(x);
      const auto b = splat<i32x4>(int32_t(x));
      const auto c = splat<u64x4>(uint64_t(x) << 32 | x);
      for (int i = 0; i < 8; i++) ok &= a[i] == x;
      for (int i = 0; i < 4; i++) ok &= b[i] == int32_t(x) && c[i] == (uint64_t(x) << 32 | x);
    }
    check(ok, "splat");
  }

  // any and is_zero: zero, all ones, and every single bit of every width
  {
    bool ok = !any(u8x16{}) && !any(u16x8{}) && !any(u32x4{}) && !any(u64x2{}) && !any(i64x2{})
           && !any(u8x32{}) && !any(u32x8{}) && !any(u64x4{}) && !any(u64x8{})
           && is_zero(u64x2{}) && is_zero(u64x4{}) && is_zero(u64x8{})
           && any(~u64x2{}) && any(~u64x4{}) && any(~u64x8{}) && !is_zero(~u8x32{});
    for (int b = 0; b < 512; b++) {
      uint8_t bytes[64] = {0};
      bytes[b / 8] = uint8_t(1 << b % 8);
      ok &= any(load<u64x8>(bytes)) && !is_zero(load<u64x8>(bytes));
      if (b < 256)
        ok &= any(load<u64x4>(bytes)) && any(load<u32x8>(bytes)) && any(load<u8x32>(bytes)) && any(load<i16x16>(bytes))
           && !is_zero(load<u64x4>(bytes));
      if (b < 128)
        ok &= any(load<u8x16>(bytes)) && any(load<u16x8>(bytes)) && any(load<u32x4>(bytes)) && any(load<u64x2>(bytes))
           && any(load<i8x16>(bytes)) && any(load<i32x4>(bytes)) && !is_zero(load<u64x2>(bytes));
    }
    check(ok, "any");
  }

  // Per byte popcount: every byte value in every lane
  {
    bool ok = true;
    for (int rot = 0; rot < 16; rot++)
      for (int base = 0; base < 256; base += 16) {
        u8x16 x;
        for (int i = 0; i < 16; i++) x[i] = uint8_t(base + (i + rot) % 16);
        const u8x16 c = popcount8(x);
        for (int i = 0; i < 16; i++) ok &= c[i] == __builtin_popcount(x[i]);
      }
    check(ok, "popcount8");
  }

  // Whole vector popcount: zero, all ones, every single bit and its complement, and random values
  {
    bool ok = popcount(u64x2{}) == 0 && popcount(u64x4{}) == 0 && popcount(u64x8{}) == 0
           && popcount(~u64x2{}) == 128 && popcount(~u64x4{}) == 256 && popcount(~u64x8{}) == 512
           && popcount(~u8x16{}) == 128 && popcount(~u32x8{}) == 256;
    for (int b = 0; b < 512; b++) {
      uint8_t bytes[64] = {0};
      bytes[b / 8] = uint8_t(1 << b % 8);
      ok &= popcount(load<u64x8>(bytes)) == 1 && popcount(~load<u64x8>(bytes)) == 511;
      if (b < 256) ok &= popcount(load<u64x4>(bytes)) == 1 && popcount(~load<u64x4>(bytes)) == 255;
      if (b < 128) ok &= popcount(load<u64x2>(bytes)) == 1 && popcount(~load<u8x16>(bytes)) == 127;
    }
    for (int t = 0; t < 1000; t++) {
      u64x8 w; fill(w);
      int n2 = 0, n4 = 0, n8 = 0;
      for (int i = 0; i < 8; i++) {
        const int c = __builtin_popcountll(w[i]);
        n2 += i < 2 ? c : 0;
        n4 += i < 4 ? c : 0;
        n8 += c;
      }
      ok &= popcount(w) == n8 && popcount(load<u64x4>(&w)) == n4 && popcount(load<u64x2>(&w)) == n2;
    }
    check(ok, "popcount");
  }

  // Smallest lane: every value as the minimum in every lane, among larger random lanes
  {
    bool ok = true;
    for (int p = 0; p < 16; p++)
      for (int m = 0; m < 256; m++) {
        u8x16 x;
        for (int i = 0; i < 16; i++) x[i] = uint8_t(m + random() % (256 - m));
        x[p] = uint8_t(m);
        ok &= min_lane(x) == m;
      }
    for (int t = 0; t < 1000; t++) {
      u8x16 x; fill(x);
      uint8_t m = 255;
      for (int i = 0; i < 16; i++) m = x[i] < m ? x[i] : m;
      ok &= min_lane(x) == m;
    }
    check(ok, "min_lane");
  }

  // Lane sums: zero, the largest allowed lanes, each lane alone, and random lanes
  {
    bool ok = sum_lanes(u16x16{}) == 0 && sum_lanes(splat<u16x16>(0x7fff)) == 16 * 0x7fff;
    for (int p = 0; p < 16; p++)
      for (const auto x : edges16) {
        if (x >= 0x8000) continue;
        u16x16 v = {};
        v[p] = x;
        ok &= sum_lanes(v) == x;
      }
    for (int t = 0; t < 1000; t++) {
      u16x16 h; fill(h);
      h &= 0x7fff;
      uint32_t s = 0;
      for (int i = 0; i < 16; i++) s += h[i];
      ok &= sum_lanes(h) == s;
    }
    check(ok, "sum_lanes");
  }

  // Bitmasks of every mask, as comparisons produce them
  {
    bool ok = true;
    for (int m = 0; m < 256; m++) {
      u32x8 x;
      for (int i = 0; i < 8; i++) x[i] = m >> i & 1;
      const i32x8 v = x == 1;
      ok &= bitmask(v) == m;
      if (m < 16) ok &= bitmask(i32x4(__builtin_shufflevector(v, v, 0, 1, 2, 3))) == m;
    }
    check(ok, "bitmask");
  }

  // Variable lane extraction at every index
  {
    bool ok = true;
    for (int t = 0; t < 100; t++) {
      u32x8 a; fill(a);
      for (int i = 0; i < 8; i++) ok &= extract(a, i) == a[i];
    }
    check(ok, "extract");
  }

  // 16 bit high products: every value of one argument against edge and random values of the other,
  // in both orders, then random pairs
  {
    bool ok = true;
    uint16_t others[31];
    for (int i = 0; i < 15; i++) others[i] = edges16[i];
    for (int i = 15; i < 31; i++) others[i] = uint16_t(random());
    for (int base = 0; base < 65536; base += 16) {
      u16x16 a;
      for (int i = 0; i < 16; i++) a[i] = uint16_t(base + i);
      for (const auto y : others) {
        const u16x16 b = splat<u16x16>(y);
        const u16x16 p = mulhi(a, b), q = mulhi(b, a);
        for (int i = 0; i < 16; i++) {
          const uint16_t r = uint16_t(uint32_t(a[i]) * y >> 16);
          ok &= p[i] == r && q[i] == r;
        }
      }
    }
    for (int t = 0; t < 1000; t++) {
      u16x16 c, d; fill(c); fill(d);
      const u16x16 q = mulhi(c, d);
      for (int i = 0; i < 16; i++) ok &= q[i] == uint16_t(uint32_t(c[i]) * d[i] >> 16);
    }
    check(ok, "mulhi16");
  }

  // 32 bit high products: all pairs of edge values, in every lane arrangement, then random pairs
  {
    bool ok = true;
    for (int i = 0; i < 16; i++)
      for (int j = 0; j < 16; j += 8) {
        u32x8 a, b;
        for (int k = 0; k < 8; k++) {
          a[k] = edges32[i];
          b[k] = edges32[j + k];
        }
        const u32x8 p = mulhi(a, b), q = mulhi(b, a);
        for (int k = 0; k < 8; k++) {
          const uint32_t r = uint32_t(uint64_t(a[k]) * b[k] >> 32);
          ok &= p[k] == r && q[k] == r;
        }
      }
    for (int t = 0; t < 10000; t++) {
      u32x8 a, b; fill(a); fill(b);
      const u32x8 p = mulhi(a, b);
      for (int i = 0; i < 8; i++) ok &= p[i] == uint32_t(uint64_t(a[i]) * b[i] >> 32);
    }
    check(ok, "mulhi32");
  }

  // Table lookups: every pattern of eight indices, for edge and random tables
  {
    bool ok = true;
    const uint32_t tables[][3] = {{0, 0, 0}, {1, 2, 3}, {0xffffffff, 0, 0x80000000},
                                  {uint32_t(random()), uint32_t(random()), uint32_t(random())}};
    for (const auto& t : tables) {
      const table3_t table(t[0], t[1], t[2]);
      for (int pattern = 0; pattern < 6561; pattern++) {  // 3^8
        u32x8 idx;
        for (int i = 0, p = pattern; i < 8; i++, p /= 3) idx[i] = p % 3;
        const u32x8 r = table(idx);
        for (int i = 0; i < 8; i++) ok &= r[i] == t[idx[i]];
      }
    }
    check(ok, "table3");
  }

  // Widening and narrowing: learn the target's lane order from the identity, check it is a
  // permutation, then check every byte value in every position against it
  {
    u8x32 iota;
    for (int i = 0; i < 32; i++) iota[i] = uint8_t(i);
    const auto order = widen(iota);
    const u8x32 back = narrow(order.lo, order.hi);
    bool ok = same(back, iota);
    uint32_t seen = 0;
    for (int i = 0; i < 16; i++) {
      ok &= order.lo[i] < 32 && order.hi[i] < 32;
      seen |= 1u << (order.lo[i] & 31) | 1u << (order.hi[i] & 31);
    }
    ok &= seen == ~0u;
    for (int rot = 0; rot < 32; rot++)
      for (int base = 0; base < 256; base += 32) {
        u8x32 x;
        for (int i = 0; i < 32; i++) x[i] = uint8_t(base + (i + rot) % 32);
        const auto w = widen(x);
        for (int i = 0; i < 16; i++) ok &= w.lo[i] == x[order.lo[i] & 31] && w.hi[i] == x[order.hi[i] & 31];
        const u8x32 y = narrow(w.lo, w.hi);
        ok &= same(y, x);
      }
    check(ok, "widen/narrow");

    // narrow saturates like packus: every 16 bit value in every lane of both halves, placed by the
    // identity's order, read as signed and clamped to [0, 255]
    ok = true;
    const auto clamp = [](const uint16_t x) { return int16_t(x) < 0 ? 0 : x > 255 ? 255 : x; };
    for (int base = 0; base < 65536; base += 16) {
      u16x16 a;
      for (int i = 0; i < 16; i++) a[i] = uint16_t(base + i);
      const u16x16 b = __builtin_shufflevector(a, a, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
      const u8x32 n = narrow(a, b);
      for (int i = 0; i < 16; i++) {
        ok &= n[order.lo[i] & 31] == clamp(a[i]);
        ok &= n[order.hi[i] & 31] == clamp(b[i]);
      }
    }
    check(ok, "narrow saturation");

    // narrow8: every byte value in every lane
    ok = true;
    for (int rot = 0; rot < 8; rot++)
      for (int base = 0; base < 256; base += 8) {
        u32x8 y;
        for (int i = 0; i < 8; i++) y[i] = uint32_t(base + (i + rot) % 8);
        const u8x8 n = narrow8(y);
        for (int i = 0; i < 8; i++) ok &= n[i] == y[i];
      }
    check(ok, "narrow8");
  }

  // swizzle: every index in every lane
  {
    bool ok = true;
    u8x16 table;
    fill(table);
    for (int rot = 0; rot < 16; rot++) {
      u8x16 index;
      for (int i = 0; i < 16; i++) index[i] = uint8_t((i * 7 + rot) & 15);
      const u8x16 r = swizzle(table, index);
      for (int i = 0; i < 16; i++) ok &= r[i] == table[index[i]];
    }
    check(ok, "swizzle");
  }

  // all_nonzero: all ones, and one zero or single bit byte in every lane
  {
    bool ok = all_nonzero(~u8x16{}) && !all_nonzero(u8x16{});
    for (int i = 0; i < 16; i++)
      for (int b = -1; b < 8; b++) {
        u8x16 x = ~u8x16{};
        x[i] = b < 0 ? 0 : uint8_t(1 << b);
        ok &= all_nonzero(x) == (b >= 0);
      }
    check(ok, "all_nonzero");
  }

  // Signed widening: every byte value in every lane
  {
    bool ok = true;
    for (int rot = 0; rot < 16; rot++)
      for (int base = 0; base < 256; base += 16) {
        i8x16 x;
        for (int i = 0; i < 16; i++) x[i] = int8_t(base + (i + rot) % 16);
        const i16x8 lo = widen_lo(x), hi = widen_hi(x);
        for (int i = 0; i < 8; i++) ok &= lo[i] == x[i] && hi[i] == x[i + 8];
      }
    check(ok, "widen_lo/hi");
  }

  // Saturating signed sums: every pair of byte values
  {
    bool ok = true;
    for (int a = 0; a < 256; a++)
      for (int base = 0; base < 256; base += 16) {
        u8x16 y;
        for (int i = 0; i < 16; i++) y[i] = uint8_t(base + i);
        const u8x16 r = add_saturate(splat<u8x16>(uint8_t(a)), y);
        for (int i = 0; i < 16; i++) {
          const int s = int8_t(a) + int8_t(y[i]);
          ok &= int8_t(r[i]) == (s < -128 ? -128 : s > 127 ? 127 : s);
        }
      }
    check(ok, "add_saturate");
  }

  // Saturating signed narrowing: every 16 bit value in both halves
  {
    bool ok = true;
    const auto clamp = [](const int x) { return x < -128 ? -128 : x > 127 ? 127 : x; };
    for (int base = 0; base < 65536; base += 8) {
      i16x8 a, b;
      for (int i = 0; i < 8; i++) {
        a[i] = int16_t(base + i);
        b[i] = int16_t(~(base + i));
      }
      const u8x16 r = narrow_saturate(a, b);
      for (int i = 0; i < 8; i++) ok &= int8_t(r[i]) == clamp(a[i]) && int8_t(r[i + 8]) == clamp(b[i]);
    }
    check(ok, "narrow_saturate");
  }

  // deposit: masks from empty to full, at every bit offset
  {
    bool ok = true;
    uint8_t bytes[64];
    fill_bytes(bytes, 64);
    for (int trial = 0; trial < 2048; trial++) {
      u64x2 mask = {}, extra = {};
      fill(mask);
      for (int i = 0; i < (trial >> 4 & 3); i++) { fill(extra); mask &= extra; }
      for (int i = 0; i < (trial >> 6 & 3); i++) { fill(extra); mask |= extra; }
      if (trial >> 8 == 0) mask = u64x2{};
      if (trial >> 8 == 1) mask = ~u64x2{};
      int pos = trial % 200;
      const u64x2 r = deposit(bytes, pos, mask);
      for (int i = 0; i < 128; i++) {
        const bool set = mask[i >> 6] >> (i & 63) & 1;
        const bool expected = set && (bytes[pos >> 3] >> (pos & 7) & 1);
        pos += set;
        ok &= (r[i >> 6] >> (i & 63) & 1) == expected;
      }
    }
    check(ok, "deposit");
  }

  #undef fill
  #undef same
  return failures;
}

}  // namespace pentago
