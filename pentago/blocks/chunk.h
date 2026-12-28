// Stored chunks: a checksum, then values that are either coded (codec.h) or raw.  See format.md.
//
// Shared by the wasm decoder (decode.cc) and the native encoder (pack.cc).
#pragma once

#include "pentago/blocks/codec.h"
namespace pentago::blocks {

const int entries = C * C * C * C;
const int raw_tag = 255;                      // Payloads start with a table set below KT, or this if stored raw
const int coded_overhead = 1 + 4 * NL;        // Table set and initial rANS states
const int max_chunk_size = 4 + 1 + 64 * entries;
const int decode_padding = 8;                 // The decoder may read this far past the end of a chunk

// Entry of a chunk, given its index along each dimension
inline int entry_index(const int a, const int b, const int c, const int d) { return ((a * C + b) * C + c) * C + d; }

// Position within an entry of local rotations r = r0 | r1<<2 | r2<<4 | r3<<6 (see Chunk)
inline int lane(const int r) {
  return ((r + (r >> 2) + (r >> 4) + (r >> 6)) & 3) << 6 | (r >> 6) << 4 | (r >> 4 & 3) << 2 | (r >> 2 & 3);
}

inline int count_entries(const Chunk& c) { return c.w[0] * c.w[1] * c.w[2] * c.w[3]; }

// The standard crc32, as in zlib
struct Crc32 {
  uint32_t table[256];

  void init() {
    for (uint32_t i = 0; i < 256; i++) {
      uint32_t c = i;
      for (int k = 0; k < 8; k++) c = c >> 1 ^ (c & 1 ? 0xedb88320 : 0);
      table[i] = c;
    }
  }
  uint32_t operator()(uint32_t crc, const uint8_t* p, const int n) const {
    crc = ~crc;
    for (int i = 0; i < n; i++) crc = table[(crc ^ p[i]) & 255] ^ crc >> 8;
    return ~crc;
  }

  // Checksum of a payload, tied to where the chunk belongs so that no other chunk can pass for it
  uint32_t chunk(const int slice, const uint64_t block, const int position, const uint8_t* payload,
                 const int size) const {
    const uint64_t id = uint64_t(slice) << 56 | block << 4 | position;
    return (*this)((*this)(0, (const uint8_t*)&id, 8), payload, size);
  }
};

// Decode a stored chunk into W.T.  Returns whether it is intact and is the chunk asked for.  If last is given,
// entries after it may be left undecoded.
inline bool decode_chunk(const Model& M, const Tables& T, const Crc32& crc32, const Chunk& chunk, const uint64_t block,
                         const int position, const uint8_t* data, const int size, Work& W,
                         const int last = -1) {
  if (size < 4 + 1 || size > max_chunk_size) return false;
  uint32_t crc;
  memcpy(&crc, data, 4);
  const uint8_t* p = data + 4;
  const int n = size - 4;
  if (crc != crc32.chunk(chunk.n, block, position, p, n)) return false;
  if (p[0] == raw_tag) {
    if (n != 1 + 64 * count_entries(chunk)) return false;
    p++;
    const int* w = chunk.w;
    for (int a = 0; a < w[0]; a++)
      for (int b = 0; b < w[1]; b++)
        for (int c = 0; c < w[2]; c++)
          for (int d = 0; d < w[3]; d++, p += 64)
            for (int r = 0; r < 256; r++) {
              const int x = p[r >> 2] >> 2 * (r & 3) & 3;
              ((uint8_t*)W.T[entry_index(a, b, c, d)])[lane(r)] = (x & 1) | (x & 2) << 1;
            }
    return true;
  }
  if (p[0] >= KT || n < coded_overhead) return false;
  Dec dec{{}, p + coded_overhead, p + n, M.tab[slot(chunk.n)][p[0]], T};
  memcpy(dec.x, p + 1, 4 * NL);
  run(M, T, chunk, W, dec, last);
  return last >= 0 || dec.ok();  // The crc has been checked either way
}

}  // namespace pentago::blocks
