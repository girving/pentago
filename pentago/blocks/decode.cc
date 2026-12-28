// WebAssembly interface to the chunk decoder, for web/worker/blocks.js.  See format.md for the file format.

#include "pentago/blocks/codec.h"
namespace pentago::blocks {

static const int entries = C * C * C * C;
static const u8 raw_tag = 255;  // Payloads start with a table set below KT, or this if stored raw

// The model is embedded, so that the module is all a decoder needs
alignas(16) static const u8 model_bytes[] = {
#embed "pentago/blocks/model.bin"
};
static_assert(sizeof(model_bytes) == sizeof(Model));
static const Model& M = *reinterpret_cast<const Model*>(model_bytes);

static Tables T;
static Work W;
static Chunk chunk;
static u32 crc_table[256];

// Stored chunks are at most a crc, a tag, and 64 bytes per entry.  The decoder reads up to 8 bytes past the end.
static const int max_size = 4 + 1 + 64 * entries;
alignas(16) static u8 input[max_size + 16];

static u32 crc32(u32 crc, const u8* p, const int n) {
  crc = ~crc;
  for (int i = 0; i < n; i++) crc = crc_table[(crc ^ p[i]) & 255] ^ crc >> 8;
  return ~crc;
}

// Position within an entry of local rotations r = r0 | r1<<2 | r2<<4 | r3<<6 (see Chunk)
static int lane(const int r) {
  return ((r + (r >> 2) + (r >> 4) + (r >> 6)) & 3) << 6 | (r >> 6) << 4 | (r >> 4 & 3) << 2 | (r >> 2 & 3);
}

#define EXPORT(name) extern "C" __attribute__((export_name(#name)))

// Call once, before anything else
EXPORT(setup) void setup() {
  init(M, T);
  for (u32 i = 0; i < 256; i++) {
    u32 c = i;
    for (int k = 0; k < 8; k++) c = c >> 1 ^ (c & 1 ? 0xedb88320 : 0);
    crc_table[i] = c;
  }
}

// Where to put a stored chunk, and its slice, shape, and quadrants
EXPORT(input_ptr) void* input_ptr() { return input; }
EXPORT(chunk_ptr) void* chunk_ptr() { return &chunk; }

// Decode a stored chunk of the given size.  Returns whether it is intact and is the chunk asked for
EXPORT(decode) int decode(const int size, const int block, const int position) {
  if (size < 4 + 1 || size > max_size) return 0;
  u32 crc;
  memcpy(&crc, input, 4);
  const uint64_t id = uint64_t(chunk.n) << 56 | uint64_t(block) << 4 | position;
  const u8* p = input + 4;
  const int n = size - 4;
  if (crc != crc32(crc32(0, (const u8*)&id, 8), p, n)) return 0;
  const int* w = chunk.w;
  if (p[0] == raw_tag) {
    if (n != 1 + 64 * w[0] * w[1] * w[2] * w[3]) return 0;
    p++;
    for (int a = 0; a < w[0]; a++)
      for (int b = 0; b < w[1]; b++)
        for (int c = 0; c < w[2]; c++)
          for (int d = 0; d < w[3]; d++, p += 64)
            for (int r = 0; r < 256; r++) {
              const int x = p[r >> 2] >> 2 * (r & 3) & 3;
              ((u8*)W.T[((a * C + b) * C + c) * C + d])[lane(r)] = (x & 1) | (x & 2) << 1;
            }
    return 1;
  }
  if (p[0] >= KT || n < 1 + 4 * NL) return 0;
  Dec dec{{}, p + 1 + 4 * NL, p + n, M.tab[slot(chunk.n)][p[0]], T};
  memcpy(dec.x, p + 1, 4 * NL);
  run(M, T, chunk, W, dec);
  return dec.ok();
}

// Value of one state of the last chunk decoded: 1 if the side to move wins, 0 for a tie, -1 for a loss
EXPORT(value) int value(const int entry, const int rotations) {
  const u8 x = ((const u8*)W.T[entry])[lane(rotations)];
  return (x & 1) - (x >> 2);
}

}  // namespace pentago::blocks
